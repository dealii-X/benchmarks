#ifndef LINEAR_ELASTICITY_HPP
#define LINEAR_ELASTICITY_HPP

#include <Kokkos_Core.hpp>
#include <timer.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace LinearElasticity {
namespace Parallel {

// Portable 3-component scratch packet:
// - FP32 (sizeof == 4): 16-byte aligned (128-bit LDS.128 / STS.128 / SLM d32x4)
// - FP64 (sizeof == 8): 24-byte packed (3 x 64-bit bank-conflict-free LDS.64 / STS.64, zero padding waste)
template <typename T, bool Pad128 = (sizeof(T) == 4u)>
struct Vec3Pkt {
    T v[3];
};

template <typename T>
struct alignas(16) Vec3Pkt<T, true> {
    T v[3];
    T pad;
};

template <typename T>
constexpr unsigned int hex_row_stride(const unsigned int nq)
{
    // Pad multiples of 4 (nq = 4, 8) by +1 to eliminate shared-memory bank conflicts
    return (nq % 4u == 0u) ? (nq + 1u) : nq;
}

template <typename T>
constexpr unsigned int hex_elements_per_batch(
    const unsigned int nq, const unsigned int maxBlockSize = 128u)
{
    const unsigned int nq2       = nq * nq;
    const unsigned int byThreads = (maxBlockSize >= nq2) ? (maxBlockSize / nq2) : 1u;
    const std::size_t  dbBytes   = static_cast<std::size_t>(nq2) * sizeof(T);
    const std::size_t  elemBytes = 2u * static_cast<std::size_t>(nq) * nq * hex_row_stride<T>(nq) * sizeof(Vec3Pkt<T>);
    constexpr std::size_t maxBudget = 28672u;
    const std::size_t     budget    = (maxBudget > dbBytes) ? (maxBudget - dbBytes) : 0u;
    const unsigned int    byScratch = static_cast<unsigned int>(budget / elemBytes);
    const unsigned int    maxB      = (byScratch < byThreads) ? byScratch : byThreads;
    if(maxB <= 1u) {
        return 1u;
    }

    // Maximize active-lane warp/subgroup efficiency while preferring <= 16 KB scratch
    // (>= 4 workgroups/CU on 64 KB SLM/LDS GPUs) on efficiency ties.
    constexpr std::size_t quarterBudget = 16000u;
    unsigned int bestB   = 1u;
    unsigned int bestNum = nq2;
    unsigned int bestDen = ((nq2 + 31u) / 32u) * 32u;
    for(unsigned int b = 1u; b <= maxB; ++b) {
        const unsigned int active = b * nq2;
        const unsigned int padded = ((active + 31u) / 32u) * 32u;
        const bool         fitsQ  = (dbBytes + b * elemBytes <= quarterBudget);
        const bool         bestQ  = (dbBytes + bestB * elemBytes <= quarterBudget);
        if(active * bestDen > bestNum * padded) {
            bestB = b; bestNum = active; bestDen = padded;
        } else if(active * bestDen == bestNum * padded) {
            if(fitsQ || !bestQ) {
                bestB = b; bestNum = active; bestDen = padded;
            }
        }
    }
    return bestB;
}

template <typename T>
constexpr unsigned int hex_team_size(
    const unsigned int nq, const unsigned int maxBlockSize = 128u)
{
    return hex_elements_per_batch<T>(nq, maxBlockSize) * nq * nq;
}

template <typename T>
constexpr unsigned int hex_num_blocks(
    const std::size_t nelmt, const unsigned int nq, const unsigned int maxBlockSize = 128u)
{
    const unsigned int nelmtPerBatch = hex_elements_per_batch<T>(nq, maxBlockSize);
    const std::size_t  nbatches      = (nelmt + nelmtPerBatch - 1u) / nelmtPerBatch;
    constexpr std::size_t minBlocks  = 2048u;
    if(nbatches <= minBlocks) {
        return static_cast<unsigned int>(nbatches);
    }
    const std::size_t amortized = (nbatches + 3u) / 4u;
    return static_cast<unsigned int>((amortized > minBlocks) ? amortized : minBlocks);
}

// Shared isotropic Navier-Lame constitutive law + reference pullback (precision-agnostic)
template <typename T>
KOKKOS_INLINE_FUNCTION void eval_elasticity_fluxes(
    const T du[3][3], const T J[3][3], const T wdetJ,
    const T lambda, const T mu, const T two_mu,
    T f[3][3])
{
    T grad[3][3];
    #pragma unroll
    for(unsigned int c = 0u; c < 3u; ++c) {
        #pragma unroll
        for(unsigned int a = 0u; a < 3u; ++a) {
            grad[c][a] = du[0][c] * J[0][a] + du[1][c] * J[1][a] + du[2][c] * J[2][a];
        }
    }

    const T div_u = grad[0][0] + grad[1][1] + grad[2][2];
    const T sxx   = wdetJ * (lambda * div_u + two_mu * grad[0][0]);
    const T syy   = wdetJ * (lambda * div_u + two_mu * grad[1][1]);
    const T szz   = wdetJ * (lambda * div_u + two_mu * grad[2][2]);
    const T sxy   = wdetJ * (mu * (grad[0][1] + grad[1][0]));
    const T sxz   = wdetJ * (mu * (grad[0][2] + grad[2][0]));
    const T syz   = wdetJ * (mu * (grad[1][2] + grad[2][1]));
    const T sig[3][3] = { {sxx, sxy, sxz}, {sxy, syy, syz}, {sxz, syz, szz} };

    #pragma unroll
    for(unsigned int c = 0u; c < 3u; ++c) {
        #pragma unroll
        for(unsigned int d = 0u; d < 3u; ++d) {
            f[c][d] = sig[c][0] * J[d][0] + sig[c][1] * J[d][1] + sig[c][2] * J[d][2];
        }
    }
}

// Compile-time tiling and portable scratch budget (<= 28 KB fast path fits >= 2 blocks/CU on 64 KB SLM/LDS GPUs)
template <typename T, unsigned int nq, unsigned int maxBlockSize>
struct HexConfig {
    using Pkt = Vec3Pkt<T>;
    static constexpr unsigned int ncomp         = 3u;
    static constexpr unsigned int nm            = nq - 1u;
    static constexpr unsigned int nm2           = nm * nm;
    static constexpr unsigned int nm3           = nm * nm * nm;
    static constexpr unsigned int nq2           = nq * nq;
    static constexpr unsigned int nq3           = nq * nq * nq;
    static constexpr unsigned int nqStride      = hex_row_stride<T>(nq);
    static constexpr unsigned int nelmtPerBatch = hex_elements_per_batch<T>(nq, maxBlockSize);
    static constexpr unsigned int teamSize      = hex_team_size<T>(nq, maxBlockSize);

    static constexpr std::size_t dbBytes     = static_cast<std::size_t>(nq2) * sizeof(T);
    static constexpr std::size_t pktFieldB   = static_cast<std::size_t>(nq) * nelmtPerBatch * nq * nqStride * sizeof(Pkt);
    static constexpr std::size_t fastBytes   = dbBytes + 2u * pktFieldB;
    static constexpr bool        useFastPath = (fastBytes <= 28672u);
    static constexpr bool        preloadD    = (static_cast<std::size_t>(nq) * sizeof(T) <= 24u);
};

template <typename T, const unsigned int nq, const unsigned int maxBlockSize = 128u>
std::vector<double> Kokkos_LinearElasticityOperator(
    const std::size_t nelmt, const unsigned int threadsPerBlock,
    const T* basis, const T* dbasis,
    const T* G, const T* in, T* out, const unsigned int ntests,
    const T lambda = static_cast<T>(1), const T mu = static_cast<T>(1))
{
    using C   = HexConfig<T, nq, maxBlockSize>;
    using Pkt = typename C::Pkt;

    static_assert(nq >= 2u, "nq must be at least 2.");
    static_assert(C::teamSize == C::nelmtPerBatch * C::nq2, "Invalid teamSize mapping.");
    (void)threadsPerBlock;

    using ExecSpace     = Kokkos::DefaultExecutionSpace;
    using ScratchSpace  = typename ExecSpace::scratch_memory_space;
    using ScratchDbasis = Kokkos::View<T[nq][nq], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using ScratchPkt    = Kokkos::View<Pkt[nq][C::nelmtPerBatch][nq][C::nqStride], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using ScratchVec    = Kokkos::View<T[C::ncomp][nq][C::nelmtPerBatch][nq][C::nqStride], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using ScratchScalar = Kokkos::View<T[nq][C::nelmtPerBatch][nq][C::nqStride], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using PolicyType    = Kokkos::TeamPolicy<ExecSpace>;
    using MemberType    = typename PolicyType::member_type;

    double sum = 0.0;
    std::vector<double> results(3);
    {
        // Small 1D basis/dbasis tables captured by value for uniform compile-time constant lookups
        Kokkos::Array<T, C::nm * nq> c_basis;
        for(unsigned int i = 0u; i < C::nm * nq; ++i) c_basis[i] = basis[i];
        Kokkos::Array<T, C::nq2> c_dbasis;
        for(unsigned int i = 0u; i < C::nq2; ++i) c_dbasis[i] = dbasis[i];

        Kokkos::View<T*> d_dbasis(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_dbasis"), C::nq2);
        Kokkos::deep_copy(d_dbasis, Kokkos::View<const T*, Kokkos::HostSpace>(dbasis, C::nq2));

        const std::size_t nCompStride = nelmt * C::nm3;
        const std::size_t nTotalM     = static_cast<std::size_t>(C::ncomp) * nCompStride;
        const std::size_t nTotalG     = nelmt * 10u * C::nq3;

        Kokkos::View<T*> d_G(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_G"), nTotalG);
        Kokkos::View<T*> d_in(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_in"), nTotalM);
        Kokkos::View<T*> d_out(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), nTotalM);
        Kokkos::deep_copy(d_G, Kokkos::View<const T*, Kokkos::HostSpace>(G, nTotalG));
        Kokkos::deep_copy(d_in, Kokkos::View<const T*, Kokkos::HostSpace>(in, nTotalM));

        Kokkos::View<const T*, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_G_ro(d_G);
        Kokkos::View<const T*, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_in_ro(d_in);

        const std::size_t  nbatches   = (nelmt + C::nelmtPerBatch - 1u) / C::nelmtPerBatch;
        const unsigned int numBlocks  = hex_num_blocks<T>(nelmt, nq, maxBlockSize);
        const std::size_t  dataBytes  = C::useFastPath
                                      ? (2u * ScratchPkt::shmem_size())
                                      : (ScratchVec::shmem_size() + 2u * ScratchScalar::shmem_size());
        const std::size_t  shmemBytes = ScratchDbasis::shmem_size() + dataBytes + 64u;
        const T two_mu = static_cast<T>(2) * mu;

        PolicyType policy(numBlocks, C::teamSize);
        policy.set_scratch_size(0, Kokkos::PerTeam(shmemBytes));

        Timer kokkosTimer;
        double time_kokkos = std::numeric_limits<double>::max();

        for(unsigned int t = 0u; t < ntests; ++t) {
            kokkosTimer.start();
            Kokkos::parallel_for(policy, KOKKOS_LAMBDA(MemberType team) {
                (void)nbatches; (void)nelmt; (void)nCompStride;
                (void)d_in_ro;  (void)d_G_ro; (void)d_out;
                (void)c_basis;  (void)c_dbasis;
                (void)lambda;   (void)mu;     (void)two_mu;

                ScratchDbasis s_D(team.team_scratch(0));

                const unsigned int tid        = team.team_rank();
                const unsigned int leagueSize = team.league_size();

                // Cache dbasis in shared memory for thread-indexed (q, r) lookups
                for(unsigned int idx = tid; idx < C::nq2; idx += C::teamSize) {
                    s_D(idx / nq, idx % nq) = d_dbasis(idx);
                }
                team.team_barrier();

                // Hoist all 2D-pencil thread coordinates outside the element-batch loop
                const unsigned int d0_e  = tid / C::nm2;
                const unsigned int d0_jk = tid % C::nm2;
                const unsigned int d0_j  = d0_jk / C::nm;
                const unsigned int d0_k  = d0_jk % C::nm;

                const unsigned int d1_p   = tid / (C::nelmtPerBatch * C::nm);
                const unsigned int d1_rem = tid % (C::nelmtPerBatch * C::nm);
                const unsigned int d1_e   = d1_rem / C::nm;
                const unsigned int d1_k   = d1_rem % C::nm;

                const unsigned int d2_p   = tid / (C::nelmtPerBatch * nq);
                const unsigned int d2_rem = tid % (C::nelmtPerBatch * nq);
                const unsigned int d2_e   = d2_rem / nq;
                const unsigned int d2_q   = d2_rem % nq;

                const unsigned int q_e  = tid / C::nq2;
                const unsigned int q_qr = tid % C::nq2;
                const unsigned int q_q  = q_qr / nq;
                const unsigned int q_r  = q_qr % nq;

                if constexpr (C::useFastPath) {
                    ScratchPkt s_u(team.team_scratch(0));
                    ScratchPkt s_w(team.team_scratch(0));

                    #pragma unroll 1
                    for(std::size_t eb = team.league_rank(); eb < nbatches; eb += leagueSize) {
                        const std::size_t  batchOffset = eb * C::nelmtPerBatch;
                        const std::size_t  remaining   = nelmt - batchOffset;
                        const unsigned int c_nelmt     = (C::nelmtPerBatch < remaining)
                                                       ? C::nelmtPerBatch
                                                       : static_cast<unsigned int>(remaining);

                        // Stage 1 Dir 0: d_in -> vectorized s_u[p][e][j][k]
                        if(d0_e < c_nelmt) {
                            const std::size_t elemBase = (batchOffset + d0_e) * C::nm3 + d0_jk;
                            T r_p0[C::nm], r_p1[C::nm], r_p2[C::nm];
                            #pragma unroll
                            for(unsigned int i = 0u; i < C::nm; ++i) {
                                const std::size_t off = elemBase + i * C::nm2;
                                r_p0[i] = d_in_ro(0u * nCompStride + off);
                                r_p1[i] = d_in_ro(1u * nCompStride + off);
                                r_p2[i] = d_in_ro(2u * nCompStride + off);
                            }
                            #pragma unroll
                            for(unsigned int p = 0u; p < nq; ++p) {
                                Pkt outPkt{};
                                #pragma unroll
                                for(unsigned int i = 0u; i < C::nm; ++i) {
                                    const T b = c_basis[i * nq + p];
                                    outPkt.v[0] += b * r_p0[i];
                                    outPkt.v[1] += b * r_p1[i];
                                    outPkt.v[2] += b * r_p2[i];
                                }
                                s_u(p, d0_e, d0_j, d0_k) = outPkt;
                            }
                        }
                        team.team_barrier();

                        // Stage 1 Dir 1: s_u -> s_w
                        if(d1_p < nq && d1_e < c_nelmt) {
                            Pkt r_q[C::nm];
                            #pragma unroll
                            for(unsigned int j = 0u; j < C::nm; ++j) {
                                r_q[j] = s_u(d1_p, d1_e, j, d1_k);
                            }
                            #pragma unroll
                            for(unsigned int q = 0u; q < nq; ++q) {
                                Pkt outPkt{};
                                #pragma unroll
                                for(unsigned int j = 0u; j < C::nm; ++j) {
                                    const T b = c_basis[j * nq + q];
                                    outPkt.v[0] += b * r_q[j].v[0];
                                    outPkt.v[1] += b * r_q[j].v[1];
                                    outPkt.v[2] += b * r_q[j].v[2];
                                }
                                s_w(d1_p, d1_e, q, d1_k) = outPkt;
                            }
                        }
                        team.team_barrier();

                        // Stage 1 Dir 2: s_w -> s_u
                        if(d2_e < c_nelmt) {
                            Pkt r_r[C::nm];
                            #pragma unroll
                            for(unsigned int k = 0u; k < C::nm; ++k) {
                                r_r[k] = s_w(d2_p, d2_e, d2_q, k);
                            }
                            #pragma unroll
                            for(unsigned int r = 0u; r < nq; ++r) {
                                Pkt outPkt{};
                                #pragma unroll
                                for(unsigned int k = 0u; k < C::nm; ++k) {
                                    const T b = c_basis[k * nq + r];
                                    outPkt.v[0] += b * r_r[k].v[0];
                                    outPkt.v[1] += b * r_r[k].v[1];
                                    outPkt.v[2] += b * r_r[k].v[2];
                                }
                                s_u(d2_p, d2_e, d2_q, r) = outPkt;
                            }
                        }
                        team.team_barrier();

                        // Stage 2: Forward derivatives, constitutive law, pullback (2-buffer scratch)
                        T r_fr0[nq], r_fr1[nq], r_fr2[nq];
                        T r_ft0[nq], r_ft1[nq], r_ft2[nq];
                        if(q_e < c_nelmt) {
                            T r_p0[nq], r_p1[nq], r_p2[nq];
                            T r_q[C::preloadD ? nq : 1u], r_r[C::preloadD ? nq : 1u];
                            #pragma unroll
                            for(unsigned int n = 0u; n < nq; ++n) {
                                const Pkt up = s_u(n, q_e, q_q, q_r);
                                r_p0[n] = up.v[0];
                                r_p1[n] = up.v[1];
                                r_p2[n] = up.v[2];
                                if constexpr (C::preloadD) {
                                    r_q[n] = s_D(n, q_q);
                                    r_r[n] = s_D(n, q_r);
                                }
                            }

                            const std::size_t g_elem_base = (batchOffset + q_e) * 10u * C::nq3 + q_qr;

                            #pragma unroll
                            for(unsigned int p = 0u; p < nq; ++p) {
                                const std::size_t g_base = g_elem_base + p * C::nq2;
                                const T wdetJ = d_G_ro(g_base);
                                T J[3][3];
                                #pragma unroll
                                for(unsigned int d = 0u; d < 3u; ++d) {
                                    #pragma unroll
                                    for(unsigned int a = 0u; a < 3u; ++a) {
                                        J[d][a] = d_G_ro(g_base + (1u + 3u * d + a) * C::nq3);
                                    }
                                }

                                T du[3][3] = {};
                                #pragma unroll
                                for(unsigned int n = 0u; n < nq; ++n) {
                                    const T dp = c_dbasis[n * nq + p];
                                    T dq, dr;
                                    if constexpr (C::preloadD) { dq = r_q[n]; dr = r_r[n]; }
                                    else                       { dq = s_D(n, q_q); dr = s_D(n, q_r); }
                                    const Pkt uq = s_u(p, q_e, n, q_r);
                                    const Pkt ur = s_u(p, q_e, q_q, n);

                                    du[0][0] += dp * r_p0[n]; du[1][0] += dq * uq.v[0]; du[2][0] += dr * ur.v[0];
                                    du[0][1] += dp * r_p1[n]; du[1][1] += dq * uq.v[1]; du[2][1] += dr * ur.v[1];
                                    du[0][2] += dp * r_p2[n]; du[1][2] += dq * uq.v[2]; du[2][2] += dr * ur.v[2];
                                }

                                T f[3][3];
                                eval_elasticity_fluxes(du, J, wdetJ, lambda, mu, two_mu, f);

                                r_fr0[p] = f[0][0]; r_fr1[p] = f[1][0]; r_fr2[p] = f[2][0];
                                Pkt fsPkt{};
                                fsPkt.v[0] = f[0][1]; fsPkt.v[1] = f[1][1]; fsPkt.v[2] = f[2][1];
                                s_w(p, q_e, q_q, q_r) = fsPkt;
                                r_ft0[p] = f[0][2]; r_ft1[p] = f[1][2]; r_ft2[p] = f[2][2];
                            }
                        }
                        team.team_barrier();

                        // Overlay t-fluxes onto now-dead s_u
                        if(q_e < c_nelmt) {
                            #pragma unroll
                            for(unsigned int p = 0u; p < nq; ++p) {
                                Pkt ftPkt{};
                                ftPkt.v[0] = r_ft0[p]; ftPkt.v[1] = r_ft1[p]; ftPkt.v[2] = r_ft2[p];
                                s_u(p, q_e, q_q, q_r) = ftPkt;
                            }
                        }
                        team.team_barrier();

                        // Stage 3 Step 8: Adjoint D^T reading s_w (=rqs) & s_u (=rqt), reusing r_ft regs for y
                        if(q_e < c_nelmt) {
                            T r_q[C::preloadD ? nq : 1u], r_r[C::preloadD ? nq : 1u];
                            if constexpr (C::preloadD) {
                                #pragma unroll
                                for(unsigned int n = 0u; n < nq; ++n) {
                                    r_q[n] = s_D(q_q, n);
                                    r_r[n] = s_D(q_r, n);
                                }
                            }
                            #pragma unroll
                            for(unsigned int p = 0u; p < nq; ++p) {
                                T acc0 = T(0), acc1 = T(0), acc2 = T(0);
                                #pragma unroll
                                for(unsigned int n = 0u; n < nq; ++n) {
                                    const T dp = c_dbasis[p * nq + n];
                                    T dq, dr;
                                    if constexpr (C::preloadD) { dq = r_q[n]; dr = r_r[n]; }
                                    else                       { dq = s_D(q_q, n); dr = s_D(q_r, n); }
                                    const Pkt fs = s_w(p, q_e, n, q_r);
                                    const Pkt ft = s_u(p, q_e, q_q, n);

                                    acc0 += r_fr0[n] * dp + fs.v[0] * dq + ft.v[0] * dr;
                                    acc1 += r_fr1[n] * dp + fs.v[1] * dq + ft.v[1] * dr;
                                    acc2 += r_fr2[n] * dp + fs.v[2] * dq + ft.v[2] * dr;
                                }
                                r_ft0[p] = acc0; r_ft1[p] = acc1; r_ft2[p] = acc2;
                            }
                        }
                        team.team_barrier();

                        if(q_e < c_nelmt) {
                            #pragma unroll
                            for(unsigned int p = 0u; p < nq; ++p) {
                                Pkt yPkt{};
                                yPkt.v[0] = r_ft0[p]; yPkt.v[1] = r_ft1[p]; yPkt.v[2] = r_ft2[p];
                                s_u(p, q_e, q_q, q_r) = yPkt;
                            }
                        }
                        team.team_barrier();

                        // Step 9: B^T dir 2 (s_u -> s_w)
                        if(d2_e < c_nelmt) {
                            Pkt r_r[nq];
                            #pragma unroll
                            for(unsigned int r = 0u; r < nq; ++r) {
                                r_r[r] = s_u(d2_p, d2_e, d2_q, r);
                            }
                            #pragma unroll
                            for(unsigned int k = 0u; k < C::nm; ++k) {
                                Pkt outPkt{};
                                #pragma unroll
                                for(unsigned int r = 0u; r < nq; ++r) {
                                    const T b = c_basis[k * nq + r];
                                    outPkt.v[0] += b * r_r[r].v[0];
                                    outPkt.v[1] += b * r_r[r].v[1];
                                    outPkt.v[2] += b * r_r[r].v[2];
                                }
                                s_w(d2_p, d2_e, d2_q, k) = outPkt;
                            }
                        }
                        team.team_barrier();

                        // Step 10: B^T dir 1 (s_w -> s_u)
                        if(d1_p < nq && d1_e < c_nelmt) {
                            Pkt r_q[nq];
                            #pragma unroll
                            for(unsigned int q = 0u; q < nq; ++q) {
                                r_q[q] = s_w(d1_p, d1_e, q, d1_k);
                            }
                            #pragma unroll
                            for(unsigned int j = 0u; j < C::nm; ++j) {
                                Pkt outPkt{};
                                #pragma unroll
                                for(unsigned int q = 0u; q < nq; ++q) {
                                    const T b = c_basis[j * nq + q];
                                    outPkt.v[0] += b * r_q[q].v[0];
                                    outPkt.v[1] += b * r_q[q].v[1];
                                    outPkt.v[2] += b * r_q[q].v[2];
                                }
                                s_u(d1_p, d1_e, j, d1_k) = outPkt;
                            }
                        }
                        team.team_barrier();

                        // Step 11: B^T dir 0 (s_u -> d_out)
                        if(d0_e < c_nelmt) {
                            const std::size_t elemBase = (batchOffset + d0_e) * C::nm3 + d0_jk;
                            Pkt r_p[nq];
                            #pragma unroll
                            for(unsigned int p = 0u; p < nq; ++p) {
                                r_p[p] = s_u(p, d0_e, d0_j, d0_k);
                            }
                            #pragma unroll
                            for(unsigned int i = 0u; i < C::nm; ++i) {
                                T acc0 = T(0), acc1 = T(0), acc2 = T(0);
                                #pragma unroll
                                for(unsigned int p = 0u; p < nq; ++p) {
                                    const T b = c_basis[i * nq + p];
                                    acc0 += b * r_p[p].v[0];
                                    acc1 += b * r_p[p].v[1];
                                    acc2 += b * r_p[p].v[2];
                                }
                                const std::size_t off = elemBase + i * C::nm2;
                                d_out(0u * nCompStride + off) = acc0;
                                d_out(1u * nCompStride + off) = acc1;
                                d_out(2u * nCompStride + off) = acc2;
                            }
                        }

                        if(eb + leagueSize < nbatches) {
                            team.team_barrier();
                        }
                    }
                } else {
                    // Compact 5-buffer scalar path (s_u[3] + s_rqs + s_rqt) for high-p FP32/FP64
                    // within portable 48 KB CUDA / 64 KB SLM/LDS limits
                    ScratchVec    s_u(team.team_scratch(0));
                    ScratchScalar s_rqs(team.team_scratch(0));
                    ScratchScalar s_rqt(team.team_scratch(0));

                    #pragma unroll 1
                    for(std::size_t eb = team.league_rank(); eb < nbatches; eb += leagueSize) {
                        const std::size_t  batchOffset = eb * C::nelmtPerBatch;
                        const std::size_t  remaining   = nelmt - batchOffset;
                        const unsigned int c_nelmt     = (C::nelmtPerBatch < remaining)
                                                       ? C::nelmtPerBatch
                                                       : static_cast<unsigned int>(remaining);

                        #pragma unroll
                        for(unsigned int c = 0u; c < C::ncomp; ++c) {
                            if(d0_e < c_nelmt) {
                                const std::size_t base = c * nCompStride + (batchOffset + d0_e) * C::nm3 + d0_jk;
                                T r_p[C::nm];
                                #pragma unroll
                                for(unsigned int i = 0u; i < C::nm; ++i) r_p[i] = d_in_ro(base + i * C::nm2);
                                #pragma unroll
                                for(unsigned int p = 0u; p < nq; ++p) {
                                    T acc = T(0);
                                    #pragma unroll
                                    for(unsigned int i = 0u; i < C::nm; ++i) acc += c_basis[i * nq + p] * r_p[i];
                                    s_u(c, p, d0_e, d0_j, d0_k) = acc;
                                }
                            }
                            team.team_barrier();

                            if(d1_p < nq && d1_e < c_nelmt) {
                                T r_q[C::nm];
                                #pragma unroll
                                for(unsigned int j = 0u; j < C::nm; ++j) r_q[j] = s_u(c, d1_p, d1_e, j, d1_k);
                                #pragma unroll
                                for(unsigned int q = 0u; q < nq; ++q) {
                                    T acc = T(0);
                                    #pragma unroll
                                    for(unsigned int j = 0u; j < C::nm; ++j) acc += c_basis[j * nq + q] * r_q[j];
                                    s_rqs(d1_p, d1_e, q, d1_k) = acc;
                                }
                            }
                            team.team_barrier();

                            if(d2_e < c_nelmt) {
                                T r_r[C::nm];
                                #pragma unroll
                                for(unsigned int k = 0u; k < C::nm; ++k) r_r[k] = s_rqs(d2_p, d2_e, d2_q, k);
                                #pragma unroll
                                for(unsigned int r = 0u; r < nq; ++r) {
                                    T acc = T(0);
                                    #pragma unroll
                                    for(unsigned int k = 0u; k < C::nm; ++k) acc += c_basis[k * nq + r] * r_r[k];
                                    s_u(c, d2_p, d2_e, d2_q, r) = acc;
                                }
                            }
                            team.team_barrier();
                        }

                        T r_fr0[nq], r_fr1[nq], r_fr2[nq];
                        T r_f1s[nq], r_f1t[nq], r_f2s[nq], r_f2t[nq];

                        if(q_e < c_nelmt) {
                            T r_p0[nq], r_p1[nq], r_p2[nq];
                            T r_q[nq], r_r[nq];
                            #pragma unroll
                            for(unsigned int n = 0u; n < nq; ++n) {
                                r_p0[n] = s_u(0u, n, q_e, q_q, q_r);
                                r_p1[n] = s_u(1u, n, q_e, q_q, q_r);
                                r_p2[n] = s_u(2u, n, q_e, q_q, q_r);
                                r_q[n]  = s_D(n, q_q);
                                r_r[n]  = s_D(n, q_r);
                            }

                            const std::size_t g_elem_base = (batchOffset + q_e) * 10u * C::nq3 + q_qr;

                            #pragma unroll
                            for(unsigned int p = 0u; p < nq; ++p) {
                                const std::size_t g_base = g_elem_base + p * C::nq2;
                                const T wdetJ = d_G_ro(g_base);
                                T J[3][3];
                                #pragma unroll
                                for(unsigned int d = 0u; d < 3u; ++d) {
                                    #pragma unroll
                                    for(unsigned int a = 0u; a < 3u; ++a) {
                                        J[d][a] = d_G_ro(g_base + (1u + 3u * d + a) * C::nq3);
                                    }
                                }

                                T du[3][3] = {};
                                #pragma unroll
                                for(unsigned int n = 0u; n < nq; ++n) {
                                    const T dp = c_dbasis[n * nq + p];
                                    const T dq = r_q[n];
                                    const T dr = r_r[n];
                                    du[0][0] += dp * r_p0[n]; du[1][0] += dq * s_u(0u, p, q_e, n, q_r); du[2][0] += dr * s_u(0u, p, q_e, q_q, n);
                                    du[0][1] += dp * r_p1[n]; du[1][1] += dq * s_u(1u, p, q_e, n, q_r); du[2][1] += dr * s_u(1u, p, q_e, q_q, n);
                                    du[0][2] += dp * r_p2[n]; du[1][2] += dq * s_u(2u, p, q_e, n, q_r); du[2][2] += dr * s_u(2u, p, q_e, q_q, n);
                                }

                                T f[3][3];
                                eval_elasticity_fluxes(du, J, wdetJ, lambda, mu, two_mu, f);

                                r_fr0[p] = f[0][0]; s_rqs(p, q_e, q_q, q_r) = f[0][1]; s_rqt(p, q_e, q_q, q_r) = f[0][2];
                                r_fr1[p] = f[1][0]; r_f1s[p]                = f[1][1]; r_f1t[p]                = f[1][2];
                                r_fr2[p] = f[2][0]; r_f2s[p]                = f[2][1]; r_f2t[p]                = f[2][2];
                            }
                        }
                        team.team_barrier();

                        #pragma unroll
                        for(unsigned int c = 0u; c < C::ncomp; ++c) {
                            if(c > 0u) {
                                if(q_e < c_nelmt) {
                                    #pragma unroll
                                    for(unsigned int p = 0u; p < nq; ++p) {
                                        s_rqs(p, q_e, q_q, q_r) = (c == 1u) ? r_f1s[p] : r_f2s[p];
                                        s_rqt(p, q_e, q_q, q_r) = (c == 1u) ? r_f1t[p] : r_f2t[p];
                                    }
                                }
                                team.team_barrier();
                            }

                            if(q_e < c_nelmt) {
                                T r_q[nq], r_r[nq];
                                #pragma unroll
                                for(unsigned int n = 0u; n < nq; ++n) {
                                    r_q[n] = s_D(q_q, n);
                                    r_r[n] = s_D(q_r, n);
                                }
                                #pragma unroll
                                for(unsigned int p = 0u; p < nq; ++p) {
                                    T acc = T(0);
                                    #pragma unroll
                                    for(unsigned int n = 0u; n < nq; ++n) {
                                        const T rfn = (c == 0u) ? r_fr0[n] : ((c == 1u) ? r_fr1[n] : r_fr2[n]);
                                        acc += rfn * c_dbasis[p * nq + n]
                                             + s_rqs(p, q_e, n, q_r) * r_q[n]
                                             + s_rqt(p, q_e, q_q, n) * r_r[n];
                                    }
                                    s_u(0u, p, q_e, q_q, q_r) = acc;
                                }
                            }
                            team.team_barrier();

                            if(d2_e < c_nelmt) {
                                T r_r[nq];
                                #pragma unroll
                                for(unsigned int r = 0u; r < nq; ++r) r_r[r] = s_u(0u, d2_p, d2_e, d2_q, r);
                                #pragma unroll
                                for(unsigned int k = 0u; k < C::nm; ++k) {
                                    T acc = T(0);
                                    #pragma unroll
                                    for(unsigned int r = 0u; r < nq; ++r) acc += c_basis[k * nq + r] * r_r[r];
                                    s_rqs(d2_p, d2_e, d2_q, k) = acc;
                                }
                            }
                            team.team_barrier();

                            if(d1_p < nq && d1_e < c_nelmt) {
                                T r_q[nq];
                                #pragma unroll
                                for(unsigned int q = 0u; q < nq; ++q) r_q[q] = s_rqs(d1_p, d1_e, q, d1_k);
                                #pragma unroll
                                for(unsigned int j = 0u; j < C::nm; ++j) {
                                    T acc = T(0);
                                    #pragma unroll
                                    for(unsigned int q = 0u; q < nq; ++q) acc += c_basis[j * nq + q] * r_q[q];
                                    s_u(0u, d1_p, d1_e, j, d1_k) = acc;
                                }
                            }
                            team.team_barrier();

                            if(d0_e < c_nelmt) {
                                const std::size_t base = c * nCompStride + (batchOffset + d0_e) * C::nm3 + d0_jk;
                                T r_p[nq];
                                #pragma unroll
                                for(unsigned int p = 0u; p < nq; ++p) r_p[p] = s_u(0u, p, d0_e, d0_j, d0_k);
                                #pragma unroll
                                for(unsigned int i = 0u; i < C::nm; ++i) {
                                    T acc = T(0);
                                    #pragma unroll
                                    for(unsigned int p = 0u; p < nq; ++p) acc += c_basis[i * nq + p] * r_p[p];
                                    d_out(base + i * C::nm2) = acc;
                                }
                            }
                            if(c + 1u < C::ncomp || eb + leagueSize < nbatches) {
                                team.team_barrier();
                            }
                        }
                    }
                }
            });
            Kokkos::fence();
            kokkosTimer.stop();
            time_kokkos = std::min(time_kokkos, kokkosTimer.elapsedSeconds());
        }

        Kokkos::parallel_reduce(nTotalM,
            KOKKOS_LAMBDA(const std::size_t i, double& val) {
                const double v = static_cast<double>(d_out(i));
                val += v * v;
            },
            sum);

        Kokkos::deep_copy(Kokkos::View<T*, Kokkos::HostSpace>(out, nTotalM), d_out);

        results[0] = 1.0e-9 * static_cast<double>(nTotalM) / time_kokkos;
        results[1] = sum;
        results[2] = time_kokkos;
    }

    return results;
}

} // namespace Parallel
} // namespace LinearElasticity

#endif // LINEAR_ELASTICITY_HPP