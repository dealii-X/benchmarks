#ifndef KOKKOS_LINEAR_ELASTICITY_TETRAHEDRON_HPP
#define KOKKOS_LINEAR_ELASTICITY_TETRAHEDRON_HPP

#include <Kokkos_Core.hpp>
#include <timer.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace LinearElasticity {
namespace Parallel {

// Portable 128-bit aligned packet: width = 4 for FP32, width = 2 for FP64
template <typename T>
struct alignas(16) VecPacket {
    static constexpr unsigned int width = (sizeof(T) <= 16u) ? (16u / sizeof(T)) : 1u;
    T v[width];
};

constexpr unsigned int tet_elements_per_batch(
    const unsigned int nm, const unsigned int nq, const unsigned int blockSize = 256u)
{
    const unsigned int workPerElem = (nq > 3u * nm) ? nq : (3u * nm);
    return (blockSize >= workPerElem) ? (blockSize / workPerElem) : 1u;
}

constexpr unsigned int tet_num_blocks(
    const unsigned int nelmt, const unsigned int nm, const unsigned int nq, const unsigned int blockSize = 256u)
{
    const unsigned int nelmtPerBatch = tet_elements_per_batch(nm, nq, blockSize);
    const unsigned int nbatches      = (nelmt + nelmtPerBatch - 1u) / nelmtPerBatch;
    constexpr unsigned int minBlocks = 512u;
    if(nbatches <= minBlocks) {
        return nbatches;
    }
    const unsigned int amortized = (nbatches + 15u) / 16u;
    return (amortized > minBlocks) ? amortized : minBlocks;
}

// Compile-time tiling and portable 32 KB scratch budget (fits >= 2 blocks/CU on 64 KB LDS/SLM GPUs)
template <typename T, unsigned int nm, unsigned int nq, unsigned int blockSize>
struct TetConfig {
    using Packet = VecPacket<T>;
    static constexpr unsigned int ncomp         = 3u;
    static constexpr unsigned int W             = Packet::width;
    static constexpr unsigned int nmW           = (nm + W - 1u) / W;
    static constexpr unsigned int nDbPkts       = 3u * nq * nmW;
    static constexpr unsigned int nelmtPerBatch = tet_elements_per_batch(nm, nq, blockSize);
    static constexpr unsigned int inStride      = nelmtPerBatch * nm;
    static constexpr unsigned int inPktStride   = nelmtPerBatch * nmW;
    static constexpr unsigned int fluxStride    = nelmtPerBatch * nq;
    static constexpr unsigned int nFluxPkts     = 9u / W;
    static constexpr unsigned int sqSplit       = blockSize / inPktStride;

    static constexpr std::size_t dbBytes    = nDbPkts * sizeof(Packet);
    static constexpr std::size_t inBytes    = ncomp * inPktStride * sizeof(Packet);
    static constexpr std::size_t fluxBytes  = nFluxPkts * fluxStride * sizeof(Packet) + fluxStride * sizeof(T);
    static constexpr std::size_t redBytes   = ncomp * sqSplit * inPktStride * sizeof(Packet);
    static constexpr bool        useShmemDb = (dbBytes + inBytes + (fluxBytes > redBytes ? fluxBytes : redBytes)) <= 32768u;
};

template <typename T, const unsigned int nm, const unsigned int nq, const unsigned int blockSize = 256u>
std::vector<double> Kokkos_LinearElasticityOperator(
    const unsigned int nelmt, const unsigned int threadsPerBlock,
    const T* dbasis0, const T* dbasis1, const T* dbasis2,
    const T* G, const T* in, T* out, const unsigned int ntests,
    const T lambda = static_cast<T>(1), const T mu = static_cast<T>(1))
{
    using C      = TetConfig<T, nm, nq, blockSize>;
    using Packet = typename C::Packet;

    static_assert(blockSize >= 64u && blockSize >= nq && blockSize >= 3u * nm,
                  "blockSize must be at least max(64, nq, 3 * nm).");
    static_assert(C::sqSplit >= 1u && C::sqSplit * C::inPktStride <= blockSize, "Invalid split-q mapping.");
    static_assert(9u % C::W == 1u, "Expected 128-bit packet for 4-byte or 8-byte scalar type.");
    (void)threadsPerBlock;

    using ExecSpace    = Kokkos::DefaultExecutionSpace;
    using ScratchSpace = typename ExecSpace::scratch_memory_space;
    using ScratchDb    = Kokkos::View<Packet[3u][nq][C::nmW], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using ScratchIn    = Kokkos::View<Packet[C::ncomp][C::nelmtPerBatch][C::nmW], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using ScratchFluxP = Kokkos::View<Packet[C::nFluxPkts][C::fluxStride], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using ScratchFluxR = Kokkos::View<T[C::fluxStride], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using ScratchRed   = Kokkos::View<Packet[C::ncomp][C::sqSplit][C::nelmtPerBatch][C::nmW], Kokkos::LayoutRight, ScratchSpace, Kokkos::MemoryUnmanaged>;
    using PolicyType   = Kokkos::TeamPolicy<ExecSpace>;
    using MemberType   = typename PolicyType::member_type;

    double sum = 0.0;
    std::vector<double> results(3);
    {
        // Pack derivative basis as [3][nq][nmW] of 128-bit packets (zero-padded to nmW * W)
        Kokkos::View<Packet*, Kokkos::HostSpace> h_db(Kokkos::view_alloc(Kokkos::WithoutInitializing, "h_db"), C::nDbPkts);
        const T* src[3] = { dbasis0, dbasis1, dbasis2 };
        for(unsigned int d = 0u; d < 3u; ++d) {
            for(unsigned int q = 0u; q < nq; ++q) {
                for(unsigned int k = 0u; k < C::nmW; ++k) {
                    Packet pkt{};
                    for(unsigned int j = 0u; j < C::W; ++j) {
                        const unsigned int i = k * C::W + j;
                        pkt.v[j] = (i < nm) ? src[d][static_cast<std::size_t>(i) * nq + q] : T(0);
                    }
                    h_db((d * nq + q) * C::nmW + k) = pkt;
                }
            }
        }
        Kokkos::View<Packet*> d_db(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_db"), C::nDbPkts);
        Kokkos::deep_copy(d_db, h_db);
        Kokkos::View<const Packet*, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_db_ro(d_db);

        const std::size_t nCompStride = static_cast<std::size_t>(nelmt) * nm;
        const std::size_t nTotalM     = static_cast<std::size_t>(C::ncomp) * nCompStride;
        const std::size_t nTotalG     = static_cast<std::size_t>(nelmt) * 10u * nq;

        Kokkos::View<T*> d_G(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_G"), nTotalG);
        Kokkos::View<T*> d_in(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_in"), nTotalM);
        Kokkos::View<T*> d_out(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), nTotalM);
        Kokkos::deep_copy(d_G, Kokkos::View<const T*, Kokkos::HostSpace>(G, nTotalG));
        Kokkos::deep_copy(d_in, Kokkos::View<const T*, Kokkos::HostSpace>(in, nTotalM));
        Kokkos::View<const T*, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_G_ro(d_G);

        const unsigned int nbatches   = (nelmt + C::nelmtPerBatch - 1u) / C::nelmtPerBatch;
        const unsigned int numBlocks  = tet_num_blocks(nelmt, nm, nq, blockSize);
        const std::size_t  stageBytes = std::max(ScratchFluxP::shmem_size() + ScratchFluxR::shmem_size(),
                                                 ScratchRed::shmem_size());
        const std::size_t  shmemBytes = (C::useShmemDb ? ScratchDb::shmem_size() : 0u)
                                      + ScratchIn::shmem_size() + stageBytes + alignof(Packet);
        const T two_mu = static_cast<T>(2) * mu;

        PolicyType policy(numBlocks, blockSize);
        policy.set_scratch_size(0, Kokkos::PerTeam(shmemBytes));

        Timer kokkosTimer;
        double time_kokkos = std::numeric_limits<double>::max();

        for(unsigned int t = 0u; t < ntests; ++t) {
            kokkosTimer.start();
            Kokkos::parallel_for(policy, KOKKOS_LAMBDA(MemberType team) {
                (void)d_db_ro;
                ScratchDb s_db;
                if constexpr (C::useShmemDb) {
                    s_db = ScratchDb(team.team_scratch(0));
                }
                ScratchIn    s_in(team.team_scratch(0));
                auto         fluxScratch = team.team_scratch(0);
                auto         redScratch  = fluxScratch;
                ScratchFluxP s_fluxP(fluxScratch);
                ScratchFluxR s_fluxR(fluxScratch);
                ScratchRed   s_red(redScratch);

                const unsigned int tid        = team.team_rank();
                const unsigned int leagueSize = team.league_size();

                // Cache derivative basis in shared memory when within the 32 KB portable budget
                if constexpr (C::useShmemDb) {
                    for(unsigned int idx = tid; idx < C::nDbPkts; idx += blockSize) {
                        const unsigned int d   = idx / (nq * C::nmW);
                        const unsigned int rem = idx % (nq * C::nmW);
                        s_db(d, rem / C::nmW, rem % C::nmW) = d_db_ro(idx);
                    }
                }
                if constexpr (nm % C::W != 0u) {
                    const Packet zero{};
                    for(unsigned int idx = tid; idx < C::ncomp * C::inPktStride; idx += blockSize) {
                        const unsigned int c = idx / C::inPktStride;
                        const unsigned int r = idx % C::inPktStride;
                        s_in(c, r / C::nmW, r % C::nmW) = zero;
                    }
                    team.team_barrier();
                }

                const unsigned int in_c   = tid / C::inStride;
                const unsigned int in_rem = tid % C::inStride;
                const unsigned int in_e   = in_rem / nm;
                const unsigned int in_i   = in_rem % nm;
                const unsigned int in_k   = in_i / C::W;
                const unsigned int in_j   = in_i % C::W;

                const unsigned int q_e    = tid / nq;
                const unsigned int q_p    = tid % nq;

                const unsigned int adj_qs = tid / C::inPktStride;
                const unsigned int adj_r  = tid % C::inPktStride;
                const unsigned int adj_e  = adj_r / C::nmW;
                const unsigned int adj_k  = adj_r % C::nmW;

                for(unsigned int eb = team.league_rank(); eb < nbatches; eb += leagueSize) {
                    const std::size_t  batchOffset = static_cast<std::size_t>(eb) * C::nelmtPerBatch;
                    const unsigned int remaining   = static_cast<unsigned int>(nelmt - batchOffset);
                    const unsigned int c_nelmt     = (C::nelmtPerBatch < remaining) ? C::nelmtPerBatch : remaining;

                    // Step 1: Coalesced load d_in -> s_in[c][e][k].v[j]
                    if(in_c < C::ncomp && in_e < c_nelmt) {
                        s_in(in_c, in_e, in_k).v[in_j] = d_in(in_c * nCompStride + batchOffset * nm + in_rem);
                    }
                    team.team_barrier();

                    // Step 2 & 3: Forward derivatives, chain rule, constitutive law, 128-bit flux stores
                    if(q_e < c_nelmt) {
                        const std::size_t g_base = (batchOffset + q_e) * 10u * nq + q_p;
                        const T wdetJ = d_G_ro(g_base);
                        T J[3][3];
                        #pragma unroll
                        for(unsigned int d = 0u; d < 3u; ++d) {
                            #pragma unroll
                            for(unsigned int a = 0u; a < 3u; ++a) {
                                J[d][a] = d_G_ro(g_base + (1u + 3u * d + a) * nq);
                            }
                        }

                        T du[3][3] = {};
                        #pragma unroll 1
                        for(unsigned int k = 0u; k < C::nmW; ++k) {
                            const Packet u0 = s_in(0u, q_e, k);
                            const Packet u1 = s_in(1u, q_e, k);
                            const Packet u2 = s_in(2u, q_e, k);

                            #pragma unroll
                            for(unsigned int d = 0u; d < 3u; ++d) {
                                Packet b;
                                if constexpr (C::useShmemDb) b = s_db(d, q_p, k);
                                else                         b = d_db_ro((d * nq + q_p) * C::nmW + k);
                                #pragma unroll
                                for(unsigned int j = 0u; j < C::W; ++j) {
                                    du[d][0] += b.v[j] * u0.v[j];
                                    du[d][1] += b.v[j] * u1.v[j];
                                    du[d][2] += b.v[j] * u2.v[j];
                                }
                            }
                        }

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

                        T f[9];
                        #pragma unroll
                        for(unsigned int c = 0u; c < 3u; ++c) {
                            #pragma unroll
                            for(unsigned int d = 0u; d < 3u; ++d) {
                                f[3u * c + d] = sig[c][0] * J[d][0] + sig[c][1] * J[d][1] + sig[c][2] * J[d][2];
                            }
                        }

                        #pragma unroll
                        for(unsigned int p = 0u; p < C::nFluxPkts; ++p) {
                            Packet pkt;
                            #pragma unroll
                            for(unsigned int j = 0u; j < C::W; ++j) pkt.v[j] = f[p * C::W + j];
                            s_fluxP(p, tid) = pkt;
                        }
                        s_fluxR(tid) = f[8];
                    }
                    team.team_barrier();

                    // Step 4: Split-q 128-bit adjoint integration
                    Packet acc[3] = {};
                    if(adj_qs < C::sqSplit && adj_e < c_nelmt) {
                        const unsigned int fBase = adj_e * nq;

                        #pragma unroll 1
                        for(unsigned int q = adj_qs; q < nq; q += C::sqSplit) {
                            const unsigned int fIdx = fBase + q;
                            T f[9];
                            #pragma unroll
                            for(unsigned int p = 0u; p < C::nFluxPkts; ++p) {
                                const Packet pkt = s_fluxP(p, fIdx);
                                #pragma unroll
                                for(unsigned int j = 0u; j < C::W; ++j) f[p * C::W + j] = pkt.v[j];
                            }
                            f[8] = s_fluxR(fIdx);

                            #pragma unroll
                            for(unsigned int d = 0u; d < 3u; ++d) {
                                Packet b;
                                if constexpr (C::useShmemDb) b = s_db(d, q, adj_k);
                                else                         b = d_db_ro((d * nq + q) * C::nmW + adj_k);
                                #pragma unroll
                                for(unsigned int j = 0u; j < C::W; ++j) {
                                    acc[0].v[j] += b.v[j] * f[0u + d];
                                    acc[1].v[j] += b.v[j] * f[3u + d];
                                    acc[2].v[j] += b.v[j] * f[6u + d];
                                }
                            }
                        }
                    }
                    team.team_barrier();

                    // Write partial sums at unit-stride tid (s_red overlays s_flux)
                    if(adj_qs < C::sqSplit && adj_e < c_nelmt) {
                        #pragma unroll
                        for(unsigned int c = 0u; c < C::ncomp; ++c) {
                            s_red(c, adj_qs, adj_e, adj_k) = acc[c];
                        }
                    }
                    team.team_barrier();

                    // Step 5: Reduce across sqSplit slices -> coalesced store d_out
                    if(in_c < C::ncomp && in_e < c_nelmt) {
                        T val = T(0);
                        #pragma unroll
                        for(unsigned int s = 0u; s < C::sqSplit; ++s) {
                            val += s_red(in_c, s, in_e, in_k).v[in_j];
                        }
                        d_out(in_c * nCompStride + batchOffset * nm + in_rem) = val;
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

#endif // KOKKOS_LINEAR_ELASTICITY_TETRAHEDRON_HPP