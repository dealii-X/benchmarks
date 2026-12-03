#ifndef KOKKOS_SCALAR_LAPLACE_TETRAHEDRON_HPP
#define KOKKOS_SCALAR_LAPLACE_TETRAHEDRON_HPP

#include <Kokkos_Core.hpp>
#include <timer.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace ScalarLaplace{
namespace Parallel{

// Aligned 4-mode packet for portable 128-bit basis loads (LDG.128 / LDS.128 / ds_read_b128)
template <typename T>
struct alignas(sizeof(T) <= 4u ? 4u * sizeof(T) : 2u * sizeof(T)) ModePacket {
    T v[4];
};

template <typename T, const unsigned int nm, const unsigned int nq, const unsigned int blockSize = 64u>
std::vector<double> Kokkos_LaplaceOperator(const unsigned int nelmt, const unsigned int threadsPerBlock,
    const T* dbasis0, const T* dbasis1, const T* dbasis2,
    const T* G, const T* in, T* out, const unsigned int ntests)
    {
        static_assert(blockSize >= 64u, "Minimum blockSize is 64.");
        (void)threadsPerBlock;

        double sum = 0.0;
        std::vector<double> results(3);
        {
            // Transpose derivative basis to [q][d][nm4] for coalesced 128-bit team loads
            using Packet = ModePacket<T>;
            constexpr unsigned int nm4        = (nm + 3u) / 4u;
            constexpr std::size_t nBasisTotal = static_cast<std::size_t>(nq) * 3u * nm4;

            std::vector<Packet> h_dbasis(nBasisTotal);
            const T* src_ptr[3] = { dbasis0, dbasis1, dbasis2 };
            for(unsigned int q = 0u; q < nq; ++q) {
                for(unsigned int d = 0u; d < 3u; ++d) {
                    for(unsigned int k = 0u; k < nm4; ++k) {
                        Packet pkt{};
                        for(unsigned int j = 0u; j < 4u; ++j) {
                            const unsigned int i = 4u * k + j;
                            pkt.v[j] = (i < nm) ? src_ptr[d][static_cast<std::size_t>(i) * nq + q] : T(0.0);
                        }
                        h_dbasis[(static_cast<std::size_t>(q) * 3u + d) * nm4 + k] = pkt;
                    }
                }
            }

            Kokkos::View<const Packet*, Kokkos::HostSpace> dbasis_view(h_dbasis.data(), nBasisTotal);
            Kokkos::View<Packet*> d_dbasis("d_dbasis", nBasisTotal);
            Kokkos::deep_copy(d_dbasis, dbasis_view);
            Kokkos::View<const Packet*, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_dbasis_ro(d_dbasis);

            const std::size_t nTotalQ = static_cast<std::size_t>(nelmt) * nq;
            const std::size_t nTotalG = static_cast<std::size_t>(6u) * nTotalQ;
            const std::size_t nTotalM = static_cast<std::size_t>(nelmt) * nm;

            Kokkos::View<const T*, Kokkos::HostSpace> G_view(G, nTotalG);
            Kokkos::View<T*> d_G("d_G", nTotalG);
            Kokkos::deep_copy(d_G, G_view);
            Kokkos::View<const T*, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_G_ro(d_G);

            Kokkos::View<const T*, Kokkos::HostSpace> in_view(in, nTotalM);
            Kokkos::View<T*> d_in("d_in", nTotalM);
            Kokkos::deep_copy(d_in, in_view);

            Kokkos::View<T*, Kokkos::HostSpace> out_view(out, nTotalM);
            Kokkos::View<T*> d_out("d_out", nTotalM);

            Timer kokkosTimer;
            double time_kokkos = std::numeric_limits<double>::max();

            // One element per thread, one block per batch; shared buffer reused for in, (s_db + s_du), and out
            constexpr unsigned int s_stride    = nm | 1u;  // odd stride => gcd(s_stride, 32) == 1 (conflict-free)
            constexpr unsigned int qBlk        = (blockSize <= 128u && sizeof(T) <= 4u) ? 8u : 4u;
            constexpr unsigned int dbTileBytes = qBlk * 3u * nm4 * sizeof(Packet);
            constexpr unsigned int duBytes     = 3u * qBlk * blockSize * sizeof(T);
            constexpr unsigned int ioBytes     = blockSize * s_stride * sizeof(T);
            constexpr unsigned int qStageBytes = dbTileBytes + duBytes;
            const unsigned int numBlocks       = (nelmt + blockSize - 1u) / blockSize;
            const unsigned int shmem_size      = (ioBytes > qStageBytes) ? ioBytes : qStageBytes;

            using policy_type = std::conditional_t<
                (nm <= 35u),
                Kokkos::TeamPolicy<Kokkos::LaunchBounds<blockSize, 1u>>,
                Kokkos::TeamPolicy<>>;
            using member_type = typename policy_type::member_type;
            policy_type policy(numBlocks, blockSize);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size + alignof(Packet)));

            for(unsigned int t = 0u; t < ntests; ++t)
            {
                kokkosTimer.start();
                Kokkos::parallel_for(policy,
                    KOKKOS_LAMBDA (member_type team_member){

                        constexpr unsigned int l_nm4     = (nm + 3u) / 4u;
                        constexpr unsigned int l_nmPad   = l_nm4 * 4u;
                        constexpr unsigned int l_stride  = nm | 1u;
                        constexpr unsigned int l_qBlk    = (blockSize <= 128u && sizeof(T) <= 4u) ? 8u : 4u;
                        constexpr unsigned int l_dbBytes = l_qBlk * 3u * l_nm4 * sizeof(Packet);

                        T*      s_wsp = (T*)team_member.team_shmem().get_shmem_aligned(shmem_size, alignof(Packet));
                        Packet* s_db  = reinterpret_cast<Packet*>(s_wsp);
                        T*      s_du  = s_wsp + (l_dbBytes / sizeof(T));

                        const unsigned int threadIdx   = team_member.team_rank();
                        const unsigned int eb          = team_member.league_rank();
                        const std::size_t  batchOffset = static_cast<std::size_t>(eb) * blockSize;

                        const unsigned int remaining   = static_cast<unsigned int>(nelmt - batchOffset);
                        const unsigned int c_nelmt     = (blockSize < remaining) ? blockSize : remaining;
                        const bool         active      = (threadIdx < c_nelmt);

                        // step-1 (stage 1) : Coalesced global -> shared copy d_in -> s_wsp[e][i]
                        for(unsigned int idx = threadIdx; idx < c_nelmt * nm; idx += blockSize) {
                            const unsigned int s_idx = (l_stride == nm)
                                ? idx
                                : (idx / nm) * l_stride + (idx % nm);
                            s_wsp[s_idx] = d_in[batchOffset * nm + idx];
                        }
                        team_member.team_barrier();

                        // step-1 (stage 2) : Shared -> register load of r_in (odd stride => bank-conflict-free)
                        T r_in[l_nmPad];
                        T r_out[l_nmPad];
                        #pragma unroll
                        for(unsigned int i = 0u; i < l_nmPad; ++i) {
                            r_in[i]  = (active && i < nm) ? s_wsp[threadIdx * l_stride + i] : T(0.0);
                            r_out[i] = T(0.0);
                        }
                        team_member.team_barrier();

                        // step-2 + step-3 + step-4 : Forward eval, symmetric metric G multiply, adjoint integration
                        const std::size_t elemOffsetG = (batchOffset + (active ? threadIdx : 0u)) * 6u * nq;
                        auto du = [&](unsigned int qq, unsigned int d) -> T& {
                            return s_du[(qq * 3u + d) * blockSize + threadIdx];
                        };

                        #pragma unroll 1
                        for(unsigned int q = 0u; q < nq; q += l_qBlk) {
                            const unsigned int qLen   = (q + l_qBlk <= nq) ? l_qBlk : (nq - q);
                            const unsigned int dbTile = qLen * 3u * l_nm4;
                            const std::size_t  qOff   = static_cast<std::size_t>(q) * 3u * l_nm4;

                            // Cooperative coalesced team load of derivative basis tile -> shared memory
                            for(unsigned int idx = threadIdx; idx < dbTile; idx += blockSize) {
                                s_db[idx] = d_dbasis_ro(qOff + idx);
                            }
                            team_member.team_barrier();

                            // step-2 : Forward derivative evaluation across qLen contiguous quadrature points
                            #pragma unroll 1
                            for(unsigned int qq = 0u; qq < qLen; ++qq) {
                                const unsigned int bBase = qq * 3u * l_nm4;
                                T d0 = T(0.0), d1 = T(0.0), d2 = T(0.0);
                                #pragma unroll
                                for(unsigned int k = 0u; k < l_nm4; ++k) {
                                    const Packet b0 = s_db[bBase + 0u * l_nm4 + k];
                                    const Packet b1 = s_db[bBase + 1u * l_nm4 + k];
                                    const Packet b2 = s_db[bBase + 2u * l_nm4 + k];
                                    #pragma unroll
                                    for(unsigned int j = 0u; j < 4u; ++j) {
                                        const T u_i = r_in[4u * k + j];
                                        d0 += b0.v[j] * u_i;
                                        d1 += b1.v[j] * u_i;
                                        d2 += b2.v[j] * u_i;
                                    }
                                }
                                du(qq, 0u) = d0;
                                du(qq, 1u) = d1;
                                du(qq, 2u) = d2;
                            }

                            // step-3 : Two-pass L1-sector sweep of symmetric metric G (3 components per pass)
                            auto loadG = [&](unsigned int c, unsigned int qi) -> T {
                                return d_G_ro(elemOffsetG + static_cast<std::size_t>(c) * nq + q + qi);
                            };
                            if(qLen == l_qBlk) {
                                T v0[l_qBlk], v1[l_qBlk], v2[l_qBlk];
                                #pragma unroll 1
                                for(unsigned int pass = 0u; pass < 2u; ++pass) {
                                    if(pass == 0u) {
                                        #pragma unroll
                                        for(unsigned int qq = 0u; qq < l_qBlk; ++qq) {
                                            const T d0 = du(qq, 0u), d1 = du(qq, 1u), d2 = du(qq, 2u);
                                            const T g00 = loadG(0u, qq), g01 = loadG(1u, qq), g02 = loadG(2u, qq);
                                            v0[qq] = g00 * d0 + g01 * d1 + g02 * d2;
                                            v1[qq] = g01 * d0;
                                            v2[qq] = g02 * d0;
                                        }
                                    } else {
                                        #pragma unroll
                                        for(unsigned int qq = 0u; qq < l_qBlk; ++qq) {
                                            const T d1 = du(qq, 1u), d2 = du(qq, 2u);
                                            const T g11 = loadG(3u, qq), g12 = loadG(4u, qq), g22 = loadG(5u, qq);
                                            v1[qq] += g11 * d1;
                                            v1[qq] += g12 * d2;
                                            v2[qq] += g12 * d1;
                                            v2[qq] += g22 * d2;
                                        }
                                    }
                                }
                                #pragma unroll
                                for(unsigned int qq = 0u; qq < l_qBlk; ++qq) {
                                    du(qq, 0u) = v0[qq]; du(qq, 1u) = v1[qq]; du(qq, 2u) = v2[qq];
                                }
                            } else {
                                for(unsigned int qq = 0u; qq < qLen; ++qq) {
                                    const T d0 = du(qq, 0u), d1 = du(qq, 1u), d2 = du(qq, 2u);
                                    const T g00 = loadG(0u, qq), g01 = loadG(1u, qq), g02 = loadG(2u, qq);
                                    const T g11 = loadG(3u, qq), g12 = loadG(4u, qq), g22 = loadG(5u, qq);
                                    du(qq, 0u) = g00 * d0 + g01 * d1 + g02 * d2;
                                    du(qq, 1u) = g01 * d0 + g11 * d1 + g12 * d2;
                                    du(qq, 2u) = g02 * d0 + g12 * d1 + g22 * d2;
                                }
                            }

                            // step-4 : Adjoint integration (separate FMA chains)
                            #pragma unroll 1
                            for(unsigned int qq = 0u; qq < qLen; ++qq) {
                                const unsigned int bBase = qq * 3u * l_nm4;
                                const T s0 = du(qq, 0u), s1 = du(qq, 1u), s2 = du(qq, 2u);
                                #pragma unroll
                                for(unsigned int k = 0u; k < l_nm4; ++k) {
                                    const Packet b0 = s_db[bBase + 0u * l_nm4 + k];
                                    const Packet b1 = s_db[bBase + 1u * l_nm4 + k];
                                    const Packet b2 = s_db[bBase + 2u * l_nm4 + k];
                                    #pragma unroll
                                    for(unsigned int j = 0u; j < 4u; ++j) {
                                        r_out[4u * k + j] += b0.v[j] * s0;
                                        r_out[4u * k + j] += b1.v[j] * s1;
                                        r_out[4u * k + j] += b2.v[j] * s2;
                                    }
                                }
                            }
                            team_member.team_barrier();
                        }

                        // step-5 (stage 1) : Register -> shared write of r_out -> s_wsp[e][i] (bank-conflict-free)
                        if(active) {
                            #pragma unroll
                            for(unsigned int i = 0u; i < nm; ++i) {
                                s_wsp[threadIdx * l_stride + i] = r_out[i];
                            }
                        }
                        team_member.team_barrier();

                        // step-5 (stage 2) : Shared -> coalesced global store s_wsp[e][i] -> d_out
                        for(unsigned int idx = threadIdx; idx < c_nelmt * nm; idx += blockSize) {
                            const unsigned int s_idx = (l_stride == nm)
                                ? idx
                                : (idx / nm) * l_stride + (idx % nm);
                            d_out[batchOffset * nm + idx] = s_wsp[s_idx];
                        }
                });
                Kokkos::fence();
                kokkosTimer.stop();
                const double t_w = kokkosTimer.elapsedSeconds();
                time_kokkos      = std::min(time_kokkos, t_w);
            }

            Kokkos::parallel_reduce(nTotalM,
                KOKKOS_LAMBDA(const std::size_t i, double &val) {
                    const double v = static_cast<double>(d_out(i));
                    val += v * v;
                },
                sum);

            Kokkos::deep_copy(out_view, d_out);

            const double gdofPerSeconds = 1.0e-9 * static_cast<double>(nTotalM) / time_kokkos;
            results[0] = gdofPerSeconds;
            results[1] = sum;
            results[2] = time_kokkos;
        }

        return results;
    }

} //namespace Parallel
} //namespace ScalarLaplace

#endif //KOKKOS_SCALAR_LAPLACE_TETRAHEDRON_HPP
