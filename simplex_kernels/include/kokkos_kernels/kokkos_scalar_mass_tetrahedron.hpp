#ifndef KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP
#define KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP

#include <Kokkos_Core.hpp>
#include <timer.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace ScalarMass{
namespace Parallel{

template <typename T, const unsigned int nm, const unsigned int nq, const unsigned int blockSize = 64u>
std::vector<double> Kokkos_MassOperator(const unsigned int nelmt, const unsigned int threadsPerBlock,
    const T* basis, const T* JxW, const T* in, T* out, const unsigned int ntests)
    {
        static_assert(blockSize >= 64u, "Minimum blockSize is 64.");
        (void)threadsPerBlock;

        double sum = 0.0;
        std::vector<double> results(3);
        {
            // Constant memory: transpose basis to [q][i] so nm values of one quad point are contiguous
            Kokkos::Array<T, nq * nm> c_basis;
            for(unsigned int q = 0u; q < nq; ++q)
                for(unsigned int i = 0u; i < nm; ++i)
                    c_basis[q * nm + i] = basis[i * nq + q];

            const std::size_t nTotalQ = static_cast<std::size_t>(nelmt) * nq;
            const std::size_t nTotalM = static_cast<std::size_t>(nelmt) * nm;

            Kokkos::View<const T*, Kokkos::HostSpace> JxW_view(JxW, nTotalQ);
            Kokkos::View<T*> d_JxW("d_JxW", nTotalQ);
            Kokkos::deep_copy(d_JxW, JxW_view);
            Kokkos::View<const T*, Kokkos::MemoryTraits<Kokkos::RandomAccess>> d_JxW_ro(d_JxW);

            Kokkos::View<const T*, Kokkos::HostSpace> in_view(in, nTotalM);
            Kokkos::View<T*> d_in("d_in", nTotalM);
            Kokkos::deep_copy(d_in, in_view);

            Kokkos::View<T*, Kokkos::HostSpace> out_view(out, nTotalM);
            Kokkos::View<T*> d_out("d_out", nTotalM);

            Timer kokkosTimer;
            double time_kokkos = std::numeric_limits<double>::max();

            // One element per thread, one block per batch; shared buffer reused for in and out
            constexpr unsigned int s_stride = nm | 1u;  // odd stride => gcd(s_stride, 32) == 1 (conflict-free)
            const unsigned int numBlocks    = (nelmt + blockSize - 1u) / blockSize;
            const unsigned int shmem_size   = blockSize * s_stride * sizeof(T);

            using policy_type = std::conditional_t<(sizeof(T) * nm * nq <= 28672u),
                Kokkos::TeamPolicy<Kokkos::LaunchBounds<blockSize, 1u>>,
                Kokkos::TeamPolicy<>>;
            using member_type = typename policy_type::member_type;
            policy_type policy(numBlocks, blockSize);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

            for(unsigned int t = 0u; t < ntests; ++t)
            {
                kokkosTimer.start();
                Kokkos::parallel_for(policy,
                    KOKKOS_LAMBDA (member_type team_member){

                        T* s_wsp = (T*)team_member.team_shmem().get_shmem(shmem_size);

                        const unsigned int threadIdx   = team_member.team_rank();
                        const unsigned int eb          = team_member.league_rank();
                        const std::size_t  batchOffset = static_cast<std::size_t>(eb) * blockSize;

                        const unsigned int remaining   = static_cast<unsigned int>(nelmt - batchOffset);
                        const unsigned int c_nelmt     = (blockSize < remaining) ? blockSize : remaining;

                        // step-1 (stage 1) : Coalesced global -> shared copy d_in -> s_wsp[e][i]
                        constexpr unsigned int l_stride = nm | 1u;
                        for(unsigned int idx = threadIdx; idx < c_nelmt * nm; idx += blockSize) {
                            const unsigned int s_idx = (l_stride == nm)
                                ? idx
                                : (idx / nm) * l_stride + (idx % nm);
                            s_wsp[s_idx] = d_in[batchOffset * nm + idx];
                        }
                        team_member.team_barrier();

                        // step-1 (stage 2) : Shared -> register load of r_in (odd stride => bank-conflict-free)
                        const bool active = (threadIdx < c_nelmt);
                        T r_in[nm];
                        T r_out[nm];
                        #pragma unroll
                        for(unsigned int i = 0u; i < nm; ++i) {
                            r_in[i]  = active ? s_wsp[threadIdx * l_stride + i] : T(0.0);
                            r_out[i] = T(0.0);
                        }

                        // step-2 + step-3 + step-4 : Forward eval, JxW scale, adjoint integration
                        const std::size_t elemOffsetQ = (batchOffset + (active ? threadIdx : 0u)) * nq;
                        constexpr unsigned int qBlk   = 8u;

                        unsigned int q = 0u;
                        #pragma unroll 1
                        for(; q + qBlk <= nq; q += qBlk) {
                            // Preload a 32-byte sector of contiguous JxW values per element
                            T r_jxw[qBlk];
                            #pragma unroll
                            for(unsigned int qq = 0u; qq < qBlk; ++qq) {
                                r_jxw[qq] = d_JxW_ro(elemOffsetQ + q + qq);
                            }

                            // Pair quadrature points for independent FMA accumulation ILP
                            #pragma unroll
                            for(unsigned int qq = 0u; qq < qBlk; qq += 2u) {
                                const unsigned int q0 = q + qq;
                                const unsigned int q1 = q0 + 1u;
                                T tmp0 = T(0.0);
                                T tmp1 = T(0.0);

                                // step-2 : Forward evaluation
                                #pragma unroll
                                for(unsigned int i = 0u; i < nm; ++i) {
                                    const T u_i = r_in[i];
                                    tmp0 += c_basis[q0 * nm + i] * u_i;
                                    tmp1 += c_basis[q1 * nm + i] * u_i;
                                }

                                // step-3 : Multiply with weights and determinant of Jacobi
                                tmp0 *= r_jxw[qq];
                                tmp1 *= r_jxw[qq + 1u];

                                // step-4 : Adjoint integration
                                #pragma unroll
                                for(unsigned int i = 0u; i < nm; ++i) {
                                    r_out[i] += c_basis[q0 * nm + i] * tmp0;
                                    r_out[i] += c_basis[q1 * nm + i] * tmp1;
                                }
                            }
                        }

                        // Remaining quadrature points (nq % qBlk)
                        for(; q < nq; ++q) {
                            T tmp = T(0.0);

                            #pragma unroll
                            for(unsigned int i = 0u; i < nm; ++i) {
                                tmp += c_basis[q * nm + i] * r_in[i];
                            }

                            tmp *= d_JxW_ro(elemOffsetQ + q);

                            #pragma unroll
                            for(unsigned int i = 0u; i < nm; ++i) {
                                r_out[i] += c_basis[q * nm + i] * tmp;
                            }
                        }
                        team_member.team_barrier();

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

} //namespace ScalarMass
} //namespace BK1

#endif //KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP