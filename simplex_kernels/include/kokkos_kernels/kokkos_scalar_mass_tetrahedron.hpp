#ifndef KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP
#define KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP

#include <Kokkos_Core.hpp>
#include <timer.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace BK1{
namespace Parallel{

template <typename T, const unsigned int nm, const unsigned int nq>
std::vector<double> Kokkos_MassOperator(const unsigned int nelmt, const unsigned int threadsPerBlock,
    const T* basis, const T* JxW, const T* in, T* out, const unsigned int ntests)
    {
        constexpr unsigned int nmax = (nm > nq) ? nm : nq;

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

            Kokkos::View<const T*, Kokkos::HostSpace> in_view(in, nTotalM);
            Kokkos::View<T*> d_in("d_in", nTotalM);
            Kokkos::deep_copy(d_in, in_view);

            Kokkos::View<T*, Kokkos::HostSpace> out_view(out, nTotalM);
            Kokkos::View<T*> d_out("d_out", nTotalM);

            Timer kokkosTimer;
            double time_kokkos = std::numeric_limits<double>::max();

            // One element per thread, one block per batch; single shared buffer reused for in, JxW, out
            const unsigned int numBlocks  = (nelmt + threadsPerBlock - 1u) / threadsPerBlock;
            const unsigned int shmem_size = threadsPerBlock * nmax * sizeof(T);

            typedef Kokkos::TeamPolicy<>::member_type member_type;
            Kokkos::TeamPolicy<> policy(numBlocks, threadsPerBlock);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

            for(unsigned int t = 0u; t < ntests; ++t)
            {
                kokkosTimer.start();
                Kokkos::parallel_for(policy,
                    KOKKOS_LAMBDA (member_type team_member){

                        T* s_wsp = (T*)team_member.team_shmem().get_shmem(shmem_size);

                        const unsigned int threadIdx   = team_member.team_rank();
                        const unsigned int blockSize   = team_member.team_size();
                        const unsigned int eb          = team_member.league_rank();
                        const std::size_t  batchOffset = static_cast<std::size_t>(eb) * blockSize;

                        const unsigned int remaining   = static_cast<unsigned int>(nelmt - batchOffset);
                        const unsigned int c_nelmt     = (blockSize < remaining) ? blockSize : remaining;

                        // step-1 (stage 1) : Coalesced global -> transposed shared copy d_in -> s_wsp[i][e]
                        for(unsigned int idx = threadIdx; idx < c_nelmt * nm; idx += blockSize) {
                            unsigned int e = idx / nm;
                            unsigned int i = idx % nm;

                            s_wsp[i * blockSize + e] = d_in[batchOffset * nm + idx];
                        }
                        team_member.team_barrier();

                        // step-1 (stage 2) : Stride-1 shared -> register load of r_in (threadIdx fastest)
                        T r_in[nm];
                        T r_out[nm];
                        if(threadIdx < c_nelmt) {
                            #pragma unroll
                            for(unsigned int i = 0u; i < nm; ++i) {
                                r_in[i]  = s_wsp[i * blockSize + threadIdx];
                                r_out[i] = T(0.0);
                            }
                        }
                        team_member.team_barrier();

                        // step-2 (stage 1) : Coalesced global -> transposed shared copy d_JxW -> s_wsp[q][e]
                        for(unsigned int idx = threadIdx; idx < c_nelmt * nq; idx += blockSize) {
                            unsigned int q = idx % nq;
                            unsigned int e = idx / nq;

                            s_wsp[q * blockSize + e] = d_JxW[batchOffset * nq + idx];
                        }
                        team_member.team_barrier();

                        // step-2 + step-3 + step-4 : Forward eval, JxW scale, adjoint integration
                        if(threadIdx < c_nelmt) {
                            for(unsigned int q = 0u; q < nq; ++q) {
                                T tmp = T(0.0);

                                // step-2 : Forward evaluation
                                #pragma unroll
                                for(unsigned int i = 0u; i < nm; ++i) {
                                    tmp += c_basis[q * nm + i] * r_in[i];
                                }

                                // step-3 : Multiply with weights and determinant of Jacobi (threadIdx fastest)
                                tmp *= s_wsp[q * blockSize + threadIdx];

                                // step-4 : Adjoint integration
                                #pragma unroll
                                for(unsigned int i = 0u; i < nm; ++i) {
                                    r_out[i] += c_basis[q * nm + i] * tmp;
                                }
                            }
                        }
                        team_member.team_barrier();

                        // step-5 (stage 1) : Stride-1 register -> shared write of r_out -> s_wsp[i][e]
                        if(threadIdx < c_nelmt) {
                            #pragma unroll
                            for(unsigned int i = 0u; i < nm; ++i) {
                                s_wsp[i * blockSize + threadIdx] = r_out[i];
                            }
                        }
                        team_member.team_barrier();

                        // step-5 (stage 2) : Transposed shared -> coalesced global store s_wsp[i][e] -> d_out
                        for(unsigned int idx = threadIdx; idx < c_nelmt * nm; idx += blockSize) {
                            unsigned int e = idx / nm;
                            unsigned int i = idx % nm;

                            d_out[batchOffset * nm + idx] = s_wsp[i * blockSize + e];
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
} //namespace BK1

#endif //KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP