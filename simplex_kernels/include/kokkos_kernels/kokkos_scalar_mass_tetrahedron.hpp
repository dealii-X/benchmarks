#ifndef KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP
#define KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP

#include <Kokkos_Core.hpp>
#include <timer.hpp>
#include <vector>

namespace BK1{
namespace Parallel{

template <typename T, const unsigned int nm, const unsigned int nq>
std::vector<double> Kokkos_MassOperator(const unsigned int nelmt, const unsigned int nelmtPerBatch, 
    const unsigned int numBlocks, const unsigned int threadsPerBlock, const T* basis, const T* JxW, const T* in, T* out,
    const unsigned int ntests)
    {   
        T sum = 0.0;
        std::vector<double> results(3);
        {   
            // 1. Constant memory: capture basis by value in Kokkos::Array (CUDA cmem[0])
            Kokkos::Array<T, nm * nq> c_basis;
            for (unsigned int i = 0u; i < nm * nq; ++i) c_basis[i] = basis[i];

            Kokkos::View<const T*, Kokkos::HostSpace> JxW_view(JxW, nelmt * nq);
            Kokkos::View<T*> d_JxW("d_JxW", nelmt * nq);
            Kokkos::deep_copy(d_JxW, JxW_view);

            Kokkos::View<const T*, Kokkos::HostSpace> in_view(in, nelmt * nm);
            Kokkos::View<T*> d_in("d_in", nelmt * nm);
            Kokkos::deep_copy(d_in, in_view);

            Kokkos::View<const T*, Kokkos::HostSpace> out_view(out, nelmt * nm);
            Kokkos::View<T*> d_out("d_out", nelmt * nm);


            Timer kokkosTimer;
            double time_kokkos = std::numeric_limits<double>::max();

            //Kokkos with shared memory
            const unsigned int ssize = nelmtPerBatch * (nm + nq);         
            
            const unsigned int shmem_size = ssize * sizeof(T);
            
            typedef Kokkos::TeamPolicy<>::member_type member_type;
            Kokkos::TeamPolicy<> policy(numBlocks, threadsPerBlock);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));
            
            for (unsigned int t = 0u; t < ntests; ++t)
            {
                kokkosTimer.start();
                Kokkos::parallel_for(policy,
                    KOKKOS_LAMBDA (member_type team_member){
                        
                        //shared memory access
                        T* scratch = (T*)team_member.team_shmem().get_shmem(shmem_size);
                        T* s_wsp0 = scratch;
                        T *s_wsp1 = s_wsp0 + nelmtPerBatch * nm;

                        unsigned int threadIdx = team_member.team_rank();
                        unsigned int blockSize = team_member.team_size();

                        
                        //element index
                        unsigned int eb = team_member.league_rank();
                        
                        while(eb < (nelmt + nelmtPerBatch - 1) / nelmtPerBatch)
                        {   
                            //current nelmtPerBatch (edge case, last batch size can be less)
                            int remaining = nelmt - eb * nelmtPerBatch;
                            int c_nelmtPerBatch = (nelmtPerBatch < remaining) ? nelmtPerBatch : remaining;
                                       

                            for(int e = threadIdx; e < c_nelmtPerBatch; e += blockSize)
                            {

                            // step-1 : Coalesced load of d_in -> transposed s_wsp0[i][e] (e fastest)
            
                            for(unsigned int idx = threadIdx; idx < c_nelmtPerBatch * nm; idx += blockSize) {
                                unsigned int i = idx % nm;
                                unsigned int e = idx / nm;
                                
                                s_wsp0[i * nelmtPerBatch + e] = d_in[eb * nelmtPerBatch * nm + idx];
                            }

                                //step-2 : Forward evaluation + step-3 : Multiply with weights and determinant of Jacobi
                                for(int p = 0; p < nq; ++p) {
                                    T tmp = 0.0;

                                    for(int i = 0; i < nm; ++i) {
                                        tmp += c_basis[i * nq + p] * s_wsp0[i * nelmtPerBatch + e];
                                    }

                                    s_wsp1[p * nelmtPerBatch + e] = tmp * d_JxW[eb * nelmtPerBatch * nq + e * nq + p];
                                }

                                //Reverse Operations

                                //step-4 : Adjoint integration + step-5 : Copy wsp0 to out
                                for(int i = 0; i < nm; ++i) {
                                    T tmp = 0.0;

                                    for(int p = 0; p < nq; ++p) {
                                        tmp += c_basis[i * nq + p] * s_wsp1[p * nelmtPerBatch + e];
                                    }

                                    d_out[eb * nelmtPerBatch * nm + e * nm + i] = tmp;
                                }
                            }
                       
                            eb += team_member.league_size();
                        }
                });
                Kokkos::fence();
                kokkosTimer.stop();
                const double t_w = kokkosTimer.elapsedSeconds();
                time_kokkos     = std::min(time_kokkos, t_w);
            }

            Kokkos::parallel_reduce(nelmt * nm,
                KOKKOS_LAMBDA(unsigned int i, T &val) {
                    val += d_out(i) * d_out(i);
                },
                sum);               

            T gdofPerSeconds = 1.0e-9 * nelmt * nm / time_kokkos;
            results[0] = gdofPerSeconds;
            results[1] = sum;
            results[2] = time_kokkos;
        }

        return results;
    }


} //namespace Parallel
} //namespace BK1

#endif //KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP