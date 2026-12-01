#ifndef KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP
#define KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP

#include <Kokkos_Core.hpp>
#include <timer.hpp>
#include <vector>

namespace BK1{
namespace Parallel{

template <typename T, const unsigned int nm, const unsigned int nq>
std::vector<double> Kokkos_MassOperator_V7_Generic(const unsigned int nelmt, const unsigned int nelmtPerBatch,
    const unsigned int numBlocks, const unsigned int threadsPerBlock, const T* basis, const T* JxW, const T* in, T* out,
    const unsigned int ntests)
    {
        double sum = 0.0;
        std::vector<double> results(3);
        {
            const size_t totalDofs  = static_cast<size_t>(nelmt) * nm;
            const size_t totalQuads = static_cast<size_t>(nelmt) * nq;

            // Constant memory: capture transposed basis c_basis[p * nm + i] by value in Kokkos::Array
            Kokkos::Array<T, nm * nq> c_basis;
            for (unsigned int i = 0u; i < nm; ++i) {
                for (unsigned int p = 0u; p < nq; ++p) {
                    c_basis[p * nm + i] = basis[i * nq + p];
                }
            }

            Kokkos::View<const T*, Kokkos::HostSpace> JxW_view(JxW, totalQuads);
            Kokkos::View<T*> d_JxW("d_JxW_v7", totalQuads);
            Kokkos::deep_copy(d_JxW, JxW_view);

            Kokkos::View<const T*, Kokkos::HostSpace> in_view(in, totalDofs);
            Kokkos::View<T*> d_in("d_in_v7", totalDofs);
            Kokkos::deep_copy(d_in, in_view);

            Kokkos::View<T*> d_out("d_out_v7", totalDofs);

            Timer kokkosTimer;
            double time_kokkos = std::numeric_limits<double>::max();

            // Generic compile-time layout and tiling parameters (1 thread = 1 element, no block stride)
            constexpr unsigned int nm_pad      = nm | 1u;
            constexpr unsigned int Tq          = (nq < 16u) ? nq : 16u;
            constexpr unsigned int Tq_pad      = Tq | 1u;
            constexpr unsigned int stageCols   = (nm_pad > Tq_pad) ? nm_pad : Tq_pad;
            constexpr unsigned int nq_full     = (nq / Tq) * Tq;
            constexpr unsigned int nq_rem      = nq - nq_full;
            constexpr unsigned int nq_rem_safe = (nq_rem > 0u) ? nq_rem : 1u;
            constexpr unsigned int PIPE        = 8u;

            const unsigned int batchSize  = std::min(nelmtPerBatch, threadsPerBlock);
            const unsigned int ssize      = batchSize * stageCols;
            const unsigned int numBatches = (nelmt + batchSize - 1u) / batchSize;

            using scratch_view = Kokkos::View<T*, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                              Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            const size_t shmem_size = scratch_view::shmem_size(ssize);

            typedef Kokkos::TeamPolicy<>::member_type member_type;
            Kokkos::TeamPolicy<> policy(numBlocks, threadsPerBlock);
            policy.set_scratch_size(0, Kokkos::PerTeam(shmem_size));

            const unsigned int nwarmup = (ntests > 1u) ? 2u : 1u;
            for (unsigned int t = 0u; t < nwarmup + ntests; ++t)
            {
                kokkosTimer.start();
                Kokkos::parallel_for("Mass", policy,
                    KOKKOS_LAMBDA (member_type team_member){

                        // Shared memory staging workspace (reused across d_in, d_JxW tiles, and d_out)
                        scratch_view scratch(team_member.team_scratch(0), ssize);
                        T* s_wsp0 = scratch.data();

                        const unsigned int threadIdx = team_member.team_rank();
                        const unsigned int blockSize = team_member.team_size();

                        // Element batch index (outer grid-stride loop across batches)
                        unsigned int eb = team_member.league_rank();
                        while (eb < numBatches)
                        {
                            // Current batch size (edge case: last batch can have fewer elements)
                            const unsigned int remaining       = nelmt - eb * batchSize;
                            const unsigned int c_nelmtPerBatch = (batchSize < remaining) ? batchSize : remaining;
                            const size_t       batchDofOffset  = static_cast<size_t>(eb) * batchSize * nm;
                            const size_t       batchQuadOffset = static_cast<size_t>(eb) * batchSize * nq;

                            // step-1 : Coalesced pipelined load of d_in -> padded s_wsp0[e][i] -> registers r_u[nm]
                            {
                                const unsigned int total = c_nelmtPerBatch * nm;
                                unsigned int idx = threadIdx;
                                for (; idx + (PIPE - 1u) * blockSize < total; idx += PIPE * blockSize) {
                                    Kokkos::Array<T, PIPE> tmp;
                                    #pragma unroll
                                    for (unsigned int k = 0u; k < PIPE; ++k) {
                                        tmp[k] = d_in(batchDofOffset + idx + k * blockSize);
                                    }
                                    #pragma unroll
                                    for (unsigned int k = 0u; k < PIPE; ++k) {
                                        const unsigned int id = idx + k * blockSize;
                                        if (nm_pad == nm) {
                                            s_wsp0[id] = tmp[k];
                                        } else {
                                            const unsigned int i = id % nm;
                                            const unsigned int e = id / nm;
                                            s_wsp0[e * nm_pad + i] = tmp[k];
                                        }
                                    }
                                }
                                for (; idx < total; idx += blockSize) {
                                    if (nm_pad == nm) {
                                        s_wsp0[idx] = d_in(batchDofOffset + idx);
                                    } else {
                                        const unsigned int i = idx % nm;
                                        const unsigned int e = idx / nm;
                                        s_wsp0[e * nm_pad + i] = d_in(batchDofOffset + idx);
                                    }
                                }
                            }
                            team_member.team_barrier();

                            // No block stride: each thread owns 1 element (clamped for warp-uniform constant loads)
                            const unsigned int e_loc  = (threadIdx < c_nelmtPerBatch) ? threadIdx : 0u;
                            const unsigned int u_base = e_loc * nm_pad;
                            const unsigned int j_base = e_loc * Tq_pad;

                            Kokkos::Array<T, nm> r_u;
                            Kokkos::Array<T, nm> r_y;
                            for (unsigned int i = 0u; i < nm; ++i) {
                                r_u[i] = s_wsp0[u_base + i];
                                r_y[i] = T(0);
                            }
                            team_member.team_barrier();

                            // Fused quadrature pair evaluator (step-2 forward + step-3 JxW + step-4 adjoint)
                            auto eval_quad_pair = [&](const unsigned int p_idx, const T j0, const T j1) {
                                const unsigned int b0 = (p_idx + 0u) * nm;
                                const unsigned int b1 = (p_idx + 1u) * nm;
                                T w0 = T(0);
                                T w1 = T(0);

                                // step-2 : Forward evaluation
                                for (unsigned int i = 0u; i < nm; ++i) {
                                    const T ui = r_u[i];
                                    w0 += c_basis[b0 + i] * ui;
                                    w1 += c_basis[b1 + i] * ui;
                                }

                                // step-3 : Multiply with weights and determinant of Jacobian
                                w0 *= j0;
                                w1 *= j1;

                                // Reverse Operations — step-4 : Adjoint integration
                                for (unsigned int i = 0u; i < nm; ++i) {
                                    r_y[i] += c_basis[b0 + i] * w0;
                                    r_y[i] += c_basis[b1 + i] * w1;
                                }
                            };

                            auto eval_quad_single = [&](const unsigned int p_idx, const T j0) {
                                const unsigned int b0 = p_idx * nm;
                                T w0 = T(0);

                                for (unsigned int i = 0u; i < nm; ++i) {
                                    w0 += c_basis[b0 + i] * r_u[i];
                                }

                                w0 *= j0;

                                for (unsigned int i = 0u; i < nm; ++i) {
                                    r_y[i] += c_basis[b0 + i] * w0;
                                }
                            };

                            // step-2 + step-3 + step-4 : Full quadrature tiles (size Tq)
                            for (unsigned int p0 = 0u; p0 < nq_full; p0 += Tq)
                            {
                                const unsigned int total = c_nelmtPerBatch * Tq;
                                unsigned int idx = threadIdx;
                                for (; idx + (PIPE - 1u) * blockSize < total; idx += PIPE * blockSize) {
                                    Kokkos::Array<T, PIPE> tmp;
                                    #pragma unroll
                                    for (unsigned int k = 0u; k < PIPE; ++k) {
                                        const unsigned int id = idx + k * blockSize;
                                        const unsigned int pl = id % Tq;
                                        const unsigned int e  = id / Tq;
                                        tmp[k] = d_JxW(batchQuadOffset + static_cast<size_t>(e) * nq + (p0 + pl));
                                    }
                                    #pragma unroll
                                    for (unsigned int k = 0u; k < PIPE; ++k) {
                                        const unsigned int id = idx + k * blockSize;
                                        const unsigned int pl = id % Tq;
                                        const unsigned int e  = id / Tq;
                                        s_wsp0[e * Tq_pad + pl] = tmp[k];
                                    }
                                }
                                for (; idx < total; idx += blockSize) {
                                    const unsigned int pl = idx % Tq;
                                    const unsigned int e  = idx / Tq;
                                    s_wsp0[e * Tq_pad + pl] = d_JxW(batchQuadOffset + static_cast<size_t>(e) * nq + (p0 + pl));
                                }
                                team_member.team_barrier();

                                #pragma unroll 1
                                for (unsigned int pl = 0u; pl + 2u <= Tq; pl += 2u) {
                                    eval_quad_pair(p0 + pl, s_wsp0[j_base + pl + 0u], s_wsp0[j_base + pl + 1u]);
                                }
                                if ((Tq & 1u) != 0u) {
                                    eval_quad_single(p0 + Tq - 1u, s_wsp0[j_base + Tq - 1u]);
                                }
                                team_member.team_barrier();
                            }

                            // Remainder quadrature tile (nq_rem = nq % Tq, compile-time known)
                            if (nq_rem > 0u)
                            {
                                const unsigned int total = c_nelmtPerBatch * nq_rem;
                                unsigned int idx = threadIdx;
                                for (; idx + (PIPE - 1u) * blockSize < total; idx += PIPE * blockSize) {
                                    Kokkos::Array<T, PIPE> tmp;
                                    #pragma unroll
                                    for (unsigned int k = 0u; k < PIPE; ++k) {
                                        const unsigned int id = idx + k * blockSize;
                                        const unsigned int pl = id % nq_rem_safe;
                                        const unsigned int e  = id / nq_rem_safe;
                                        tmp[k] = d_JxW(batchQuadOffset + static_cast<size_t>(e) * nq + (nq_full + pl));
                                    }
                                    #pragma unroll
                                    for (unsigned int k = 0u; k < PIPE; ++k) {
                                        const unsigned int id = idx + k * blockSize;
                                        const unsigned int pl = id % nq_rem_safe;
                                        const unsigned int e  = id / nq_rem_safe;
                                        s_wsp0[e * Tq_pad + pl] = tmp[k];
                                    }
                                }
                                for (; idx < total; idx += blockSize) {
                                    const unsigned int pl = idx % nq_rem_safe;
                                    const unsigned int e  = idx / nq_rem_safe;
                                    s_wsp0[e * Tq_pad + pl] = d_JxW(batchQuadOffset + static_cast<size_t>(e) * nq + (nq_full + pl));
                                }
                                team_member.team_barrier();

                                #pragma unroll 1
                                for (unsigned int pl = 0u; pl + 2u <= nq_rem; pl += 2u) {
                                    eval_quad_pair(nq_full + pl, s_wsp0[j_base + pl + 0u], s_wsp0[j_base + pl + 1u]);
                                }
                                if ((nq_rem & 1u) != 0u) {
                                    eval_quad_single(nq - 1u, s_wsp0[j_base + nq_rem - 1u]);
                                }
                                team_member.team_barrier();
                            }

                            // step-5 : Write registers r_y -> s_wsp0 -> coalesced store to d_out
                            if (threadIdx < c_nelmtPerBatch) {
                                for (unsigned int i = 0u; i < nm; ++i) {
                                    s_wsp0[u_base + i] = r_y[i];
                                }
                            }
                            team_member.team_barrier();

                            if (nm_pad == nm) {
                                for (unsigned int idx = threadIdx; idx < c_nelmtPerBatch * nm; idx += blockSize) {
                                    d_out(batchDofOffset + idx) = s_wsp0[idx];
                                }
                            } else {
                                for (unsigned int idx = threadIdx; idx < c_nelmtPerBatch * nm; idx += blockSize) {
                                    const unsigned int i = idx % nm;
                                    const unsigned int e = idx / nm;
                                    d_out(batchDofOffset + idx) = s_wsp0[e * nm_pad + i];
                                }
                            }
                            team_member.team_barrier();

                            eb += team_member.league_size();
                        }
                    });
                Kokkos::fence();
                kokkosTimer.stop();
                if (t >= nwarmup) {
                    const double t_w = kokkosTimer.elapsedSeconds();
                    time_kokkos      = std::min(time_kokkos, t_w);
                }
            }

            Kokkos::View<T*, Kokkos::HostSpace> out_view(out, totalDofs);
            Kokkos::deep_copy(out_view, d_out);

            Kokkos::parallel_reduce("BK1_V7_Norm", totalDofs,
                KOKKOS_LAMBDA(const size_t i, double &val) {
                    const double v = static_cast<double>(d_out(i));
                    val += v * v;
                },
                sum);

            const double gdofPerSeconds = 1.0e-9 * static_cast<double>(totalDofs) / time_kokkos;
            results[0] = gdofPerSeconds;
            results[1] = sum;
            results[2] = time_kokkos;
        }

        return results;
    }


} //namespace Parallel
} //namespace BK1

#endif //KOKKOS_SCALAR_MASS_TETRAHEDRON_HPP