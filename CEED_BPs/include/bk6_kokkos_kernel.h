#ifndef bk6_kokkos_kernel_h
#define bk6_kokkos_kernel_h

#include <deal.II/base/numbers.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "ceed_bp_kokkos_types.h"

namespace CeedBP
{
  namespace BK6
  {
    /**
     * CEED BK6 — 3D Vector (3-Component) Collocated GLL Poisson (Laplace)
     * Operator Kernel (QGaussLobatto, nq = nm = fe_degree + 1).
     *
     * Faithful port of BK6.hpp with:
     *   - 1D collocation derivative table s_dbasis loaded once into shared memory.
     *   - Component loop (c = 0..2) inside each element batch sharing d_G.
     *   - Step 1: Dirichlet-masked gather from d_in into s_wsp0 via component-major
     *     dof_indices(c * nq^3 + local_idx, cell).
     *   - Step 2: Gradients & canonical metric contraction (axes 0=r, 1=q, 2=p).
     *   - Step 3: Transpose derivative contraction D^T + direct atomic_add scatter.
     *   - 10 KB shared-memory batch budget (4 scratch workspaces per element).
     */
    template <int dim, int nq, typename Number>
    struct KokkosKernelFunctor
    {
      using TeamPolicy = Kokkos::TeamPolicy<ExecutionSpace>;
      using MemberType = typename TeamPolicy::member_type;

      static constexpr unsigned int ncomp    = 3u;
      static constexpr unsigned int nq_total = Utilities::pow(nq, dim);

      ConstDeviceView<Number>        d_dbasis;
      ConstDeviceView<Number>        d_G;
      RandomAccessDeviceView<Number> d_in;
      DeviceView<Number>             d_out;
      ConstDoFIndicesView            dof_indices;
      unsigned int                   n_cells;
      unsigned int                   nelmtPerBatch;
      unsigned int                   total_batches;
      std::size_t                    shmem_size;

      std::size_t
      team_shmem_size(int /*team_size*/) const
      {
        return shmem_size;
      }

      KOKKOS_INLINE_FUNCTION void
      operator()(const MemberType &team_member) const
      {
        Number r_p[nq];
        Number r_q[nq];
        Number r_r[nq];

        SharedView<Number> s_dbasis(team_member.team_shmem(), nq * nq);
        SharedView<Number> s_wsp0(team_member.team_shmem(),
                                  nelmtPerBatch * nq_total);
        SharedView<Number> s_rqr(team_member.team_shmem(),
                                 nelmtPerBatch * nq_total);
        SharedView<Number> s_rqs(team_member.team_shmem(),
                                 nelmtPerBatch * nq_total);
        SharedView<Number> s_rqt(team_member.team_shmem(),
                                 nelmtPerBatch * nq_total);

        const unsigned int threadIdx = team_member.team_rank();
        const unsigned int blockSize = team_member.team_size();

        // Copy 1D collocation derivative table to shared memory
        for (unsigned int tid = threadIdx;
             tid < static_cast<unsigned int>(nq * nq);
             tid += blockSize)
          s_dbasis[tid] = d_dbasis[tid];
        team_member.team_barrier();

        unsigned int eb = team_member.league_rank();
        while (eb < total_batches)
          {
            const unsigned int c_nelmtPerBatch =
              (eb * nelmtPerBatch + nelmtPerBatch > n_cells) ?
                (n_cells - eb * nelmtPerBatch) :
                nelmtPerBatch;

            for (unsigned int c = 0; c < ncomp; ++c)
              {
                const unsigned int comp_dof_offset = c * nq_total;

                // step-1 : Dirichlet-masked gather from d_in into s_wsp0
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * nq_total;
                     tid += blockSize)
                  {
                    const unsigned int e         = tid / nq_total;
                    const unsigned int local_idx = tid % nq_total;
                    const unsigned int cell_id   = eb * nelmtPerBatch + e;
                    const unsigned int dof_index =
                      dof_indices(comp_dof_offset + local_idx, cell_id);

                    s_wsp0[tid] = (dof_index == numbers::invalid_unsigned_int) ?
                                    Number(0) :
                                    d_in[dof_index];
                  }
                team_member.team_barrier();

                // step-2 : Multiply by D and apply metric tensor G
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nq * nq);
                     tid += blockSize)
                  {
                    const int e = tid / (nq * nq);
                    const int q = (tid % (nq * nq)) / nq;
                    const int r = tid % nq;

                    for (int n = 0; n < nq; ++n)
                      {
                        r_p[n] =
                          s_wsp0[e * nq_total + n * nq * nq + q * nq + r];
                        r_q[n] = s_dbasis[n * nq + q];
                        r_r[n] = s_dbasis[n * nq + r];
                      }

                    const unsigned int cell_id = eb * nelmtPerBatch + e;
                    const std::size_t  g_base =
                      static_cast<std::size_t>(cell_id) * 6u * nq_total;

                    for (int p = 0; p < nq; ++p)
                      {
                        Number qr = Number(0);
                        Number qs = Number(0);
                        Number qt = Number(0);

                        const std::size_t q_pt =
                          static_cast<std::size_t>(p * nq * nq + q * nq + r);

                        const Number G00 = d_G[g_base + 0u * nq_total + q_pt];
                        const Number G01 = d_G[g_base + 1u * nq_total + q_pt];
                        const Number G02 = d_G[g_base + 2u * nq_total + q_pt];
                        const Number G11 = d_G[g_base + 3u * nq_total + q_pt];
                        const Number G12 = d_G[g_base + 4u * nq_total + q_pt];
                        const Number G22 = d_G[g_base + 5u * nq_total + q_pt];

                        for (int n = 0; n < nq; ++n)
                          {
                            qr += s_dbasis[n * nq + p] * r_p[n];
                            qs += r_q[n] * s_wsp0[e * nq_total + p * nq * nq +
                                                  n * nq + r];
                            qt += r_r[n] * s_wsp0[e * nq_total + p * nq * nq +
                                                  q * nq + n];
                          }

                        // Canonical deal.II axes: axis 0 = r (qt),
                        // axis 1 = q (qs), axis 2 = p (qr)
                        const unsigned int s_idx =
                          e * nq_total + p * nq * nq + q * nq + r;
                        s_rqt[s_idx] = G00 * qt + G01 * qs + G02 * qr;
                        s_rqs[s_idx] = G01 * qt + G11 * qs + G12 * qr;
                        s_rqr[s_idx] = G02 * qt + G12 * qs + G22 * qr;
                      }
                  }
                team_member.team_barrier();

                // step-3 : Apply D^T and scatter-accumulate directly into d_out
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nq * nq);
                     tid += blockSize)
                  {
                    const int e = tid / (nq * nq);
                    const int q = (tid % (nq * nq)) / nq;
                    const int r = tid % nq;

                    const unsigned int cell_id = eb * nelmtPerBatch + e;

                    for (int n = 0; n < nq; ++n)
                      {
                        r_p[n] = s_rqr[e * nq_total + n * nq * nq + q * nq + r];
                        r_q[n] = s_dbasis[q * nq + n];
                        r_r[n] = s_dbasis[r * nq + n];
                      }

                    for (int p = 0; p < nq; ++p)
                      {
                        const unsigned int local_idx =
                          comp_dof_offset + p * nq * nq + q * nq + r;
                        const unsigned int dof_index =
                          dof_indices(local_idx, cell_id);
                        if (dof_index != numbers::invalid_unsigned_int)
                          {
                            Number tmp0 = Number(0);
                            for (int n = 0; n < nq; ++n)
                              tmp0 += r_p[n] * s_dbasis[p * nq + n];

                            for (int n = 0; n < nq; ++n)
                              tmp0 +=
                                s_rqs[e * nq_total + p * nq * nq + n * nq + r] *
                                r_q[n];

                            for (int n = 0; n < nq; ++n)
                              tmp0 +=
                                s_rqt[e * nq_total + p * nq * nq + q * nq + n] *
                                r_r[n];

                            Kokkos::atomic_add(&d_out[dof_index], tmp0);
                          }
                      }
                  }
                team_member.team_barrier();
              } // component loop

            eb += team_member.league_size();
          }
      }
    };

    template <int dim, int nq, typename Number>
    inline constexpr unsigned int
    default_elements_per_batch()
    {
      constexpr unsigned int nq_total        = Utilities::pow(nq, dim);
      constexpr unsigned int shmem_per_block = 10240u;
      constexpr unsigned int raw =
        shmem_per_block /
        (4u * nq_total * static_cast<unsigned int>(sizeof(Number)));
      return raw == 0u ? 1u : raw;
    }

    template <int dim, int nq, typename Number>
    void
    KokkosKernelAsync(
      const ExecutionSpace                &exec,
      const ConstDeviceView<Number>        d_dbasis,
      const ConstDeviceView<Number>        d_G,
      const RandomAccessDeviceView<Number> d_in,
      DeviceView<Number>                   d_out,
      const ConstDoFIndicesView            dof_indices,
      const unsigned int                   n_cells,
      unsigned int numBlocks       = numbers::invalid_unsigned_int,
      unsigned int threadsPerBlock = numbers::invalid_unsigned_int)
    {
      static_assert(dim == 3, "CeedBP::BK6::KokkosKernelAsync requires dim == 3.");
      if (n_cells == 0u)
        return;

      constexpr unsigned int nq_total = Utilities::pow(nq, dim);
      constexpr bool         is_serial =
        std::is_same_v<ExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

      const unsigned int nelmtPerBatch =
        is_serial ? 1u : default_elements_per_batch<dim, nq, Number>();

      const unsigned int total_batches =
        (n_cells + nelmtPerBatch - 1u) / nelmtPerBatch;

      if (numBlocks == numbers::invalid_unsigned_int)
        numBlocks = is_serial ? 1u : std::max(1u, total_batches / 2u);
      if (numBlocks == 0u)
        numBlocks = 1u;

      if (threadsPerBlock == numbers::invalid_unsigned_int)
        threadsPerBlock =
          is_serial ? 1u : (nq * nq * std::max(1u, nelmtPerBatch));

      const std::size_t shmem_size =
        SharedView<Number>::shmem_size(nq * nq) +
        4u * SharedView<Number>::shmem_size(nelmtPerBatch * nq_total);

      using FunctorType = KokkosKernelFunctor<dim, nq, Number>;
      FunctorType functor{d_dbasis,
                          d_G,
                          d_in,
                          d_out,
                          dof_indices,
                          n_cells,
                          nelmtPerBatch,
                          total_batches,
                          shmem_size};

      using TeamPolicy = Kokkos::TeamPolicy<ExecutionSpace>;
      static const unsigned int cached_max_team = [&]() {
        TeamPolicy probe_policy(exec, 1, Kokkos::AUTO);
        return static_cast<unsigned int>(
          probe_policy.team_size_max(functor, Kokkos::ParallelForTag()));
      }();
      threadsPerBlock = std::max(1u, std::min(threadsPerBlock, cached_max_team));

      TeamPolicy policy(exec, numBlocks, threadsPerBlock);
      Kokkos::parallel_for("CeedBP::BK6::KokkosKernel", policy, functor);
    }

  } // namespace BK6
} // namespace CeedBP

#endif // bk6_kokkos_kernel_h
