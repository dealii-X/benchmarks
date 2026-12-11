#ifndef bk4_kokkos_kernel_h
#define bk4_kokkos_kernel_h

#include <deal.II/base/numbers.h>
#include <deal.II/base/utilities.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "ceed_bp_kokkos_types.h"

namespace CeedBP
{
  namespace BK4
  {
    /**
     * CEED BK4 — 3D Vector (3-Component) Poisson (Laplace) Operator Kernel
     * (QGauss, nq = nm + 1).
     *
     * Faithful port of BK4.hpp with:
     *   - 1D basis table captured by value in Kokkos::Array (CUDA constant memory).
     *   - 1D collocation derivative table s_dbasis loaded once into shared memory.
     *   - Component loop (c = 0..2) inside each element batch sharing d_G.
     *   - Fused Dirichlet-masked gather in step 1+2 and fused atomic_add scatter
     *     in step 11+12 using component-major dof_indices(c * nm^3 + local_idx, cell).
     *   - Canonical deal.II axis mapping (0=r, 1=q, 2=p) for exact curved meshes.
     *   - 10 KB shared-memory batch budget (4 scratch workspaces, s_rqt = s_wsp0).
     */
    template <int dim, int nm, int nq, typename Number>
    struct KokkosKernelFunctor
    {
      using TeamPolicy = Kokkos::TeamPolicy<ExecutionSpace>;
      using MemberType = typename TeamPolicy::member_type;

      static constexpr unsigned int ncomp    = 3u;
      static constexpr unsigned int nq_total = Utilities::pow(nq, dim);
      static constexpr unsigned int nm_total = Utilities::pow(nm, dim);

      Kokkos::Array<Number, nm * nq> c_basis;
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
        SharedView<Number> s_wsp1(team_member.team_shmem(),
                                  nelmtPerBatch * nq_total);
        SharedView<Number> s_rqr(team_member.team_shmem(),
                                 nelmtPerBatch * nq_total);
        SharedView<Number> s_rqs(team_member.team_shmem(),
                                 nelmtPerBatch * nq_total);
        SharedView<Number> s_rqt = s_wsp0;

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
                const unsigned int comp_dof_offset = c * nm_total;

                // step-1 + step-2 : Fused gather + direction 0 (i -> p)
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nm * nm);
                     tid += blockSize)
                  {
                    const int e = tid / (nm * nm);
                    const int j = (tid % (nm * nm)) / nm;
                    const int k = tid % nm;

                    const unsigned int cell_id = eb * nelmtPerBatch + e;

                    for (int i = 0; i < nm; ++i)
                      {
                        const unsigned int local_idx =
                          comp_dof_offset + i * nm * nm + j * nm + k;
                        const unsigned int dof_index =
                          dof_indices(local_idx, cell_id);
                        r_p[i] = (dof_index == numbers::invalid_unsigned_int) ?
                                   Number(0) :
                                   d_in[dof_index];
                      }

                    for (int p = 0; p < nq; ++p)
                      {
                        Number tmp = Number(0);
                        for (int i = 0; i < nm; ++i)
                          tmp += c_basis[i * nq + p] * r_p[i];
                        s_wsp1[e * nq * nm * nm + p * nm * nm + j * nm + k] =
                          tmp;
                      }
                  }
                team_member.team_barrier();

                // step-3 : direction 1 (j -> q)
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nm * nq);
                     tid += blockSize)
                  {
                    const int e = tid / (nq * nm);
                    const int p = (tid % (nq * nm)) / nm;
                    const int k = tid % nm;

                    for (int j = 0; j < nm; ++j)
                      r_q[j] =
                        s_wsp1[e * nq * nm * nm + p * nm * nm + j * nm + k];

                    for (int q = 0; q < nq; ++q)
                      {
                        Number tmp = Number(0);
                        for (int j = 0; j < nm; ++j)
                          tmp += c_basis[j * nq + q] * r_q[j];
                        s_wsp0[e * nq * nq * nm + q * nq * nm + p * nm + k] =
                          tmp;
                      }
                  }
                team_member.team_barrier();

                // step-4 : direction 2 (k -> r)
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nq * nq);
                     tid += blockSize)
                  {
                    const int e = tid / (nq * nq);
                    const int q = (tid % (nq * nq)) / nq;
                    const int p = tid % nq;

                    for (int k = 0; k < nm; ++k)
                      r_r[k] =
                        s_wsp0[e * nq * nq * nm + q * nq * nm + p * nm + k];

                    for (int r = 0; r < nq; ++r)
                      {
                        Number tmp = Number(0);
                        for (int k = 0; k < nm; ++k)
                          tmp += c_basis[k * nq + r] * r_r[k];
                        s_wsp1[e * nq_total + r * nq * nq + q * nq + p] = tmp;
                      }
                  }
                team_member.team_barrier();

                // step-5 : gradients & metric contraction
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
                          s_wsp1[e * nq_total + r * nq * nq + q * nq + n];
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
                            qs += r_q[n] * s_wsp1[e * nq_total + r * nq * nq +
                                                  n * nq + p];
                            qt += r_r[n] * s_wsp1[e * nq_total + n * nq * nq +
                                                  q * nq + p];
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

                // step-6 : apply transpose collocation derivatives D^T
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nq * nq);
                     tid += blockSize)
                  {
                    const int e = tid / (nq * nq);
                    const int q = (tid % (nq * nq)) / nq;
                    const int r = tid % nq;

                    for (int n = 0; n < nq; ++n)
                      {
                        r_p[n] = s_rqr[e * nq_total + n * nq * nq + q * nq + r];
                        r_q[n] = s_dbasis[q * nq + n];
                        r_r[n] = s_dbasis[r * nq + n];
                      }

                    for (int p = 0; p < nq; ++p)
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

                        s_wsp1[e * nq_total + r * nq * nq + q * nq + p] = tmp0;
                      }
                  }
                team_member.team_barrier();

                // step-9 : direction 2 (r -> k)
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nq * nq);
                     tid += blockSize)
                  {
                    const int e = tid / (nq * nq);
                    const int q = (tid % (nq * nq)) / nq;
                    const int p = tid % nq;

                    for (int r = 0; r < nq; ++r)
                      r_r[r] = s_wsp1[e * nq_total + r * nq * nq + q * nq + p];

                    for (int k = 0; k < nm; ++k)
                      {
                        Number tmp = Number(0);
                        for (int r = 0; r < nq; ++r)
                          tmp += c_basis[k * nq + r] * r_r[r];
                        s_wsp0[e * nm * nq * nq + k * nq * nq + q * nq + p] =
                          tmp;
                      }
                  }
                team_member.team_barrier();

                // step-10 : direction 1 (q -> j)
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nm * nq);
                     tid += blockSize)
                  {
                    const int e = tid / (nm * nq);
                    const int k = (tid % (nm * nq)) / nq;
                    const int p = tid % nq;

                    for (int q = 0; q < nq; ++q)
                      r_q[q] =
                        s_wsp0[e * nm * nq * nq + k * nq * nq + q * nq + p];

                    for (int j = 0; j < nm; ++j)
                      {
                        Number tmp = Number(0);
                        for (int q = 0; q < nq; ++q)
                          tmp += c_basis[j * nq + q] * r_q[q];
                        s_wsp1[e * nm * nm * nq + k * nm * nq + j * nq + p] =
                          tmp;
                      }
                  }
                team_member.team_barrier();

                // step-11 + step-12 : direction 0 (p -> i) + fused atomic scatter
                for (unsigned int tid = threadIdx;
                     tid < c_nelmtPerBatch * static_cast<unsigned int>(nm * nm);
                     tid += blockSize)
                  {
                    const int e = tid / (nm * nm);
                    const int j = (tid % (nm * nm)) / nm;
                    const int k = tid % nm;

                    const unsigned int cell_id = eb * nelmtPerBatch + e;

                    for (int p = 0; p < nq; ++p)
                      r_p[p] =
                        s_wsp1[e * nm * nm * nq + k * nm * nq + j * nq + p];

                    for (int i = 0; i < nm; ++i)
                      {
                        const unsigned int local_idx =
                          comp_dof_offset + i * nm * nm + j * nm + k;
                        const unsigned int dof_index =
                          dof_indices(local_idx, cell_id);
                        if (dof_index != numbers::invalid_unsigned_int)
                          {
                            Number tmp = Number(0);
                            for (int p = 0; p < nq; ++p)
                              tmp += c_basis[i * nq + p] * r_p[p];
                            Kokkos::atomic_add(&d_out[dof_index], tmp);
                          }
                      }
                  }
                team_member.team_barrier();
              } // component loop

            eb += team_member.league_size();
          }
      }
    };

    template <int dim, int nm, int nq, typename Number>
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

    template <int dim, int nm, int nq, typename Number>
    void
    KokkosKernelAsync(
      const ExecutionSpace                 &exec,
      const Kokkos::Array<Number, nm * nq> &c_basis,
      const ConstDeviceView<Number>         d_dbasis,
      const ConstDeviceView<Number>         d_G,
      const RandomAccessDeviceView<Number>  d_in,
      DeviceView<Number>                    d_out,
      const ConstDoFIndicesView             dof_indices,
      const unsigned int                    n_cells,
      unsigned int numBlocks       = numbers::invalid_unsigned_int,
      unsigned int threadsPerBlock = numbers::invalid_unsigned_int)
    {
      static_assert(dim == 3, "CeedBP::BK4::KokkosKernelAsync requires dim == 3.");
      if (n_cells == 0u)
        return;

      constexpr unsigned int nq_total = Utilities::pow(nq, dim);
      constexpr bool         is_serial =
        std::is_same_v<ExecutionSpace, Kokkos::DefaultHostExecutionSpace>;

      const unsigned int nelmtPerBatch =
        is_serial ? 1u : default_elements_per_batch<dim, nm, nq, Number>();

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

      using FunctorType = KokkosKernelFunctor<dim, nm, nq, Number>;
      FunctorType functor{c_basis,
                          d_dbasis,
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
      Kokkos::parallel_for("CeedBP::BK4::KokkosKernel", policy, functor);
    }

  } // namespace BK4
} // namespace CeedBP

#endif // bk4_kokkos_kernel_h
