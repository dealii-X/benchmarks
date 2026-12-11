#ifndef ceed_bp_laplace_operator_h
#define ceed_bp_laplace_operator_h

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/mapping_q.h>

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "bk3_kokkos_kernel.h"
#include "bk4_kokkos_kernel.h"
#include "bk5_kokkos_kernel.h"
#include "bk6_kokkos_kernel.h"
#include "ceed_bp_operator_base.h"

namespace CeedBP
{
  namespace internal
  {
    template <int dim,
              int nq,
              typename Number,
              typename InvJacView,
              typename JxWView,
              typename GView>
    struct FillGTensorTileCoalescedFunctor
    {
      static constexpr unsigned int n_q_points = Utilities::pow(nq, dim);
      static constexpr int          symmetric_tensor_dim = (dim * (dim + 1)) / 2;

      unsigned int cell_offset;
      InvJacView   inv_jacobian_tile;
      JxWView      JxW_tile;
      GView        G;

      KOKKOS_INLINE_FUNCTION void
      operator()(const std::size_t idx) const
      {
        const unsigned int t =
          static_cast<unsigned int>(idx / static_cast<std::size_t>(n_q_points));
        const unsigned int q_point =
          static_cast<unsigned int>(idx % static_cast<std::size_t>(n_q_points));
        const unsigned int cell_id = cell_offset + t;
        const std::size_t  g_cell_base =
          static_cast<std::size_t>(cell_id) * symmetric_tensor_dim * n_q_points;

        const Number jxw_val = JxW_tile(t, q_point);

        // Compute symmetric metric tensor G = JxW * (J^{-1} J^{-T}) in
        // canonical deal.II reference axis order (0, 1, 2):
        //   c=0: G00, c=1: G01, c=2: G02, c=3: G11, c=4: G12, c=5: G22
        int c = 0;
        for (int d1 = 0; d1 < dim; ++d1)
          for (int d2 = d1; d2 < dim; ++d2)
            {
              Number sum = Number(0);
              for (int k = 0; k < dim; ++k)
                sum += inv_jacobian_tile(t, q_point, d1, k) *
                       inv_jacobian_tile(t, q_point, d2, k);
              G[g_cell_base + static_cast<std::size_t>(c) * n_q_points +
                q_point] = jxw_val * sum;
              ++c;
            }
      }
    };
  } // namespace internal

  /**
   * Unified 3D Poisson (Laplace) Operator covering CEED BP3, BP4, BP5, and BP6:
   *   - BP3: nq = fe_degree + 2, n_components = 1 (QGauss,        BK3)
   *   - BP4: nq = fe_degree + 2, n_components = 3 (QGauss,        BK4)
   *   - BP5: nq = fe_degree + 1, n_components = 1 (QGaussLobatto, BK5)
   *   - BP6: nq = fe_degree + 1, n_components = 3 (QGaussLobatto, BK6)
   */
  template <int dim, int fe_degree, int nq, int n_components, typename Number>
  class LaplaceOperator
    : public PortableOperatorBase<dim, fe_degree, nq, n_components, Number>
  {
  public:
    static_assert(
      n_components == 1 || n_components == 3,
      "CeedBP::LaplaceOperator supports n_components == 1 (BP3/BP5) or 3 (BP4/BP6).");
    static_assert(
      nq == fe_degree + 2 || nq == fe_degree + 1,
      "CeedBP::LaplaceOperator requires nq == fe_degree + 2 (BP3/BP4) or "
      "nq == fe_degree + 1 (BP5/BP6).");

    static constexpr bool is_collocated = (nq == fe_degree + 1);

    using Base = PortableOperatorBase<dim, fe_degree, nq, n_components, Number>;
    using typename Base::VectorType;

    static Quadrature<1>
    default_quadrature()
    {
      if constexpr (is_collocated)
        return QGaussLobatto<1>(nq);
      else
        return QGauss<1>(nq);
    }

    LaplaceOperator() = default;

    LaplaceOperator(
      const Mapping<dim>              &mapping,
      const DoFHandler<dim>           &dof_handler,
      const AffineConstraints<Number> &constraints,
      const bool                       overlap_communication_computation = false,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
                        &external_partitioner = nullptr,
      const Quadrature<1> &quadrature_1d      = default_quadrature())
    {
      reinit(mapping,
             dof_handler,
             constraints,
             overlap_communication_computation,
             external_partitioner,
             quadrature_1d);
    }

    LaplaceOperator(
      const DoFHandler<dim>           &dof_handler,
      const AffineConstraints<Number> &constraints,
      const bool                       overlap_communication_computation = false,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
                        &external_partitioner = nullptr,
      const Quadrature<1> &quadrature_1d      = default_quadrature())
    {
      reinit(dof_handler,
             constraints,
             overlap_communication_computation,
             external_partitioner,
             quadrature_1d);
    }

    void
    reinit(
      const Mapping<dim>              &mapping,
      const DoFHandler<dim>           &dof_handler,
      const AffineConstraints<Number> &constraints,
      const bool                       overlap_communication_computation = false,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
                        &external_partitioner = nullptr,
      const Quadrature<1> &quadrature_1d      = default_quadrature())
    {
      this->initialize_base(dof_handler,
                            constraints,
                            quadrature_1d,
                            overlap_communication_computation,
                            /*need_collocation_gradients=*/true,
                            external_partitioner);

      constexpr int symmetric_tensor_dim = (dim * (dim + 1)) / 2;

      const unsigned int nelmt_per_batch = []() {
        if constexpr (!is_collocated && n_components == 1)
          return BK3::default_elements_per_batch<dim,
                                                 fe_degree + 1,
                                                 nq,
                                                 Number>();
        else if constexpr (!is_collocated && n_components == 3)
          return BK4::default_elements_per_batch<dim,
                                                 fe_degree + 1,
                                                 nq,
                                                 Number>();
        else if constexpr (is_collocated && n_components == 1)
          return BK5::default_elements_per_batch<dim, nq, Number>();
        else
          return BK6::default_elements_per_batch<dim, nq, Number>();
      }();

      G_tensors.clear();
      G_tensors.resize(this->n_colors);
      optimal_num_blocks_per_color.assign(this->n_colors, 0u);

      for (unsigned int color = 0; color < this->n_colors; ++color)
        {
          const unsigned int n_cells = this->n_cells_per_color[color];
          optimal_num_blocks_per_color[color] =
            Base::compute_num_blocks(n_cells, nelmt_per_batch);
          if (n_cells == 0u)
            continue;

          G_tensors[color] = Kokkos::View<Number *, DeviceMemSpace>(
            Kokkos::view_alloc("ceed_bp_G_tensor_color_" +
                                 std::to_string(color),
                               Kokkos::WithoutInitializing),
            static_cast<std::size_t>(symmetric_tensor_dim) * n_cells *
              Base::n_q_points);
        }

      this->template setup_geometry_tiles</*need_inv_jacobian=*/true>(
        mapping,
        [&](const ExecutionSpace &exec,
            const unsigned int    color,
            const unsigned int    cell_offset,
            const unsigned int    cur_tile,
            const auto           &inv_jac_dev,
            const auto           &jxw_dev) {
          using InvJacDevType =
            std::remove_cv_t<std::remove_reference_t<decltype(inv_jac_dev)>>;
          using JxWDevType =
            std::remove_cv_t<std::remove_reference_t<decltype(jxw_dev)>>;

          const std::size_t total_q_work =
            static_cast<std::size_t>(cur_tile) * Base::n_q_points;
          Kokkos::parallel_for(
            "CeedBP::FillGTensorTile",
            Kokkos::RangePolicy<ExecutionSpace>(exec,
                                                std::size_t(0),
                                                total_q_work),
            internal::FillGTensorTileCoalescedFunctor<
              dim,
              nq,
              Number,
              InvJacDevType,
              JxWDevType,
              Kokkos::View<Number *, DeviceMemSpace>>{cell_offset,
                                                      inv_jac_dev,
                                                      jxw_dev,
                                                      G_tensors[color]});
        });
    }

    void
    reinit(
      const DoFHandler<dim>           &dof_handler,
      const AffineConstraints<Number> &constraints,
      const bool                       overlap_communication_computation = false,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
                        &external_partitioner = nullptr,
      const Quadrature<1> &quadrature_1d      = default_quadrature())
    {
      const MappingQ<dim> mapping(fe_degree);
      reinit(mapping,
             dof_handler,
             constraints,
             overlap_communication_computation,
             external_partitioner,
             quadrature_1d);
    }

    void
    clear() override
    {
      optimal_num_blocks_per_color.clear();
      G_tensors.clear();
      Base::clear();
    }

    std::size_t
    memory_consumption() const override
    {
      std::size_t bytes = this->base_memory_consumption();
      for (unsigned int color = 0; color < this->n_colors; ++color)
        bytes += G_tensors[color].size() * sizeof(Number);
      return bytes;
    }

  protected:
    void
    launch_color(const ExecutionSpace     &exec,
                 const unsigned int        color,
                 const DeviceView<Number> &src_device,
                 DeviceView<Number>       &dst_device) const override
    {
      if (color >= this->n_colors)
        return;
      const unsigned int n_cells = this->n_cells_per_color[color];
      if (n_cells == 0u)
        return;

      constexpr bool is_serial =
        std::is_same_v<ExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
      const unsigned int threads_per_block =
        is_serial ? 1u : numbers::invalid_unsigned_int;

      if constexpr (!is_collocated && n_components == 1)
        {
          BK3::KokkosKernelAsync<dim, fe_degree + 1, nq, Number>(
            exec,
            this->shape_values_const,
            this->co_shape_gradients,
            G_tensors[color],
            src_device,
            dst_device,
            this->dirichlet_boundary_dofs_masks[color],
            n_cells,
            optimal_num_blocks_per_color[color],
            threads_per_block);
        }
      else if constexpr (!is_collocated && n_components == 3)
        {
          BK4::KokkosKernelAsync<dim, fe_degree + 1, nq, Number>(
            exec,
            this->shape_values_const,
            this->co_shape_gradients,
            G_tensors[color],
            src_device,
            dst_device,
            this->dirichlet_boundary_dofs_masks[color],
            n_cells,
            optimal_num_blocks_per_color[color],
            threads_per_block);
        }
      else if constexpr (is_collocated && n_components == 1)
        {
          BK5::KokkosKernelAsync<dim, nq, Number>(
            exec,
            this->co_shape_gradients,
            G_tensors[color],
            src_device,
            dst_device,
            this->dirichlet_boundary_dofs_masks[color],
            n_cells,
            optimal_num_blocks_per_color[color],
            threads_per_block);
        }
      else
        {
          BK6::KokkosKernelAsync<dim, nq, Number>(
            exec,
            this->co_shape_gradients,
            G_tensors[color],
            src_device,
            dst_device,
            this->dirichlet_boundary_dofs_masks[color],
            n_cells,
            optimal_num_blocks_per_color[color],
            threads_per_block);
        }
    }

  private:
    std::vector<unsigned int>                           optimal_num_blocks_per_color;
    std::vector<Kokkos::View<Number *, DeviceMemSpace>> G_tensors;
  };

} // namespace CeedBP

#endif // ceed_bp_laplace_operator_h
