#ifndef ceed_bp_mass_operator_h
#define ceed_bp_mass_operator_h

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/mapping_q.h>

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "bk1_kokkos_kernel.h"
#include "bk2_kokkos_kernel.h"
#include "ceed_bp_operator_base.h"

namespace CeedBP
{
  namespace internal
  {
    /**
     * Copies FEValues JxW tiles (canonical deal.II order p*nq^2 + q*nq + r)
     * into BK1/BK2's coalesced (r*nq^2 + q*nq + p) storage order so global
     * JxW loads are stride-1 coalesced across threads (p = tid % nq) while
     * remaining exact on arbitrary curved 3D meshes.
     */
    template <int dim,
              int nq,
              typename Number,
              typename JxWTileView,
              typename JxWView>
    struct FillJxWTileTransposedFunctor
    {
      static constexpr unsigned int n_q_points = Utilities::pow(nq, dim);

      unsigned int cell_offset;
      JxWTileView  JxW_tile;
      JxWView      JxW;

      KOKKOS_INLINE_FUNCTION void
      operator()(const std::size_t idx) const
      {
        const unsigned int t =
          static_cast<unsigned int>(idx / static_cast<std::size_t>(n_q_points));
        const unsigned int q_pt =
          static_cast<unsigned int>(idx % static_cast<std::size_t>(n_q_points));
        const unsigned int p = q_pt / (nq * nq);
        const unsigned int q = (q_pt % (nq * nq)) / nq;
        const unsigned int r = q_pt % nq;

        const unsigned int cell_id = cell_offset + t;
        const std::size_t  dst_idx =
          static_cast<std::size_t>(cell_id) * n_q_points +
          static_cast<std::size_t>(r * nq * nq + q * nq + p);

        JxW[dst_idx] = JxW_tile(t, q_pt);
      }
    };
  } // namespace internal

  /**
   * CEED BP1 (n_components = 1, BK1) and BP2 (n_components = 3, BK2) 3D Mass
   * Operator built on CeedBP::PortableOperatorBase.
   */
  template <int dim, int fe_degree, int nq, int n_components, typename Number>
  class MassOperator
    : public PortableOperatorBase<dim, fe_degree, nq, n_components, Number>
  {
  public:
    static_assert(
      n_components == 1 || n_components == 3,
      "CeedBP::MassOperator supports n_components == 1 (BP1) or 3 (BP2).");
    static_assert(
      nq == fe_degree + 2,
      "CeedBP::MassOperator requires nq == fe_degree + 2 (QGauss).");

    using Base = PortableOperatorBase<dim, fe_degree, nq, n_components, Number>;
    using typename Base::VectorType;

    MassOperator() = default;

    MassOperator(
      const Mapping<dim>              &mapping,
      const DoFHandler<dim>           &dof_handler,
      const AffineConstraints<Number> &constraints,
      const bool                       overlap_communication_computation = false,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
                        &external_partitioner = nullptr,
      const Quadrature<1> &quadrature_1d      = QGauss<1>(nq))
    {
      reinit(mapping,
             dof_handler,
             constraints,
             overlap_communication_computation,
             external_partitioner,
             quadrature_1d);
    }

    MassOperator(
      const DoFHandler<dim>           &dof_handler,
      const AffineConstraints<Number> &constraints,
      const bool                       overlap_communication_computation = false,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
                        &external_partitioner = nullptr,
      const Quadrature<1> &quadrature_1d      = QGauss<1>(nq))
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
      const Quadrature<1> &quadrature_1d      = QGauss<1>(nq))
    {
      this->initialize_base(dof_handler,
                            constraints,
                            quadrature_1d,
                            overlap_communication_computation,
                            /*need_collocation_gradients=*/false,
                            external_partitioner);

      const unsigned int nelmt_per_batch = []() {
        if constexpr (n_components == 1)
          return BK1::default_elements_per_batch<dim,
                                                 fe_degree + 1,
                                                 nq,
                                                 Number>();
        else
          return BK2::default_elements_per_batch<dim,
                                                 fe_degree + 1,
                                                 nq,
                                                 Number>();
      }();

      JxW_tensors.clear();
      JxW_tensors.resize(this->n_colors);
      optimal_num_blocks_per_color.assign(this->n_colors, 0u);

      for (unsigned int color = 0; color < this->n_colors; ++color)
        {
          const unsigned int n_cells = this->n_cells_per_color[color];
          optimal_num_blocks_per_color[color] =
            Base::compute_num_blocks(n_cells, nelmt_per_batch);
          if (n_cells == 0u)
            continue;

          JxW_tensors[color] = Kokkos::View<Number *, DeviceMemSpace>(
            Kokkos::view_alloc("ceed_bp_JxW_color_" + std::to_string(color),
                               Kokkos::WithoutInitializing),
            static_cast<std::size_t>(n_cells) * Base::n_q_points);
        }

      this->template setup_geometry_tiles</*need_inv_jacobian=*/false>(
        mapping,
        [&](const ExecutionSpace &exec,
            const unsigned int    color,
            const unsigned int    cell_offset,
            const unsigned int    cur_tile,
            const auto & /*inv_jac_dev*/,
            const auto &jxw_dev) {
          using JxWDevType =
            std::remove_cv_t<std::remove_reference_t<decltype(jxw_dev)>>;

          const std::size_t total_q_work =
            static_cast<std::size_t>(cur_tile) * Base::n_q_points;
          Kokkos::parallel_for(
            "CeedBP::FillJxWTileTransposed",
            Kokkos::RangePolicy<ExecutionSpace>(exec,
                                                std::size_t(0),
                                                total_q_work),
            internal::FillJxWTileTransposedFunctor<
              dim,
              nq,
              Number,
              JxWDevType,
              Kokkos::View<Number *, DeviceMemSpace>>{cell_offset,
                                                      jxw_dev,
                                                      JxW_tensors[color]});
        });
    }

    void
    reinit(
      const DoFHandler<dim>           &dof_handler,
      const AffineConstraints<Number> &constraints,
      const bool                       overlap_communication_computation = false,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
                        &external_partitioner = nullptr,
      const Quadrature<1> &quadrature_1d      = QGauss<1>(nq))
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
      JxW_tensors.clear();
      Base::clear();
    }

    std::size_t
    memory_consumption() const override
    {
      std::size_t bytes = this->base_memory_consumption();
      for (unsigned int color = 0; color < this->n_colors; ++color)
        bytes += JxW_tensors[color].size() * sizeof(Number);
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

      if constexpr (n_components == 1)
        {
          BK1::KokkosKernelAsync<dim, fe_degree + 1, nq, Number>(
            exec,
            this->shape_values_const,
            JxW_tensors[color],
            src_device,
            dst_device,
            this->dirichlet_boundary_dofs_masks[color],
            n_cells,
            optimal_num_blocks_per_color[color],
            threads_per_block);
        }
      else
        {
          BK2::KokkosKernelAsync<dim, fe_degree + 1, nq, Number>(
            exec,
            this->shape_values_const,
            JxW_tensors[color],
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
    std::vector<Kokkos::View<Number *, DeviceMemSpace>> JxW_tensors;
  };

} // namespace CeedBP

#endif // ceed_bp_mass_operator_h
