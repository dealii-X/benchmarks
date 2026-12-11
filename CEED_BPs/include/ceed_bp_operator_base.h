#ifndef ceed_bp_operator_base_h
#define ceed_bp_operator_base_h

#include <deal.II/base/enable_observer_pointer.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/utilities.h>
#include <deal.II/base/work_stream.h>

#include <deal.II/distributed/tria_base.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/matrix_free/shape_info.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ceed_bp_kokkos_types.h"

namespace CeedBP
{
  namespace internal
  {
    template <typename Number, bool add_mode>
    struct ApplyConstrainedValuesFunctor
    {
      Kokkos::View<const unsigned int *, DeviceMemSpace> constr_dofs;
      const Number                                      *src_ptr;
      Number                                            *dst_ptr;

      KOKKOS_INLINE_FUNCTION void
      operator()(const unsigned int i) const
      {
        const unsigned int dof = constr_dofs(i);
        if constexpr (add_mode)
          dst_ptr[dof] += src_ptr[dof];
        else
          dst_ptr[dof] = src_ptr[dof];
      }
    };
  } // namespace internal

  /**
   * Shared BP1-BP6 portable operator base built directly on stock deal.II
   * core classes (EnableObserverPointer, DoFHandler, AffineConstraints,
   * Utilities::MPI::Partitioner, FEValues, WorkStream, and
   * LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>).
   *
   * Derived operators (MassOperator for BP1/BP2, LaplaceOperator for BP3-BP6)
   * inherit this base and supply:
   *   - Benchmark-specific geometry setup via setup_geometry_tiles(...)
   *   - launch_color(...) dispatching the BK1..BK6 Kokkos kernels
   *   - clear() and memory_consumption()
   */
  template <int dim, int fe_degree, int nq, int n_components, typename Number>
  class PortableOperatorBase : public EnableObserverPointer
  {
  public:
    using value_type = Number;
    using size_type  = types::global_dof_index;
    using VectorType =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
    using CellIterator = typename DoFHandler<dim>::active_cell_iterator;

    static constexpr unsigned int n_dofs_1d = fe_degree + 1;
    static constexpr unsigned int n_scalar_dofs_per_cell =
      Utilities::pow(fe_degree + 1, dim);
    static constexpr unsigned int n_local_dofs =
      n_components * n_scalar_dofs_per_cell;
    static constexpr unsigned int n_q_points = Utilities::pow(nq, dim);

    virtual ~PortableOperatorBase() override = default;

    virtual void
    clear()
    {
      dof_handler_ptr                   = nullptr;
      quadrature_1d_stored              = Quadrature<1>();
      partitioner.reset();
      total_dofs                        = 0;
      locally_owned_size                = 0;
      ghost_size                        = 0;
      has_ghost_exchange                = false;
      overlap_communication_computation = false;
      n_colors                          = 0;
      n_cells_per_color.clear();
      colored_cells.clear();
      shape_values_const                = {};
      co_shape_gradients                = {};
      owned_constrained_dofs            = {};
      dirichlet_boundary_dofs_masks.clear();
    }

    /**
     * Applies dst = A * src on Kokkos's default ExecutionSpace{} (unfenced on
     * single-GPU exit so deal.II 9.9.0-pre's pipelined SolverCG runs with 1
     * host-device synchronization per iteration).
     */
    void
    vmult(VectorType &dst, const VectorType &src) const
    {
      vmult_impl(dst, src, /*add_mode=*/false);
    }

    void
    vmult_add(VectorType &dst, const VectorType &src) const
    {
      vmult_impl(dst, src, /*add_mode=*/true);
    }

    void
    Tvmult(VectorType &dst, const VectorType &src) const
    {
      vmult_impl(dst, src, /*add_mode=*/false);
    }

    void
    Tvmult_add(VectorType &dst, const VectorType &src) const
    {
      vmult_impl(dst, src, /*add_mode=*/true);
    }

    template <typename MemorySpaceType>
    void
    initialize_dof_vector(
      LinearAlgebra::distributed::Vector<Number, MemorySpaceType> &vec) const
    {
      Assert(partitioner != nullptr, ExcNotInitialized());
      vec.reinit(partitioner);
    }

    size_type
    m() const
    {
      return partitioner ? partitioner->size() : 0;
    }

    size_type
    n() const
    {
      return partitioner ? partitioner->size() : 0;
    }

    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const
    {
      return partitioner;
    }

    const DoFHandler<dim> &
    get_dof_handler() const
    {
      Assert(dof_handler_ptr != nullptr, ExcNotInitialized());
      return *dof_handler_ptr;
    }

    std::size_t
    base_memory_consumption() const
    {
      std::size_t bytes =
        co_shape_gradients.size() * sizeof(Number) +
        owned_constrained_dofs.size() * sizeof(unsigned int);

      for (unsigned int color = 0; color < n_colors; ++color)
        bytes +=
          dirichlet_boundary_dofs_masks[color].size() * sizeof(unsigned int);

      return bytes;
    }

    virtual std::size_t
    memory_consumption() const
    {
      return base_memory_consumption();
    }

  protected:
    PortableOperatorBase() = default;

    static unsigned int
    compute_num_blocks(const unsigned int n_cells,
                       const unsigned int nelmt_per_batch)
    {
      if (n_cells == 0u)
        return 0u;
      if constexpr (std::is_same_v<ExecutionSpace,
                                   Kokkos::DefaultHostExecutionSpace>)
        return 1u;

      const unsigned int total_batches =
        (n_cells + nelmt_per_batch - 1u) / nelmt_per_batch;
      return (total_batches <= 128u) ?
               total_batches :
               std::max(128u, (total_batches + 1u) / 2u);
    }

    /**
     * Common deal.II setup shared across BP1-BP6:
     *   1. Validate homogeneous Dirichlet constraints up front.
     *   2. Reuse or construct Utilities::MPI::Partitioner (always non-null).
     *   3. Extract 1D ShapeInfo tables (and upload collocation derivatives
     *      only when requested by Laplace operators).
     *   4. Partition cells into 1 unified color or 3 stock deal.II overlap
     *      colors (0 = 1st half interior, 1 = boundary shell, 2 = 2nd half
     *      interior).
     *   5. Upload Dirichlet-masked lexicographic cell DoF maps.
     */
    void
    initialize_base(
      const DoFHandler<dim>           &dof_handler_in,
      const AffineConstraints<Number> &constraints,
      const Quadrature<1>             &quadrature_1d_in,
      const bool                       overlap_comm_comp,
      const bool                       need_collocation_gradients,
      const std::shared_ptr<const Utilities::MPI::Partitioner>
        &external_partitioner = nullptr)
    {
      PortableOperatorBase::clear();

      AssertDimension(dim, 3);
      AssertDimension(dof_handler_in.get_fe().n_dofs_per_cell(), n_local_dofs);
      AssertDimension(quadrature_1d_in.size(), nq);

      for (const auto &line : constraints.get_lines())
        {
          AssertThrow(
            line.entries.empty() && line.inhomogeneity == Number(0),
            ExcMessage(
              "PortableOperatorBase currently supports homogeneous Dirichlet "
              "constraints; hanging-node or inhomogeneous constraints were "
              "detected."));
        }

      this->dof_handler_ptr                   = &dof_handler_in;
      this->quadrature_1d_stored              = quadrature_1d_in;
      this->total_dofs                        = dof_handler_in.n_dofs();
      this->overlap_communication_computation = overlap_comm_comp;

      const ExecutionSpace exec{};

      // 1. Reuse or construct Utilities::MPI::Partitioner (always non-null)
      const auto *parallel_tria =
        dynamic_cast<const parallel::TriangulationBase<dim> *>(
          &dof_handler_in.get_triangulation());
      if (external_partitioner != nullptr)
        {
          this->partitioner = external_partitioner;
        }
      else if (parallel_tria != nullptr)
        {
          const IndexSet locally_relevant_dofs =
            DoFTools::extract_locally_relevant_dofs(dof_handler_in);
          this->partitioner = std::make_shared<Utilities::MPI::Partitioner>(
            dof_handler_in.locally_owned_dofs(),
            locally_relevant_dofs,
            parallel_tria->get_mpi_communicator());
        }
      else
        {
          this->partitioner =
            std::make_shared<Utilities::MPI::Partitioner>(this->total_dofs);
        }

      this->locally_owned_size = this->partitioner->locally_owned_size();
      this->ghost_size         = this->partitioner->n_ghost_indices();
      this->has_ghost_exchange =
        (this->partitioner->n_mpi_processes() > 1u) &&
        (this->ghost_size > 0u || this->partitioner->n_import_indices() > 0u);

      const std::size_t n_mpi_local_dofs =
        static_cast<std::size_t>(locally_owned_size) + ghost_size;
      AssertThrow(
        n_mpi_local_dofs <
          static_cast<std::size_t>(numbers::invalid_unsigned_int),
        ExcMessage("Local DoF index exceeds 32-bit unsigned int range."));

      // 2. Extract 1D ShapeInfo tables (works for QGauss and QGaussLobatto)
      const dealii::internal::MatrixFreeFunctions::ShapeInfo<Number> shape_info(
        quadrature_1d_in, dof_handler_in.get_fe());

      const unsigned int n_shape_vals = n_dofs_1d * nq;
      for (unsigned int i = 0; i < n_shape_vals; ++i)
        this->shape_values_const[i] = shape_info.data.front().shape_values[i];

      if (need_collocation_gradients)
        {
          this->co_shape_gradients = Kokkos::View<Number *, DeviceMemSpace>(
            Kokkos::view_alloc("ceed_bp_co_shape_gradients",
                               Kokkos::WithoutInitializing),
            nq * nq);
          auto cg_host = Kokkos::create_mirror_view(this->co_shape_gradients);
          for (int i = 0; i < nq * nq; ++i)
            cg_host(i) = shape_info.data.front().shape_gradients_collocation[i];
          Kokkos::deep_copy(exec, this->co_shape_gradients, cg_host);
        }

      const std::vector<unsigned int> &lex_numbering =
        shape_info.lexicographic_numbering;

      // 3. Build MPI-local constraint bitmask and owned constrained list
      std::vector<std::uint8_t> is_constrained_local(n_mpi_local_dofs, 0);
      std::vector<unsigned int> owned_constrained_host;
      owned_constrained_host.reserve(constraints.n_constraints());

      for (const auto &line : constraints.get_lines())
        {
          if (partitioner->in_local_range(line.index) ||
              partitioner->is_ghost_entry(line.index))
            {
              const unsigned int local_dof =
                partitioner->global_to_local(line.index);
              if (local_dof < n_mpi_local_dofs)
                {
                  is_constrained_local[local_dof] = 1;
                  if (local_dof < locally_owned_size)
                    owned_constrained_host.push_back(local_dof);
                }
            }
        }

      this->owned_constrained_dofs =
        Kokkos::View<unsigned int *, DeviceMemSpace>(
          Kokkos::view_alloc("ceed_bp_owned_constrained_dofs",
                             Kokkos::WithoutInitializing),
          owned_constrained_host.size());
      if (!owned_constrained_host.empty())
        {
          auto constr_host =
            Kokkos::create_mirror_view(this->owned_constrained_dofs);
          for (std::size_t i = 0; i < owned_constrained_host.size(); ++i)
            constr_host(i) = owned_constrained_host[i];
          Kokkos::deep_copy(exec, this->owned_constrained_dofs, constr_host);
        }

      // 4. Collect locally owned cells & classify for 1-color or 3-color overlap
      std::vector<CellIterator> owned_cells;
      owned_cells.reserve(parallel_tria ?
                            parallel_tria->n_locally_owned_active_cells() :
                            dof_handler_in.get_triangulation().n_active_cells());
      for (const auto &cell : dof_handler_in.active_cell_iterators())
        if (cell->is_locally_owned())
          owned_cells.push_back(cell);

      std::vector<types::global_dof_index>   cell_dofs(n_local_dofs);
      std::vector<std::vector<unsigned int>> flat_lex_dofs_per_color;

      if (!owned_cells.empty())
        {
          if (has_ghost_exchange && overlap_communication_computation)
            {
              std::vector<CellIterator> interior_cells;
              std::vector<unsigned int> interior_dofs;
              std::vector<CellIterator> boundary_cells;
              std::vector<unsigned int> boundary_dofs;
              interior_cells.reserve(owned_cells.size());
              interior_dofs.reserve(owned_cells.size() * n_local_dofs);

              std::array<unsigned int, n_local_dofs> mapped_dofs{};
              for (const auto &cell : owned_cells)
                {
                  cell->get_dof_indices(cell_dofs);
                  bool touches_unconstrained_ghost = false;
                  for (unsigned int i = 0; i < n_local_dofs; ++i)
                    {
                      const types::global_dof_index gdof =
                        cell_dofs[lex_numbering[i]];
                      const unsigned int ldof =
                        partitioner->global_to_local(gdof);
                      if (ldof < n_mpi_local_dofs && is_constrained_local[ldof])
                        {
                          mapped_dofs[i] = numbers::invalid_unsigned_int;
                        }
                      else
                        {
                          mapped_dofs[i] = ldof;
                          if (ldof >= locally_owned_size)
                            touches_unconstrained_ghost = true;
                        }
                    }

                  if (touches_unconstrained_ghost)
                    {
                      boundary_cells.push_back(cell);
                      boundary_dofs.insert(boundary_dofs.end(),
                                           mapped_dofs.begin(),
                                           mapped_dofs.end());
                    }
                  else
                    {
                      interior_cells.push_back(cell);
                      interior_dofs.insert(interior_dofs.end(),
                                           mapped_dofs.begin(),
                                           mapped_dofs.end());
                    }
                }

              // Stock deal.II 3-color layout:
              //   color 0: 1st half of interior cells (overlaps forward MPI)
              //   color 1: boundary shell cells (touch ghost DoFs)
              //   color 2: 2nd half of interior cells (overlaps reverse MPI)
              const std::size_t half = interior_cells.size() / 2u;
              colored_cells.resize(3);
              flat_lex_dofs_per_color.resize(3);

              colored_cells[0].assign(interior_cells.begin(),
                                      interior_cells.begin() + half);
              flat_lex_dofs_per_color[0].assign(
                interior_dofs.begin(),
                interior_dofs.begin() + half * n_local_dofs);

              colored_cells[1]           = std::move(boundary_cells);
              flat_lex_dofs_per_color[1] = std::move(boundary_dofs);

              colored_cells[2].assign(interior_cells.begin() + half,
                                      interior_cells.end());
              flat_lex_dofs_per_color[2].assign(
                interior_dofs.begin() + half * n_local_dofs,
                interior_dofs.end());
            }
          else
            {
              colored_cells.resize(1);
              flat_lex_dofs_per_color.resize(1);
              colored_cells[0] = std::move(owned_cells);
              flat_lex_dofs_per_color[0].resize(colored_cells[0].size() *
                                                n_local_dofs);

              for (std::size_t c = 0; c < colored_cells[0].size(); ++c)
                {
                  colored_cells[0][c]->get_dof_indices(cell_dofs);
                  unsigned int *dst_cell =
                    &flat_lex_dofs_per_color[0][c * n_local_dofs];
                  for (unsigned int i = 0; i < n_local_dofs; ++i)
                    {
                      const types::global_dof_index gdof =
                        cell_dofs[lex_numbering[i]];
                      const unsigned int ldof =
                        partitioner->global_to_local(gdof);
                      dst_cell[i] =
                        (ldof < n_mpi_local_dofs && is_constrained_local[ldof]) ?
                          numbers::invalid_unsigned_int :
                          ldof;
                    }
                }
            }
        }

      // 5. Upload Dirichlet-masked cell DoF maps to device
      this->n_colors = colored_cells.size();
      this->n_cells_per_color.assign(n_colors, 0u);
      this->dirichlet_boundary_dofs_masks.clear();
      this->dirichlet_boundary_dofs_masks.resize(n_colors);

      for (unsigned int color = 0; color < n_colors; ++color)
        {
          const unsigned int n_cells = colored_cells[color].size();
          this->n_cells_per_color[color] = n_cells;
          if (n_cells == 0u)
            continue;

          this->dirichlet_boundary_dofs_masks[color] =
            Kokkos::View<unsigned int **, DeviceMemSpace>(
              Kokkos::view_alloc("ceed_bp_dirichlet_dofs_" +
                                   std::to_string(color),
                                 Kokkos::WithoutInitializing),
              n_local_dofs,
              n_cells);

          auto mask_host =
            Kokkos::create_mirror_view(this->dirichlet_boundary_dofs_masks[color]);

          const auto &flat_dofs = flat_lex_dofs_per_color[color];
          for (unsigned int cell_id = 0; cell_id < n_cells; ++cell_id)
            {
              const unsigned int *src_cell =
                &flat_dofs[static_cast<std::size_t>(cell_id) * n_local_dofs];
              for (unsigned int i = 0; i < n_local_dofs; ++i)
                mask_host(i, cell_id) = src_cell[i];
            }

          Kokkos::deep_copy(exec,
                            this->dirichlet_boundary_dofs_masks[color],
                            mask_host);
        }

      exec.fence();
    }

    /**
     * Tiled CPU WorkStream + FEValues geometry setup on Kokkos's default
     * ExecutionSpace{}. Keeps peak host scratch memory bounded (~4 MB/tile)
     * while evaluating JxW (Mass) or inverse_jacobian + JxW (Laplace) and
     * invoking the derived operator's GPU tile-fill kernel.
     */
    template <bool need_inv_jacobian, typename GpuTileCallback>
    void
    setup_geometry_tiles(const Mapping<dim> &mapping,
                         GpuTileCallback   &&gpu_tile_callback) const
    {
      const ExecutionSpace exec{};
      const Quadrature<dim> quad_3d(quadrature_1d_stored);
      const UpdateFlags     flags =
        need_inv_jacobian ? (update_inverse_jacobians | update_JxW_values) :
                            update_JxW_values;

      constexpr std::size_t target_tile_bytes = 4u * 1024u * 1024u;
      constexpr std::size_t scalars_per_q     = need_inv_jacobian ?
                                                  (dim * dim + 1u) :
                                                  1u;
      constexpr std::size_t bytes_per_cell_tile =
        static_cast<std::size_t>(n_q_points) * scalars_per_q * sizeof(Number);
      constexpr unsigned int max_tile_cells = std::clamp<unsigned int>(
        static_cast<unsigned int>(target_tile_bytes / bytes_per_cell_tile),
        16u,
        4096u);

      using InvJacTileDev =
        Kokkos::View<Number **[dim][dim], Kokkos::LayoutRight, DeviceMemSpace>;
      using JxWTileDev =
        Kokkos::View<Number **, Kokkos::LayoutRight, DeviceMemSpace>;

      struct TileScratch
      {
        FEValues<dim> fe_values;

        TileScratch(const Mapping<dim>       &m,
                    const FiniteElement<dim> &fe,
                    const Quadrature<dim>    &q,
                    const UpdateFlags         f)
          : fe_values(m, fe, q, f)
        {
          fe_values.always_allow_check_for_cell_similarity(true);
        }

        TileScratch(const TileScratch &other)
          : fe_values(other.fe_values.get_mapping(),
                      other.fe_values.get_fe(),
                      other.fe_values.get_quadrature(),
                      other.fe_values.get_update_flags())
        {
          fe_values.always_allow_check_for_cell_similarity(true);
        }
      };

      const unsigned int n_cpu_threads = MultithreadInfo::n_threads();

      for (unsigned int color = 0; color < n_colors; ++color)
        {
          const unsigned int n_cells = n_cells_per_color[color];
          if (n_cells == 0u)
            continue;

          const unsigned int tile_cap = std::min(n_cells, max_tile_cells);
          const unsigned int n_tiles  = (n_cells + tile_cap - 1u) / tile_cap;

          InvJacTileDev inv_jac_dev;
          if constexpr (need_inv_jacobian)
            inv_jac_dev = InvJacTileDev(
              Kokkos::view_alloc("ceed_bp_ij_dev", Kokkos::WithoutInitializing),
              tile_cap,
              n_q_points);
          auto inv_jac_host = Kokkos::create_mirror_view(inv_jac_dev);

          JxWTileDev jxw_dev(
            Kokkos::view_alloc("ceed_bp_jxw_dev", Kokkos::WithoutInitializing),
            tile_cap,
            n_q_points);
          auto jxw_host = Kokkos::create_mirror_view(jxw_dev);

          TileScratch serial_scratch(mapping,
                                     dof_handler_ptr->get_fe(),
                                     quad_3d,
                                     flags);

          for (unsigned int tile_idx = 0; tile_idx < n_tiles; ++tile_idx)
            {
              const unsigned int cell_offset = tile_idx * tile_cap;
              const unsigned int cur_tile =
                std::min(tile_cap, n_cells - cell_offset);

              auto eval_cell = [&](const unsigned int t, TileScratch &sc) {
                sc.fe_values.reinit(colored_cells[color][cell_offset + t]);
                for (unsigned int q = 0; q < n_q_points; ++q)
                  {
                    jxw_host(t, q) = static_cast<Number>(sc.fe_values.JxW(q));
                    if constexpr (need_inv_jacobian)
                      {
                        const auto &ij = sc.fe_values.inverse_jacobian(q);
                        for (int d1 = 0; d1 < dim; ++d1)
                          for (int d2 = 0; d2 < dim; ++d2)
                            inv_jac_host(t, q, d1, d2) =
                              static_cast<Number>(ij[d1][d2]);
                      }
                  }
              };

              if (n_cpu_threads > 1u && cur_tile >= 32u)
                {
                  auto worker = [&](const unsigned int t,
                                    TileScratch       &sc,
                                    int & /*copy*/) { eval_cell(t, sc); };
                  WorkStream::run(0u,
                                  cur_tile,
                                  worker,
                                  std::function<void(const int &)>(),
                                  TileScratch(mapping,
                                              dof_handler_ptr->get_fe(),
                                              quad_3d,
                                              flags),
                                  0);
                }
              else
                {
                  for (unsigned int t = 0; t < cur_tile; ++t)
                    eval_cell(t, serial_scratch);
                }

              const auto tile_range   = std::make_pair(0u, cur_tile);
              auto       jxw_dev_sub  = Kokkos::subview(jxw_dev,
                                                  tile_range,
                                                  Kokkos::ALL);
              auto       jxw_host_sub = Kokkos::subview(jxw_host,
                                                   tile_range,
                                                   Kokkos::ALL);
              Kokkos::deep_copy(exec, jxw_dev_sub, jxw_host_sub);

              if constexpr (need_inv_jacobian)
                {
                  auto ij_dev_sub  = Kokkos::subview(inv_jac_dev,
                                                    tile_range,
                                                    Kokkos::ALL,
                                                    Kokkos::ALL,
                                                    Kokkos::ALL);
                  auto ij_host_sub = Kokkos::subview(inv_jac_host,
                                                     tile_range,
                                                     Kokkos::ALL,
                                                     Kokkos::ALL,
                                                     Kokkos::ALL);
                  Kokkos::deep_copy(exec, ij_dev_sub, ij_host_sub);
                }

              gpu_tile_callback(exec,
                                color,
                                cell_offset,
                                cur_tile,
                                inv_jac_dev,
                                jxw_dev);
              exec.fence();
            }
        }
    }

    virtual void
    launch_color(const ExecutionSpace     &exec,
                 const unsigned int        color,
                 const DeviceView<Number> &src_device,
                 DeviceView<Number>       &dst_device) const = 0;

    void
    apply_constrained_values(const VectorType     &src,
                             VectorType           &dst,
                             const ExecutionSpace &exec,
                             const bool            add_mode = false) const
    {
      const unsigned int n_constr = owned_constrained_dofs.extent(0);
      if (n_constr == 0u)
        return;

      if (add_mode)
        {
          Kokkos::parallel_for(
            "CeedBP::add_constrained_values",
            Kokkos::RangePolicy<ExecutionSpace>(exec, 0u, n_constr),
            internal::ApplyConstrainedValuesFunctor<Number, true>{
              owned_constrained_dofs, src.get_values(), dst.get_values()});
        }
      else
        {
          Kokkos::parallel_for(
            "CeedBP::copy_constrained_values",
            Kokkos::RangePolicy<ExecutionSpace>(exec, 0u, n_constr),
            internal::ApplyConstrainedValuesFunctor<Number, false>{
              owned_constrained_dofs, src.get_values(), dst.get_values()});
        }
    }

    const DoFHandler<dim>                             *dof_handler_ptr = nullptr;
    Quadrature<1>                                      quadrature_1d_stored;
    std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;
    size_type                                          total_dofs         = 0;
    unsigned int                                       locally_owned_size = 0;
    unsigned int                                       ghost_size         = 0;
    bool has_ghost_exchange                = false;
    bool overlap_communication_computation = false;

    unsigned int                           n_colors = 0;
    std::vector<unsigned int>              n_cells_per_color;
    std::vector<std::vector<CellIterator>> colored_cells;

    Kokkos::Array<Number, n_dofs_1d * nq>        shape_values_const{};
    Kokkos::View<Number *, DeviceMemSpace>       co_shape_gradients;
    Kokkos::View<unsigned int *, DeviceMemSpace> owned_constrained_dofs;

    std::vector<Kokkos::View<unsigned int **, DeviceMemSpace>>
      dirichlet_boundary_dofs_masks;

  private:
    void
    vmult_impl(VectorType       &dst,
               const VectorType &src,
               const bool        add_mode) const
    {
      Assert(partitioner != nullptr, ExcNotInitialized());
      AssertDimension(dst.size(), src.size());
      Assert(src.get_partitioner()->is_compatible(*partitioner),
             ExcMessage(
               "Source vector partitioner is not compatible with operator."));
      Assert(dst.get_partitioner()->is_compatible(*partitioner),
             ExcMessage(
               "Destination vector partitioner is not compatible with operator."));

      const ExecutionSpace exec{};
      const unsigned int   n_owned     = src.locally_owned_size();
      const unsigned int   n_ghost     = has_ghost_exchange ? ghost_size : 0u;
      const unsigned int   total_local = n_owned + n_ghost;

      DeviceView<Number> src_device(const_cast<Number *>(src.get_values()),
                                    total_local);
      DeviceView<Number> dst_device(dst.get_values(), total_local);

      if (!add_mode && total_local > 0u)
        Kokkos::deep_copy(exec, dst_device, Number(0));

      // Case 1: Single-GPU or serial — pure async on ExecutionSpace{}
      if (!has_ghost_exchange)
        {
          for (unsigned int color = 0; color < n_colors; ++color)
            launch_color(exec, color, src_device, dst_device);
          apply_constrained_values(src, dst, exec, add_mode);
          return;
        }

      Assert(!dst.has_ghost_elements(),
             ExcMessage("Destination vector must not have ghost elements."));

      // Case 2: Multi-GPU stock deal.II 3-color overlap
      if (overlap_communication_computation)
        {
          src.update_ghost_values_start(0);
          launch_color(exec, 0u, src_device, dst_device);
          src.update_ghost_values_finish();

          launch_color(exec, 1u, src_device, dst_device);
          exec.fence();

          dst.compress_start(0, VectorOperation::add);
          launch_color(exec, 2u, src_device, dst_device);
          dst.compress_finish(VectorOperation::add);

          src.zero_out_ghost_values();
          apply_constrained_values(src, dst, exec, add_mode);
          return;
        }

      // Case 3: Multi-GPU non-overlapped (1 color)
      src.update_ghost_values();
      for (unsigned int color = 0; color < n_colors; ++color)
        launch_color(exec, color, src_device, dst_device);
      exec.fence();
      dst.compress(VectorOperation::add);
      src.zero_out_ghost_values();
      apply_constrained_values(src, dst, exec, add_mode);
    }
  };

} // namespace CeedBP

#endif // ceed_bp_operator_base_h
