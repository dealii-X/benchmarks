#ifndef halox_benchmark_h
#define halox_benchmark_h

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/config.h>
#include <deal.II/base/convergence_table.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/memory_space.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/base/point.h>
#include <deal.II/base/timer.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "halox_config.h"
#include "halox_metrics.h"

namespace Halox
{
  template <typename Number, typename MemorySpaceType>
  class HaloExchangeBenchmark
  {
  public:
    static constexpr int  dim = 3;
    static constexpr bool is_device_space =
      std::is_same_v<MemorySpaceType, dealii::MemorySpace::Default>;

    using VectorType =
      dealii::LinearAlgebra::distributed::Vector<Number, MemorySpaceType>;
    using KokkosMemSpace  = typename MemorySpaceType::kokkos_space;
    using KokkosExecSpace = typename KokkosMemSpace::execution_space;

    explicit HaloExchangeBenchmark(const BenchmarkConfig &config_in)
      : config(config_in)
      , mpi_communicator(MPI_COMM_WORLD)
      , triangulation(mpi_communicator)
      , fe(make_fe(config_in.degree, config_in.components))
      , dof_handler(triangulation)
      , is_root(dealii::Utilities::MPI::this_mpi_process(mpi_communicator) == 0u)
      , pcout(std::cout, is_root)
    {}

    void
    run()
    {
      env_info = collect_runtime_env_info(mpi_communicator, is_device_space);

      print_settings_header();
      print_runtime_warnings();
      csv_writer.open(config.csv_path, is_root);

      struct MeshStep
      {
        unsigned int              cycle;
        unsigned int              n_refine;
        std::vector<unsigned int> subdivisions;
        std::uint64_t             projected_dofs;
      };

      std::vector<MeshStep> steps;
      bool                  sweep_terminated = false;
      unsigned int          stopped_cycle    = 0u;
      std::uint64_t         stopped_dofs     = 0ull;

      if (config.schedule == MeshScheduleMode::SingleRefine)
        {
          const unsigned int cycle = 3u * config.refine_level;
          steps.push_back(MeshStep{cycle,
                                   config.refine_level,
                                   {1u, 1u, 1u},
                                   project_dofs(config.refine_level, 0u)});
        }
      else if (config.schedule == MeshScheduleMode::SingleCycle)
        {
          const unsigned int        n_refine  = config.single_cycle / 3u;
          const unsigned int        remainder = config.single_cycle % 3u;
          std::vector<unsigned int> subdivisions(dim, 1u);
          for (unsigned int d = 0; d < remainder; ++d)
            subdivisions[d] = 2u;
          steps.push_back(MeshStep{config.single_cycle,
                                   n_refine,
                                   subdivisions,
                                   project_dofs(n_refine, remainder)});
        }
      else
        {
          for (unsigned int cycle = 0u;
               cycle <= BenchmarkConfig::max_cycle;
               ++cycle)
            {
              const unsigned int  n_refine  = cycle / 3u;
              const unsigned int  remainder = cycle % 3u;
              const std::uint64_t projected = project_dofs(n_refine, remainder);

              if (projected < config.min_dofs)
                continue;

              if (projected > config.max_dofs)
                {
                  sweep_terminated = true;
                  stopped_cycle    = cycle;
                  stopped_dofs     = projected;
                  break;
                }

              std::vector<unsigned int> subdivisions(dim, 1u);
              for (unsigned int d = 0; d < remainder; ++d)
                subdivisions[d] = 2u;
              steps.push_back(
                MeshStep{cycle, n_refine, subdivisions, projected});
            }
        }

      if (steps.empty())
        {
          pcout << "Warning: no mesh cycle matched [" << config.min_dofs
                << ", " << config.max_dofs << "] for degree " << config.degree
                << " and components " << config.components << ".\n";
          return;
        }

      for (const auto &step : steps)
        {
          release_cycle_memory();
          triangulation.clear();

          pcout << "Cycle " << step.cycle << std::endl;

          dealii::Timer setup_timer;
          build_mesh(step.n_refine, step.subdivisions);
          setup_dofs_and_partitioner();
          allocate_vectors();
          sync_memory_space();
          const double setup_wall = setup_timer.wall_time();

          const HaloTopologyStats topo =
            compute_topology_stats<Number>(step.cycle,
                                           triangulation.n_global_active_cells(),
                                           setup_wall,
                                           *partitioner,
                                           mpi_communicator);

          print_cycle_geometry(topo);

          if (config.print_topo)
            print_topology_report<Number>(*partitioner,
                                          mpi_communicator,
                                          std::cout);

          if (config.verify)
            verify_halo_exchange("pre");

          // 1. Forward halo gather: src.update_ghost_values()
          prepare_src_vector();
          const OpTimingResult update_res = measure_operation(
            "update",
            topo.global_oneway_bytes,
            [&]() { src_vec.update_ghost_values(); });
          src_vec.zero_out_ghost_values();
          sync_memory_space();

          // 2. Reverse halo scatter-add: dst.compress(VectorOperation::add)
          prepare_dst_vector();
          const OpTimingResult compress_res = measure_operation(
            "compress",
            topo.global_oneway_bytes,
            [&]() { dst_vec.compress(dealii::VectorOperation::add); });

          // 3. Full Portable::MatrixFree-style matvec halo pair:
          //    src.update_ghost_values() + dst.compress(add) + src.zero_out_ghost_values()
          prepare_src_vector();
          prepare_dst_vector();
          const OpTimingResult roundtrip_res = measure_operation(
            "roundtrip",
            2ull * topo.global_oneway_bytes,
            [&]() {
              src_vec.update_ghost_values();
              dst_vec.compress(dealii::VectorOperation::add);
              src_vec.zero_out_ghost_values();
            });

          if (config.verify)
            verify_halo_exchange("post");

          if (is_root)
            {
              print_halox_line(std::cout, topo, update_res);
              print_halox_line(std::cout, topo, compress_res);
              print_halox_line(std::cout, topo, roundtrip_res);
              std::cout << "\n";
            }

          csv_writer.write_row(config, env_info, topo, update_res);
          csv_writer.write_row(config, env_info, topo, compress_res);
          csv_writer.write_row(config, env_info, topo, roundtrip_res);

          append_table_row(topo, update_res, compress_res, roundtrip_res);
          if (is_root)
            {
              std::cout << "Summary (median-of-reps max-rank duration [s], SI MB & GB/s):\n";
              summary_table.write_text(std::cout);
              std::cout << "\n\n";
            }
        }

      if (sweep_terminated)
        {
          pcout << "Cycle " << stopped_cycle << "\nProjected size "
                << stopped_dofs << " higher than max_dofs (" << config.max_dofs
                << "), terminating sweep.\n\n";
        }

      release_cycle_memory();
    }

  private:
    static std::unique_ptr<dealii::FiniteElement<dim>>
    make_fe(const unsigned int degree, const unsigned int components)
    {
      if (components == 1u)
        return std::make_unique<dealii::FE_Q<dim>>(degree);
      return std::make_unique<dealii::FESystem<dim>>(dealii::FE_Q<dim>(degree),
                                                     components);
    }

    static void
    sync_memory_space()
    {
      if constexpr (is_device_space)
        Kokkos::fence();
    }

    std::uint64_t
    project_dofs(const unsigned int n_refine, const unsigned int remainder) const
    {
      constexpr std::uint64_t u64_max =
        std::numeric_limits<std::uint64_t>::max();

      if (n_refine >= 60u)
        return u64_max;

      const std::uint64_t base_refine = std::uint64_t(1) << n_refine;
      std::uint64_t       projected   = config.components;
      for (unsigned int d = 0; d < dim; ++d)
        {
          const std::uint64_t sub = (d < remainder) ? 2ull : 1ull;
          if (base_refine > (u64_max - 1ull) / (sub * config.degree))
            return u64_max;
          const std::uint64_t n1d = base_refine * sub * config.degree + 1ull;
          if (projected > u64_max / n1d)
            return u64_max;
          projected *= n1d;
        }
      return projected;
    }

    void
    print_settings_header() const
    {
      if (!is_root)
        return;

      std::cout
        << "Settings of parameters:\n"
        << "  Benchmark:               p-halox (deal.II 3D FEM Halo Exchange)\n"
        << "  deal.II version:         " << DEAL_II_VERSION_MAJOR << "."
        << DEAL_II_VERSION_MINOR << "." << DEAL_II_VERSION_SUBMINOR << "\n"
        << "  Kokkos version:          " << env_info.kokkos_version << "\n"
        << "  MPI library:             " << env_info.mpi_library << "\n"
        << "  Hostname (rank 0):       " << env_info.hostname << "\n"
        << "  Number of MPI ranks:     "
        << dealii::Utilities::MPI::n_mpi_processes(mpi_communicator) << "\n"
        << "  Max ranks / node:        " << env_info.ranks_per_node << "\n";

      if constexpr (is_device_space)
        {
          std::cout << "  Max ranks / GPU:         " << env_info.ranks_per_gpu
                    << "\n"
                    << "  GPU device (rank 0):     id=" << env_info.gpu_id
                    << " (" << env_info.gpu_bus_id << ")\n";
        }

      std::cout
        << "  CPU threads / rank:      "
        << dealii::MultithreadInfo::n_threads() << "\n"
        << "  Finite element:          " << fe->get_name() << "\n"
        << "  Polynomial degree:       " << config.degree << "\n"
        << "  FE components:           " << config.components << "\n"
        << "  Ghost DoF set:           " << to_string(config.ghost_set) << "\n"
        << "  Precision:               " << to_string(config.precision) << "\n"
        << "  Memory space:            " << to_string(config.memory_space)
        << " (" << KokkosMemSpace::name() << " / " << KokkosExecSpace::name()
        << ")\n"
        << "  deal.II device MPI:      "
#ifdef DEAL_II_MPI_WITH_DEVICE_SUPPORT
        << "enabled\n"
#else
        << "disabled (host-staged fallback)\n"
#endif
        << "  Warmup / Iters / Reps:   " << config.warmup << " / "
        << config.iters << " / " << config.reps << " (median primary, best logged)\n"
        << "  Barrier each iter:       "
        << (config.barrier_each ? "true" : "false") << "\n"
        << "  Verification (pre+post): " << (config.verify ? "true" : "false")
        << "\n";

      if (!config.tag.empty())
        std::cout << "  Run tag:                 " << config.tag << "\n";

      if (config.schedule == MeshScheduleMode::SingleRefine)
        std::cout << "  Mesh schedule:           single refine (N="
                  << config.refine_level << ")\n";
      else if (config.schedule == MeshScheduleMode::SingleCycle)
        std::cout << "  Mesh schedule:           single mesh cycle (C="
                  << config.single_cycle << ")\n";
      else
        std::cout << "  Mesh schedule:           mesh cycle sweep ["
                  << config.min_dofs << ", " << config.max_dofs << "]\n";

      if (!config.csv_path.empty())
        std::cout << "  CSV output:              " << config.csv_path << "\n";

      std::cout << "\n";
    }

    void
    print_runtime_warnings() const
    {
      if (!is_root)
        return;

      const unsigned int n_ranks =
        dealii::Utilities::MPI::n_mpi_processes(mpi_communicator);

      if (n_ranks == 1u)
        {
          std::cout
            << "Note: running with 1 MPI rank (0 ghost DoFs, 0 MPI halo bytes); "
               "timings reflect single-rank no-op overhead only.\n\n";
        }

      if constexpr (is_device_space)
        {
          if (env_info.ranks_per_gpu > 1u)
            {
              std::cout
                << "WARNING: GPU oversubscription detected (up to "
                << env_info.ranks_per_gpu
                << " MPI ranks share a single physical GPU on a node; rank 0 GPU: "
                << env_info.gpu_bus_id << ").\n"
                << "         Device timings will be dominated by GPU "
                   "context-switching/synchronization contention rather than "
                   "true halo exchange.\n"
                << "         Bind 1 MPI rank per physical GPU (e.g. srun "
                   "--gpus-per-task=1) for valid multi-GPU timings.\n\n";
            }

#ifndef DEAL_II_MPI_WITH_DEVICE_SUPPORT
          std::cout
            << "WARNING: deal.II was built WITHOUT "
               "DEAL_II_MPI_WITH_DEVICE_SUPPORT.\n"
            << "         Every halo exchange stages the ENTIRE local vector "
               "(owned + ghosts) between GPU and host memory;\n"
            << "         reported timings and agg_BW_GBps reflect full-vector "
               "H2D/D2H transfers, not pure halo communication.\n\n";
#endif
        }
    }

    void
    release_cycle_memory()
    {
      src_vec = VectorType();
      dst_vec = VectorType();
      partitioner.reset();
      sync_memory_space();
    }

    void
    build_mesh(const unsigned int               n_refine,
               const std::vector<unsigned int> &subdivisions)
    {
      dealii::Point<dim> p1, p2;
      for (unsigned int d = 0; d < dim; ++d)
        {
          p1[d] = 0.0;
          p2[d] = static_cast<double>(subdivisions[d]);
        }

      dealii::GridGenerator::subdivided_hyper_rectangle(triangulation,
                                                        subdivisions,
                                                        p1,
                                                        p2);

      if (n_refine > 0u)
        triangulation.refine_global(n_refine);
    }

    void
    setup_dofs_and_partitioner()
    {
      dof_handler.reinit(triangulation);
      dof_handler.distribute_dofs(*fe);

      const dealii::IndexSet locally_owned_dofs =
        dof_handler.locally_owned_dofs();
      const dealii::IndexSet ghost_dofs =
        (config.ghost_set == GhostSetMode::Active) ?
          dealii::DoFTools::extract_locally_active_dofs(dof_handler) :
          dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

      partitioner = std::make_shared<dealii::Utilities::MPI::Partitioner>(
        locally_owned_dofs, ghost_dofs, mpi_communicator);
    }

    void
    allocate_vectors()
    {
      src_vec.reinit(partitioner);
      dst_vec.reinit(partitioner);
    }

    static Number
    deterministic_dof_value(const dealii::types::global_dof_index global_dof)
    {
      // Largest prime < 2^24: lossless exact integer in both FP32 and FP64
      return static_cast<Number>((global_dof % 16777213ull) + 1ull);
    }

    void
    copy_host_to_vector(const std::vector<Number> &host_buf, VectorType &vec)
    {
      const std::size_t total_local =
        static_cast<std::size_t>(partitioner->locally_owned_size()) +
        partitioner->n_ghost_indices();
      if (total_local == 0u)
        return;

      Kokkos::View<Number *,
                   KokkosMemSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        vec_view(vec.get_values(), total_local);
      Kokkos::View<const Number *,
                   Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        host_view(host_buf.data(), total_local);
      Kokkos::deep_copy(vec_view, host_view);
    }

    void
    copy_vector_to_host(const VectorType &vec, std::vector<Number> &host_buf)
    {
      const std::size_t total_local =
        static_cast<std::size_t>(partitioner->locally_owned_size()) +
        partitioner->n_ghost_indices();
      host_buf.resize(total_local);
      if (total_local == 0u)
        return;

      Kokkos::View<const Number *,
                   KokkosMemSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        vec_view(vec.get_values(), total_local);
      Kokkos::View<Number *,
                   Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        host_view(host_buf.data(), total_local);
      Kokkos::deep_copy(host_view, vec_view);
    }

    void
    prepare_src_vector()
    {
      const unsigned int  n_owned = partitioner->locally_owned_size();
      const unsigned int  n_ghost = partitioner->n_ghost_indices();
      std::vector<Number> host_buf(
        static_cast<std::size_t>(n_owned) + n_ghost, Number(0));

      for (unsigned int i = 0; i < n_owned; ++i)
        host_buf[i] = deterministic_dof_value(partitioner->local_to_global(i));

      copy_host_to_vector(host_buf, src_vec);
      src_vec.zero_out_ghost_values();
      sync_memory_space();
    }

    void
    prepare_dst_vector()
    {
      dst_vec = Number(0);
      dst_vec.zero_out_ghost_values();
      sync_memory_space();
    }

    void
    verify_halo_exchange(const char *stage)
    {
      const unsigned int n_owned = partitioner->locally_owned_size();
      const unsigned int n_ghost = partitioner->n_ghost_indices();
      const std::size_t  total_local =
        static_cast<std::size_t>(n_owned) + n_ghost;

      std::vector<Number> host_buf(total_local, Number(0));

      // --- Check 1: update_ghost_values() ---
      prepare_src_vector();
      src_vec.update_ghost_values();
      sync_memory_space();
      copy_vector_to_host(src_vec, host_buf);

      std::uint64_t update_errors = 0ull;
      for (unsigned int i = n_owned; i < n_owned + n_ghost; ++i)
        {
          const Number expected =
            deterministic_dof_value(partitioner->local_to_global(i));
          if (host_buf[i] != expected)
            ++update_errors;
        }
      src_vec.zero_out_ghost_values();

      // --- Check 2: compress(VectorOperation::add) ---
      std::fill(host_buf.begin(), host_buf.begin() + n_owned, Number(0));
      std::fill(host_buf.begin() + n_owned, host_buf.end(), Number(1));
      dst_vec.zero_out_ghost_values(); // ensures vector_is_ghosted == false
      copy_host_to_vector(host_buf, dst_vec);

      dst_vec.compress(dealii::VectorOperation::add);
      sync_memory_space();
      copy_vector_to_host(dst_vec, host_buf);

      std::vector<unsigned int> expected_multiplicity(n_owned, 0u);
      for (const auto &range : partitioner->import_indices())
        for (unsigned int j = range.first; j < range.second; ++j)
          expected_multiplicity[j] += 1u;

      std::uint64_t compress_owned_errors = 0ull;
      for (unsigned int j = 0; j < n_owned; ++j)
        {
          if (host_buf[j] != static_cast<Number>(expected_multiplicity[j]))
            ++compress_owned_errors;
        }

      std::uint64_t compress_ghost_zero_errors = 0ull;
      for (unsigned int i = n_owned; i < n_owned + n_ghost; ++i)
        {
          if (host_buf[i] != Number(0))
            ++compress_ghost_zero_errors;
        }

      const std::uint64_t total_update_errors =
        dealii::Utilities::MPI::sum(update_errors, mpi_communicator);
      const std::uint64_t total_compress_errors =
        dealii::Utilities::MPI::sum(compress_owned_errors, mpi_communicator);
      const std::uint64_t total_zero_errors =
        dealii::Utilities::MPI::sum(compress_ghost_zero_errors,
                                    mpi_communicator);

      AssertThrow(
        total_update_errors == 0ull && total_compress_errors == 0ull &&
          total_zero_errors == 0ull,
        dealii::ExcMessage(
          std::string("Halo-exchange verification (") + stage +
          ") FAILED: update_errors=" + std::to_string(total_update_errors) +
          ", compress_add_errors=" + std::to_string(total_compress_errors) +
          ", compress_ghost_zero_errors=" + std::to_string(total_zero_errors)));

      pcout << "  Verification (" << stage
            << "):       PASS (update_ghost_values + compress(add) exact)\n";
    }

    template <typename OpCallable>
    OpTimingResult
    measure_operation(const std::string  &op_name,
                      const std::uint64_t comm_bytes_per_iter,
                      OpCallable        &&op)
    {
      struct RepSample
      {
        double       min_s    = 0.0;
        double       avg_s    = 0.0;
        double       max_s    = 0.0;
        unsigned int min_rank = 0u;
        unsigned int max_rank = 0u;
      };

      // Warmup (ensures lazy Partitioner device index & buffer init and RDMA warmup)
      sync_memory_space();
      MPI_Barrier(mpi_communicator);
      for (unsigned int w = 0; w < config.warmup; ++w)
        op();
      sync_memory_space();

      std::vector<RepSample> samples;
      samples.reserve(config.reps);

      for (unsigned int rep = 0; rep < config.reps; ++rep)
        {
          double local_per_iter = 0.0;

          if (!config.barrier_each)
            {
              sync_memory_space();
              MPI_Barrier(mpi_communicator);
              const double t0 = MPI_Wtime();
              for (unsigned int it = 0; it < config.iters; ++it)
                op();
              sync_memory_space();
              const double t1 = MPI_Wtime();
              local_per_iter = (t1 - t0) / static_cast<double>(config.iters);
            }
          else
            {
              double local_sum = 0.0;
              for (unsigned int it = 0; it < config.iters; ++it)
                {
                  sync_memory_space();
                  MPI_Barrier(mpi_communicator);
                  const double t0 = MPI_Wtime();
                  op();
                  sync_memory_space();
                  const double t1 = MPI_Wtime();
                  local_sum += (t1 - t0);
                }
              local_per_iter = local_sum / static_cast<double>(config.iters);
            }

          const dealii::Utilities::MPI::MinMaxAvg stat =
            dealii::Utilities::MPI::min_max_avg(local_per_iter,
                                                mpi_communicator);
          samples.push_back(
            RepSample{stat.min, stat.avg, stat.max, stat.min_index, stat.max_index});
        }

      std::sort(samples.begin(),
                samples.end(),
                [](const RepSample &a, const RepSample &b) {
                  return a.max_s < b.max_s;
                });

      OpTimingResult res;
      res.op_name         = op_name;
      res.comm_bytes      = comm_bytes_per_iter;
      res.best_max_time_s = samples.front().max_s;

      const std::size_t n = samples.size();
      if (n % 2u == 1u)
        {
          const RepSample &med = samples[n / 2u];
          res.min_time_s       = med.min_s;
          res.min_rank         = med.min_rank;
          res.avg_time_s       = med.avg_s;
          res.max_time_s       = med.max_s;
          res.max_rank         = med.max_rank;
        }
      else
        {
          const RepSample &lo = samples[n / 2u - 1u];
          const RepSample &hi = samples[n / 2u];
          res.min_time_s      = 0.5 * (lo.min_s + hi.min_s);
          res.min_rank        = hi.min_rank;
          res.avg_time_s      = 0.5 * (lo.avg_s + hi.avg_s);
          res.max_time_s      = 0.5 * (lo.max_s + hi.max_s);
          res.max_rank        = hi.max_rank;
        }

      if (comm_bytes_per_iter > 0ull && res.max_time_s > 0.0)
        {
          res.agg_bw_gbps =
            static_cast<double>(comm_bytes_per_iter) / (res.max_time_s * 1e9);
        }
      else
        {
          res.agg_bw_gbps = 0.0;
        }

      return res;
    }

    void
    print_cycle_geometry(const HaloTopologyStats &topo) const
    {
      if (!is_root)
        return;

      const std::ios::fmtflags saved_flags = std::cout.flags();
      const std::streamsize    saved_prec  = std::cout.precision();

      std::cout
        << "  Number of cells: " << topo.n_cells_global
        << " | Number of DoFs: " << topo.n_dofs_global
        << " | DoFs/rank: " << std::fixed << std::setprecision(1)
        << topo.dofs_per_rank << "\n"
        << "  Setup wall time:         " << std::setprecision(4) << topo.setup_s
        << " s\n"
        << "  Owned DoFs (min/avg/max):  " << std::setprecision(0)
        << topo.owned_dofs.min << " / " << std::setprecision(1)
        << topo.owned_dofs.avg << " / " << std::setprecision(0)
        << topo.owned_dofs.max << "\n"
        << "  Ghost DoFs (min/avg/max):  " << std::setprecision(0)
        << topo.ghost_dofs.min << " [p" << topo.ghost_dofs.min_index << "] / "
        << std::setprecision(1) << topo.ghost_dofs.avg << " / "
        << std::setprecision(0) << topo.ghost_dofs.max << " [p"
        << topo.ghost_dofs.max_index << "]\n"
        << "  Import DoFs (min/avg/max): " << std::setprecision(0)
        << topo.import_dofs.min << " [p" << topo.import_dofs.min_index << "] / "
        << std::setprecision(1) << topo.import_dofs.avg << " / "
        << std::setprecision(0) << topo.import_dofs.max << " [p"
        << topo.import_dofs.max_index << "]\n"
        << "  Neighbors (min/avg/max):   " << std::setprecision(0)
        << topo.ghost_neighbors.min << " / " << std::setprecision(2)
        << topo.ghost_neighbors.avg << " / " << std::setprecision(0)
        << topo.ghost_neighbors.max << " (recv) | "
        << topo.import_neighbors.min << " / " << std::setprecision(2)
        << topo.import_neighbors.avg << " / " << std::setprecision(0)
        << topo.import_neighbors.max << " (send)\n"
        << "  One-way halo volume:     " << std::setprecision(4)
        << (static_cast<double>(topo.global_oneway_bytes) / 1e6)
        << " MB global | peer msg (min/avg/max): " << std::setprecision(2)
        << topo.min_msg_kb << " / " << topo.avg_msg_kb << " / "
        << topo.max_msg_kb << " kB\n";

      std::cout.flags(saved_flags);
      std::cout.precision(saved_prec);
    }

    void
    append_table_row(const HaloTopologyStats &topo,
                     const OpTimingResult    &update_res,
                     const OpTimingResult    &compress_res,
                     const OpTimingResult    &roundtrip_res)
    {
      if (!is_root)
        return;

      summary_table.add_value("cells", topo.n_cells_global);
      summary_table.add_value("dofs", topo.n_dofs_global);
      summary_table.add_value("ghost_avg", topo.ghost_dofs.avg);
      summary_table.add_value("recv_n", topo.ghost_neighbors.avg);
      summary_table.add_value("send_n", topo.import_neighbors.avg);
      summary_table.add_value(
        "comm_MB", static_cast<double>(topo.global_oneway_bytes) / 1e6);
      summary_table.add_value("update_s", update_res.max_time_s);
      summary_table.add_value("compress_s", compress_res.max_time_s);
      summary_table.add_value("roundtrip_s", roundtrip_res.max_time_s);
      summary_table.add_value("update_BW", update_res.agg_bw_gbps);
      summary_table.add_value("compress_BW", compress_res.agg_bw_gbps);
      summary_table.add_value("roundtrip_BW", roundtrip_res.agg_bw_gbps);

      summary_table.set_precision("ghost_avg", 1);
      summary_table.set_precision("recv_n", 2);
      summary_table.set_precision("send_n", 2);
      summary_table.set_precision("comm_MB", 3);
      summary_table.set_scientific("update_s", true);
      summary_table.set_precision("update_s", 3);
      summary_table.set_scientific("compress_s", true);
      summary_table.set_precision("compress_s", 3);
      summary_table.set_scientific("roundtrip_s", true);
      summary_table.set_precision("roundtrip_s", 3);
      summary_table.set_precision("update_BW", 2);
      summary_table.set_precision("compress_BW", 2);
      summary_table.set_precision("roundtrip_BW", 2);
    }

    BenchmarkConfig config;
    RuntimeEnvInfo  env_info;
    MPI_Comm        mpi_communicator;

    dealii::parallel::distributed::Triangulation<dim> triangulation;
    std::unique_ptr<dealii::FiniteElement<dim>>       fe;
    dealii::DoFHandler<dim>                           dof_handler;

    std::shared_ptr<const dealii::Utilities::MPI::Partitioner> partitioner;
    VectorType                                                 src_vec;
    VectorType                                                 dst_vec;

    bool                       is_root;
    dealii::ConditionalOStream pcout;
    dealii::ConvergenceTable   summary_table;
    CsvWriter                  csv_writer;
  };

} // namespace Halox

#endif // halox_benchmark_h
