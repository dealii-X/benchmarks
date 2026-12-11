#ifndef ceed_bp_driver_h
#define ceed_bp_driver_h

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/convergence_table.h>
#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>

#include <deal.II/numerics/vector_tools.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ceed_bp_laplace_operator.h"
#include "ceed_bp_mass_operator.h"

#ifndef CEED_BP_MIN_DEGREE
#  define CEED_BP_MIN_DEGREE 1
#endif
#ifndef CEED_BP_MAX_DEGREE
#  define CEED_BP_MAX_DEGREE 8
#endif

namespace CeedBP
{
  enum class BenchmarkKind
  {
    BP1,
    BP2,
    BP3,
    BP4,
    BP5,
    BP6
  };

  template <BenchmarkKind Kind, int dim, int fe_degree, typename Number>
  struct BenchmarkTraits;

  template <int dim, int fe_degree, typename Number>
  struct BenchmarkTraits<BenchmarkKind::BP1, dim, fe_degree, Number>
  {
    static constexpr const char *name            = "BP1";
    static constexpr const char *binary_name     = "bp1";
    static constexpr const char *description     = "Scalar 3D Mass (QGauss, natural BCs)";
    static constexpr int         n_components    = 1;
    static constexpr int         nq              = fe_degree + 2;
    static constexpr bool        apply_dirichlet = false;
    using FEType                                 = FE_Q<dim>;
    using OperatorType = MassOperator<dim, fe_degree, nq, 1, Number>;

    static FEType
    make_fe()
    {
      return FE_Q<dim>(fe_degree);
    }

    static Quadrature<1>
    make_quadrature_1d()
    {
      return QGauss<1>(nq);
    }
  };

  template <int dim, int fe_degree, typename Number>
  struct BenchmarkTraits<BenchmarkKind::BP2, dim, fe_degree, Number>
  {
    static constexpr const char *name            = "BP2";
    static constexpr const char *binary_name     = "bp2";
    static constexpr const char *description     = "Vector 3D Mass (QGauss, natural BCs)";
    static constexpr int         n_components    = 3;
    static constexpr int         nq              = fe_degree + 2;
    static constexpr bool        apply_dirichlet = false;
    using FEType                                 = FESystem<dim>;
    using OperatorType = MassOperator<dim, fe_degree, nq, 3, Number>;

    static FEType
    make_fe()
    {
      return FESystem<dim>(FE_Q<dim>(fe_degree), 3);
    }

    static Quadrature<1>
    make_quadrature_1d()
    {
      return QGauss<1>(nq);
    }
  };

  template <int dim, int fe_degree, typename Number>
  struct BenchmarkTraits<BenchmarkKind::BP3, dim, fe_degree, Number>
  {
    static constexpr const char *name            = "BP3";
    static constexpr const char *binary_name     = "bp3";
    static constexpr const char *description     = "Scalar 3D Poisson (QGauss, Dirichlet u=0)";
    static constexpr int         n_components    = 1;
    static constexpr int         nq              = fe_degree + 2;
    static constexpr bool        apply_dirichlet = true;
    using FEType                                 = FE_Q<dim>;
    using OperatorType = LaplaceOperator<dim, fe_degree, nq, 1, Number>;

    static FEType
    make_fe()
    {
      return FE_Q<dim>(fe_degree);
    }

    static Quadrature<1>
    make_quadrature_1d()
    {
      return QGauss<1>(nq);
    }
  };

  template <int dim, int fe_degree, typename Number>
  struct BenchmarkTraits<BenchmarkKind::BP4, dim, fe_degree, Number>
  {
    static constexpr const char *name            = "BP4";
    static constexpr const char *binary_name     = "bp4";
    static constexpr const char *description     = "Vector 3D Poisson (QGauss, Dirichlet u=0)";
    static constexpr int         n_components    = 3;
    static constexpr int         nq              = fe_degree + 2;
    static constexpr bool        apply_dirichlet = true;
    using FEType                                 = FESystem<dim>;
    using OperatorType = LaplaceOperator<dim, fe_degree, nq, 3, Number>;

    static FEType
    make_fe()
    {
      return FESystem<dim>(FE_Q<dim>(fe_degree), 3);
    }

    static Quadrature<1>
    make_quadrature_1d()
    {
      return QGauss<1>(nq);
    }
  };

  template <int dim, int fe_degree, typename Number>
  struct BenchmarkTraits<BenchmarkKind::BP5, dim, fe_degree, Number>
  {
    static constexpr const char *name            = "BP5";
    static constexpr const char *binary_name     = "bp5";
    static constexpr const char *description     = "Scalar 3D Collocated GLL Poisson (Dirichlet u=0)";
    static constexpr int         n_components    = 1;
    static constexpr int         nq              = fe_degree + 1;
    static constexpr bool        apply_dirichlet = true;
    using FEType                                 = FE_Q<dim>;
    using OperatorType = LaplaceOperator<dim, fe_degree, nq, 1, Number>;

    static FEType
    make_fe()
    {
      return FE_Q<dim>(fe_degree);
    }

    static Quadrature<1>
    make_quadrature_1d()
    {
      return QGaussLobatto<1>(nq);
    }
  };

  template <int dim, int fe_degree, typename Number>
  struct BenchmarkTraits<BenchmarkKind::BP6, dim, fe_degree, Number>
  {
    static constexpr const char *name            = "BP6";
    static constexpr const char *binary_name     = "bp6";
    static constexpr const char *description     = "Vector 3D Collocated GLL Poisson (Dirichlet u=0)";
    static constexpr int         n_components    = 3;
    static constexpr int         nq              = fe_degree + 1;
    static constexpr bool        apply_dirichlet = true;
    using FEType                                 = FESystem<dim>;
    using OperatorType = LaplaceOperator<dim, fe_degree, nq, 3, Number>;

    static FEType
    make_fe()
    {
      return FESystem<dim>(FE_Q<dim>(fe_degree), 3);
    }

    static Quadrature<1>
    make_quadrature_1d()
    {
      return QGaussLobatto<1>(nq);
    }
  };

  struct BenchmarkConfig
  {
    unsigned int degree            = numbers::invalid_unsigned_int;
    std::size_t  min_size          = 1;
    std::size_t  max_size          = 1000000;
    bool         overlap_comm_comp = false;
    bool         overlap_override  = false;
    unsigned int n_cg_runs         = 2;
    unsigned int n_mv_runs         = 2;
  };

  namespace driver_internal
  {
    template <typename Number>
    constexpr const char *
    precision_tag()
    {
      if constexpr (std::is_same_v<Number, float>)
        return "fp32";
      else
        return "fp64";
    }

    inline std::size_t
    parse_positive_ull(const std::string &s, const char *name)
    {
      if (s.empty() || s[0] == '-')
        throw std::invalid_argument(std::string("Invalid negative or empty ") +
                                    name + ": '" + s + "'");
      std::size_t       pos = 0;
      const std::size_t val = std::stoull(s, &pos);
      if (pos != s.size())
        throw std::invalid_argument(
          std::string("Invalid numeric argument for ") + name + ": '" + s + "'");
      return val;
    }

    inline void
    print_usage(std::ostream &out,
                const char   *binary_name,
                const char   *desc,
                const char   *prec_tag)
    {
      out << "CEED Benchmark Driver — " << desc << " [" << prec_tag << "]\n\n"
          << "Usage:\n"
          << "  ./" << binary_name
          << " <degree> [min_dofs] [max_dofs] [options]\n\n"
          << "Options:\n"
          << "  --overlap / --no-overlap               Enable/disable 3-color deal.II MPI overlap\n"
          << "  --cg-runs N                            CG timing repetitions (default: 2)\n"
          << "  --mv-runs N                            Matvec outer timing loops (default: 2)\n"
          << "  --help                                 Show this help message\n";
    }

    inline bool
    parse_cli(int              argc,
              char            *argv[],
              BenchmarkConfig &cfg,
              std::string     &err)
    {
      std::vector<std::string> positional;
      for (int i = 1; i < argc; ++i)
        {
          const std::string arg(argv[i]);
          if (arg == "--help" || arg == "-h")
            {
              err = "help";
              return false;
            }
          else if (arg == "--overlap")
            {
              cfg.overlap_override  = true;
              cfg.overlap_comm_comp = true;
            }
          else if (arg == "--no-overlap")
            {
              cfg.overlap_override  = true;
              cfg.overlap_comm_comp = false;
            }
          else if (arg == "--cg-runs")
            {
              if (i + 1 >= argc)
                {
                  err = "Missing value after --cg-runs.";
                  return false;
                }
              cfg.n_cg_runs = static_cast<unsigned int>(
                parse_positive_ull(argv[++i], "cg-runs"));
            }
          else if (arg == "--mv-runs")
            {
              if (i + 1 >= argc)
                {
                  err = "Missing value after --mv-runs.";
                  return false;
                }
              cfg.n_mv_runs = static_cast<unsigned int>(
                parse_positive_ull(argv[++i], "mv-runs"));
            }
          else if (!arg.empty() && arg[0] == '-')
            {
              err = "Unknown option: " + arg;
              return false;
            }
          else
            {
              positional.push_back(arg);
            }
        }

      if (positional.empty())
        {
          err = "Expected at least one positional argument (<degree>).";
          return false;
        }

      cfg.degree =
        static_cast<unsigned int>(parse_positive_ull(positional[0], "degree"));
      if (positional.size() > 1)
        cfg.min_size = parse_positive_ull(positional[1], "min_dofs");
      if (positional.size() > 2)
        cfg.max_size = parse_positive_ull(positional[2], "max_dofs");

      if (cfg.degree < CEED_BP_MIN_DEGREE || cfg.degree > CEED_BP_MAX_DEGREE)
        {
          err = "Requested degree " + std::to_string(cfg.degree) +
                " is outside compiled range [" +
                std::to_string(CEED_BP_MIN_DEGREE) + ", " +
                std::to_string(CEED_BP_MAX_DEGREE) + "].";
          return false;
        }

      if (cfg.min_size > cfg.max_size)
        {
          err = "min_dofs cannot exceed max_dofs.";
          return false;
        }

      if (!cfg.overlap_override)
        cfg.overlap_comm_comp =
          (Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) > 1u);

      return true;
    }
  } // namespace driver_internal

  /**
   * Unified CEED BP1-BP6 benchmark problem driver structured after deal.II
   * step-64, using stock deal.II VectorTools::create_right_hand_side,
   * LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>, and
   * SolverCG.
   */
  template <BenchmarkKind Kind, int dim, int fe_degree, typename Number>
  class BenchmarkProblem
  {
  public:
    using Traits       = BenchmarkTraits<Kind, dim, fe_degree, Number>;
    using FEType       = typename Traits::FEType;
    using OperatorType = typename Traits::OperatorType;
    using VectorType =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

    explicit BenchmarkProblem(const BenchmarkConfig &config)
      : config(config)
      , mpi_communicator(MPI_COMM_WORLD)
      , triangulation(mpi_communicator)
      , fe(Traits::make_fe())
      , dof_handler(triangulation)
      , setup_time(0.0)
      , pcout(std::cout, Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
      , time_details(std::cout,
                     Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    {}

    void
    run()
    {
      pcout << "Testing " << Traits::name << " — " << fe.get_name() << " ("
            << driver_internal::precision_tag<Number>() << ")" << std::endl;
      pcout << "No. of GPUs: "
            << Utilities::MPI::n_mpi_processes(mpi_communicator) << std::endl;

      constexpr unsigned int max_cycles = 38;
      for (unsigned int cycle = 0; cycle < max_cycles; ++cycle)
        {
          const unsigned int        n_refine  = cycle / 3;
          const unsigned int        remainder = cycle % 3;
          std::vector<unsigned int> subdivisions(dim, 1u);
          for (unsigned int d = 0; d < remainder; ++d)
            subdivisions[d] = 2u;

          const std::size_t base_refine = std::size_t(1) << n_refine;
          std::size_t       projected_size =
            static_cast<std::size_t>(Traits::n_components);
          for (unsigned int d = 0; d < dim; ++d)
            projected_size *= base_refine * subdivisions[d] * fe_degree + 1;

          if (projected_size < config.min_size)
            continue;

          if (projected_size > config.max_size)
            {
              pcout << "Cycle " << cycle << "\nProjected size "
                    << projected_size
                    << " higher than max size, terminating.\n\n";
              break;
            }

          release_cycle_memory();
          triangulation.clear();
          setup_time = 0.0;

          pcout << "Cycle " << cycle << std::endl;

          Point<dim> p1, p2;
          for (unsigned int d = 0; d < dim; ++d)
            p1[d] = -1.0;
          for (unsigned int d = 0; d < remainder; ++d)
            p2[d] = 2.8;
          for (unsigned int d = remainder; d < dim; ++d)
            p2[d] = 0.9;

          GridGenerator::subdivided_hyper_rectangle(triangulation,
                                                    subdivisions,
                                                    p1,
                                                    p2);
          triangulation.refine_global(n_refine);

          setup_dofs();
          setup_matrix_free();
          compute_rhs();

          pcout << "Total setup time: " << setup_time << "\n\n";
          solve();
          pcout << "\n";

          if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
            {
              convergence_table.set_scientific("matvec", true);
              convergence_table.set_precision("matvec", 3);
              convergence_table.set_scientific("CG_tot_time", true);
              convergence_table.set_precision("CG_tot_time", 3);
              convergence_table.set_scientific("CG_time/iters", true);
              convergence_table.set_precision("CG_time/iters", 3);
              convergence_table.set_scientific("cg_reduction", true);
              convergence_table.set_precision("cg_reduction", 3);
              convergence_table.set_scientific("explicit_res", true);
              convergence_table.set_precision("explicit_res", 2);
              convergence_table.write_text(std::cout);
              std::cout << "\n\n";
            }
        }

      release_cycle_memory();
    }

  private:
    void
    release_cycle_memory()
    {
      matvec_dst_device = VectorType();
      system_rhs_device = VectorType();
      solution_device   = VectorType();
      system_matrix.reset();
      dof_partitioner.reset();
      Kokkos::fence();
    }

    void
    setup_dofs()
    {
      Timer time;

      dof_handler.reinit(triangulation);
      dof_handler.distribute_dofs(fe);

      pcout << "  Number of cells: " << triangulation.n_global_active_cells()
            << " |   Number of DoFs: " << dof_handler.n_dofs() << std::endl;

      locally_owned_dofs = dof_handler.locally_owned_dofs();
      locally_relevant_dofs =
        DoFTools::extract_locally_relevant_dofs(dof_handler);

      dof_partitioner = std::make_shared<Utilities::MPI::Partitioner>(
        locally_owned_dofs, locally_relevant_dofs, mpi_communicator);

      constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
      if constexpr (Traits::apply_dirichlet)
        {
          VectorTools::interpolate_boundary_values(
            dof_handler,
            0,
            Functions::ZeroFunction<dim, Number>(Traits::n_components),
            constraints);
        }
      constraints.close();

      const double wall = time.wall_time();
      setup_time += wall;

      time_details << "     DoFs and constraint set up  (CPU/wall) "
                   << time.cpu_time() << "s/" << wall << "s" << std::endl;
    }

    void
    setup_matrix_free()
    {
      Kokkos::fence();
      Timer time;

      const MappingQ<dim> mapping(fe_degree);
      system_matrix = std::make_unique<OperatorType>(mapping,
                                                     dof_handler,
                                                     constraints,
                                                     config.overlap_comm_comp,
                                                     dof_partitioner);

      system_matrix->initialize_dof_vector(solution_device);
      system_matrix->initialize_dof_vector(system_rhs_device);
      system_matrix->initialize_dof_vector(matvec_dst_device);

      Kokkos::fence();
      const double wall = time.wall_time();
      setup_time += wall;

      time_details << "     Setup matrices   (CPU/wall) " << time.cpu_time()
                   << "s/" << wall << "s" << std::endl;
    }

    void
    compute_rhs()
    {
      Kokkos::fence();
      Timer time;

      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> rhs_host;
      system_matrix->initialize_dof_vector(rhs_host);

      VectorTools::create_right_hand_side(
        MappingQ<dim>(fe_degree),
        dof_handler,
        Quadrature<dim>(Traits::make_quadrature_1d()),
        Functions::ConstantFunction<dim, Number>(Number(1),
                                                 Traits::n_components),
        rhs_host,
        constraints);

      system_rhs_device.import_elements(rhs_host, VectorOperation::insert);

      Kokkos::fence();
      const double wall = time.wall_time();
      setup_time += wall;

      time_details << "     Compute rhs   (CPU/wall) " << time.cpu_time() << "s/"
                   << wall << "s" << std::endl;
    }

    void
    do_matvec()
    {
      system_matrix->vmult(matvec_dst_device, system_rhs_device);
    }

    double
    compute_explicit_relative_residual() const
    {
      VectorType residual;
      residual.reinit(solution_device, /*omit_zeroing_entries=*/true);
      system_matrix->vmult(residual, solution_device);
      residual.add(Number(-1), system_rhs_device);

      const double rhs_norm = system_rhs_device.l2_norm();
      const double res_norm = residual.l2_norm();
      return rhs_norm == 0.0 ? res_norm : (res_norm / rhs_norm);
    }

    void
    solve()
    {
      Kokkos::fence();
      Timer time;

      Utilities::System::MemoryStats stats;
      Utilities::System::get_memory_stats(stats);
      const Utilities::MPI::MinMaxAvg host_memory =
        Utilities::MPI::min_max_avg(stats.VmRSS / 1024.0, mpi_communicator);
      const double op_vram_mb =
        static_cast<double>(system_matrix->memory_consumption()) /
        (1024.0 * 1024.0);

      pcout << "\n"
            << "        Host RSS [MB]:            " << host_memory.min << " [p"
            << host_memory.min_index << "] " << host_memory.avg << " "
            << host_memory.max << " [p" << host_memory.max_index << "]\n"
            << "        Operator GPU views [MB]:  " << op_vram_mb << "\n\n";

      const double       abs_tol = std::is_same_v<Number, float> ? 1e-7 : 1e-16;
      const double       rel_tol = std::is_same_v<Number, float> ? 1e-5 : 1e-9;
      const unsigned int max_cg_steps = 100000u;

      double                          time_cg = 1e10;
      std::pair<unsigned int, double> cg_details{0u, 1.0};

      for (unsigned int run_idx = 0; run_idx < config.n_cg_runs; ++run_idx)
        {
          ReductionControl     solver_control(max_cg_steps, abs_tol, rel_tol);
          SolverCG<VectorType> cg(solver_control);
          solution_device = Number(0);

          Kokkos::fence();
          time.restart();
          bool converged = true;
          try
            {
              cg.solve(*system_matrix,
                       solution_device,
                       system_rhs_device,
                       PreconditionIdentity());
            }
          catch (const SolverControl::NoConvergence &)
            {
              converged = false;
            }
          Kokkos::fence();

          const Utilities::MPI::MinMaxAvg cg_stat =
            Utilities::MPI::min_max_avg(time.wall_time(), mpi_communicator);
          time_cg = std::min(cg_stat.max, time_cg);

          const unsigned int last_step = std::max(1u, solver_control.last_step());
          cg_details.first             = last_step;
          cg_details.second =
            std::pow(solver_control.last_value() /
                       std::max(1e-30, solver_control.initial_value()),
                     1.0 / static_cast<double>(last_step));

          pcout << "Time solve CG              " << cg_stat.max
                << (converged ? "" : "  [NoConvergence]") << "\n";
        }

      const double explicit_rel_res = compute_explicit_relative_residual();
      pcout << "Explicit relative residual ||b - Ax||/||b||: "
            << explicit_rel_res << std::endl;

      double best_mv = 1e10;
      for (unsigned int rep = 0; rep < config.n_mv_runs; ++rep)
        {
          const unsigned int n_mv = dof_handler.n_dofs() < 10000000 ? 200u : 50u;

          Kokkos::fence();
          time.restart();
          for (unsigned int j = 0; j < n_mv; ++j)
            do_matvec();
          Kokkos::fence();

          const Utilities::MPI::MinMaxAvg stat =
            Utilities::MPI::min_max_avg(time.wall_time() / n_mv,
                                        mpi_communicator);
          best_mv = std::min(best_mv, stat.max);

          pcout << "matvec time " << driver_internal::precision_tag<Number>()
                << " " << stat.min << " [p" << stat.min_index << "] " << stat.avg
                << " " << stat.max << " [p" << stat.max_index << "] DoFs/s: "
                << dof_handler.n_dofs() / stat.max /
                     Utilities::MPI::n_mpi_processes(mpi_communicator)
                << std::endl;
        }

      const double cg_per_iter =
        cg_details.first > 0u ? (time_cg / cg_details.first) : 0.0;

      pcout << "Best timings for ndof = " << dof_handler.n_dofs() << "   mv "
            << best_mv << "    CG total " << time_cg << "   CG per iter. "
            << cg_per_iter << std::endl;

      convergence_table.add_value("cells",
                                  triangulation.n_global_active_cells());
      convergence_table.add_value("dofs", dof_handler.n_dofs());
      convergence_table.add_value("matvec", best_mv);
      convergence_table.add_value("CG_tot_time", time_cg);
      convergence_table.add_value("CG_time/iters", cg_per_iter);
      convergence_table.add_value("cg_its", cg_details.first);
      convergence_table.add_value("cg_reduction", cg_details.second);
      convergence_table.add_value("explicit_res", explicit_rel_res);
    }

    BenchmarkConfig config;

    MPI_Comm mpi_communicator;

    parallel::distributed::Triangulation<dim> triangulation;

    FEType                    fe;
    DoFHandler<dim>           dof_handler;
    AffineConstraints<Number> constraints;

    IndexSet                                           locally_owned_dofs;
    IndexSet                                           locally_relevant_dofs;
    std::shared_ptr<const Utilities::MPI::Partitioner> dof_partitioner;

    std::unique_ptr<OperatorType> system_matrix;

    VectorType solution_device;
    VectorType system_rhs_device;
    VectorType matvec_dst_device;

    double setup_time;

    ConvergenceTable convergence_table;

    ConditionalOStream pcout;
    ConditionalOStream time_details;
  };

  template <BenchmarkKind Kind,
            int           dim,
            int           cur_degree,
            int           max_degree,
            typename Number>
  void
  dispatch_degree(const BenchmarkConfig &config)
  {
    if (cur_degree == config.degree)
      {
        BenchmarkProblem<Kind, dim, cur_degree, Number> problem(config);
        problem.run();
        return;
      }
    if constexpr (cur_degree < max_degree)
      dispatch_degree<Kind, dim, cur_degree + 1, max_degree, Number>(config);
  }

  template <BenchmarkKind Kind, typename Number = double>
  int
  run_benchmark_main(int argc, char *argv[])
  {
    static_assert(std::is_same_v<Number, double> ||
                    std::is_same_v<Number, float>,
                  "CeedBP::run_benchmark_main supports double (FP64) or float "
                  "(FP32).");
    using Meta = BenchmarkTraits<Kind, 3, 1, Number>;
    try
      {
        Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv);

        BenchmarkConfig config;
        std::string     err;
        if (!driver_internal::parse_cli(argc, argv, config, err))
          {
            if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
              {
                if (err != "help")
                  std::cerr << "Error: " << err << "\n\n";
                driver_internal::print_usage(
                  std::cout,
                  Meta::binary_name,
                  Meta::description,
                  driver_internal::precision_tag<Number>());
              }
            return err == "help" ? 0 : 1;
          }

        if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
          std::cout << "Settings of parameters:\n"
                    << "  Benchmark:               " << Meta::name << " ("
                    << Meta::description << ")\n"
                    << "  Number of MPI ranks:     "
                    << Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) << "\n"
                    << "  CPU threads / rank:      "
                    << MultithreadInfo::n_threads() << "\n"
                    << "  Polynomial degree:       " << config.degree << "\n"
                    << "  Precision:               "
                    << driver_internal::precision_tag<Number>() << "\n"
                    << "  CG solver:               dealii::SolverCG\n"
                    << "  Overlap comm/comp:       "
                    << (config.overlap_comm_comp ? "true (3-color)" : "false")
                    << "\n"
                    << "  deal.II device MPI:      "
#ifdef DEAL_II_MPI_WITH_DEVICE_SUPPORT
                    << "enabled\n"
#else
                    << "disabled (host staging)\n"
#endif
                    << "  Minimum / Maximum DoFs:  " << config.min_size << " / "
                    << config.max_size << "\n"
                    << "  CG runs / MV runs:       " << config.n_cg_runs
                    << " / " << config.n_mv_runs << "\n\n";

        dispatch_degree<Kind, 3, CEED_BP_MIN_DEGREE, CEED_BP_MAX_DEGREE, Number>(
          config);

        return 0;
      }
    catch (std::exception &exc)
      {
        std::cerr << "\n----------------------------------------------------\n"
                  << "Exception: " << exc.what() << "\nAborting!\n"
                  << "----------------------------------------------------\n";
        return 1;
      }
    catch (...)
      {
        std::cerr << "\nUnknown exception!\nAborting!\n";
        return 1;
      }
  }

} // namespace CeedBP

#endif // ceed_bp_driver_h
