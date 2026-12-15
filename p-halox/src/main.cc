#include <deal.II/base/memory_space.h>
#include <deal.II/base/mpi.h>

#include <mpi.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include "halox_benchmark.h"
#include "halox_config.h"

namespace
{
  bool
  launched_under_mpi()
  {
    return std::getenv("OMPI_COMM_WORLD_RANK") != nullptr ||
           std::getenv("PMI_RANK") != nullptr ||
           std::getenv("PMIX_RANK") != nullptr ||
           std::getenv("SLURM_PROCID") != nullptr ||
           std::getenv("MV2_COMM_WORLD_RANK") != nullptr;
  }

  int
  safe_mpi_rank()
  {
    int initialized = 0;
    int finalized   = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized)
      {
        int rank = -1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank;
      }
    return -1;
  }

  void
  abort_mpi_if_initialized(const int exit_code)
  {
    int initialized = 0;
    int finalized   = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized)
      MPI_Abort(MPI_COMM_WORLD, exit_code);
  }

  template <typename Number, typename MemorySpaceType>
  void
  dispatch_benchmark(const Halox::BenchmarkConfig &cfg)
  {
    Halox::HaloExchangeBenchmark<Number, MemorySpaceType> benchmark(cfg);
    benchmark.run();
  }
} // namespace

int
main(int argc, char *argv[])
{
  // Handle --help / -h cleanly before MPI_Init when invoked directly (outside mpirun)
  if (!launched_under_mpi())
    {
      for (int i = 1; i < argc; ++i)
        {
          const std::string arg(argv[i]);
          if (arg == "--help" || arg == "-h")
            {
              Halox::print_usage(std::cout);
              return 0;
            }
        }
    }

  try
    {
      dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv);

      Halox::BenchmarkConfig config;
      std::string            err;
      if (!Halox::parse_cli(argc, argv, config, err))
        {
          if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0u)
            {
              if (err != "help")
                std::cerr << "Error: " << err << "\n\n";
              Halox::print_usage(std::cout);
            }
          return (err == "help") ? 0 : 1;
        }

      if (config.precision == Halox::PrecisionMode::FP64)
        {
          if (config.memory_space == Halox::MemorySpaceMode::Device)
            dispatch_benchmark<double, dealii::MemorySpace::Default>(config);
          else
            dispatch_benchmark<double, dealii::MemorySpace::Host>(config);
        }
      else
        {
          if (config.memory_space == Halox::MemorySpaceMode::Device)
            dispatch_benchmark<float, dealii::MemorySpace::Default>(config);
          else
            dispatch_benchmark<float, dealii::MemorySpace::Host>(config);
        }

      return 0;
    }
  catch (const std::exception &exc)
    {
      const int rank = safe_mpi_rank();
      std::cerr << "\n----------------------------------------------------\n"
                << "[rank " << rank << "] Exception on processing:\n"
                << exc.what() << "\n"
                << "Aborting!\n"
                << "----------------------------------------------------\n"
                << std::flush;
      abort_mpi_if_initialized(1);
      return 1;
    }
  catch (...)
    {
      const int rank = safe_mpi_rank();
      std::cerr << "\n----------------------------------------------------\n"
                << "[rank " << rank << "] Unknown exception!\n"
                << "Aborting!\n"
                << "----------------------------------------------------\n"
                << std::flush;
      abort_mpi_if_initialized(1);
      return 1;
    }
}
