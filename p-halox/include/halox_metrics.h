#ifndef halox_metrics_h
#define halox_metrics_h

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/partitioner.h>

#include <Kokkos_Core.hpp>
#include <mpi.h>

#if defined(KOKKOS_ENABLE_CUDA)
#  include <cuda_runtime_api.h>
#elif defined(KOKKOS_ENABLE_HIP)
#  include <hip/hip_runtime_api.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "halox_config.h"

namespace Halox
{
  struct RuntimeEnvInfo
  {
    std::string  hostname;
    std::string  mpi_library;
    std::string  kokkos_version;
    unsigned int ranks_per_node = 1u;
    unsigned int ranks_per_gpu  = 0u;
    int          gpu_id         = -1;
    std::string  gpu_bus_id     = "none";
  };

  inline std::string
  format_kokkos_version()
  {
#ifdef KOKKOS_VERSION
    const unsigned int major = static_cast<unsigned int>(KOKKOS_VERSION) / 10000u;
    const unsigned int minor = (static_cast<unsigned int>(KOKKOS_VERSION) / 100u) % 100u;
    const unsigned int patch = static_cast<unsigned int>(KOKKOS_VERSION) % 100u;
    return std::to_string(major) + "." + std::to_string(minor) + "." +
           std::to_string(patch);
#else
    return "unknown";
#endif
  }

  inline std::string
  query_mpi_library_short()
  {
    char buf[MPI_MAX_LIBRARY_VERSION_STRING] = {};
    int  len                                 = 0;
    if (MPI_Get_library_version(buf, &len) != MPI_SUCCESS || len <= 0)
      return "unknown";

    std::string s(buf, static_cast<std::size_t>(len));
    const std::size_t nl = s.find_first_of("\r\n");
    if (nl != std::string::npos)
      s.resize(nl);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
      s.pop_back();
    return s.empty() ? "unknown" : s;
  }

  inline std::string
  query_hostname()
  {
    char buf[MPI_MAX_PROCESSOR_NAME] = {};
    int  len                         = 0;
    if (MPI_Get_processor_name(buf, &len) != MPI_SUCCESS || len <= 0)
      return "unknown";
    return std::string(buf, static_cast<std::size_t>(len));
  }

  inline std::string
  query_physical_gpu_id(const int kokkos_dev_id)
  {
#if defined(KOKKOS_ENABLE_CUDA)
    char bus_id[32] = {};
    if (kokkos_dev_id >= 0 &&
        cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), kokkos_dev_id) ==
          cudaSuccess)
      return std::string(bus_id);
#elif defined(KOKKOS_ENABLE_HIP)
    char bus_id[32] = {};
    if (kokkos_dev_id >= 0 &&
        hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), kokkos_dev_id) ==
          hipSuccess)
      return std::string(bus_id);
#endif
    return "dev:" + std::to_string(kokkos_dev_id);
  }

  inline RuntimeEnvInfo
  collect_runtime_env_info(const MPI_Comm comm, const bool device_mode)
  {
    RuntimeEnvInfo info;
    info.hostname       = query_hostname();
    info.mpi_library    = query_mpi_library_short();
    info.kokkos_version = format_kokkos_version();

    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(
      comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);

    int node_size = 1;
    if (node_comm != MPI_COMM_NULL)
      MPI_Comm_size(node_comm, &node_size);

    info.ranks_per_node = dealii::Utilities::MPI::max(
      static_cast<unsigned int>(std::max(1, node_size)), comm);

    if (device_mode)
      {
        const int dev_id = Kokkos::device_id();
        info.gpu_id      = dev_id;
        info.gpu_bus_id  = query_physical_gpu_id(dev_id);

        unsigned int local_ranks_on_gpu = 1u;
        if (node_comm != MPI_COMM_NULL)
          {
            const std::vector<std::string> node_gpu_ids =
              dealii::Utilities::MPI::all_gather(node_comm, info.gpu_bus_id);
            local_ranks_on_gpu = static_cast<unsigned int>(
              std::count(node_gpu_ids.begin(),
                         node_gpu_ids.end(),
                         info.gpu_bus_id));
          }
        info.ranks_per_gpu =
          dealii::Utilities::MPI::max(local_ranks_on_gpu, comm);
      }

    if (node_comm != MPI_COMM_NULL)
      MPI_Comm_free(&node_comm);

    return info;
  }

  struct HaloTopologyStats
  {
    unsigned int  cycle               = 0u;
    std::uint64_t n_cells_global      = 0ull;
    std::uint64_t n_dofs_global       = 0ull;
    unsigned int  n_ranks             = 1u;
    double        dofs_per_rank       = 0.0;
    double        setup_s             = 0.0;
    std::uint64_t global_comm_dofs    = 0ull;
    std::uint64_t global_oneway_bytes = 0ull;

    dealii::Utilities::MPI::MinMaxAvg owned_dofs{};
    dealii::Utilities::MPI::MinMaxAvg ghost_dofs{};
    dealii::Utilities::MPI::MinMaxAvg import_dofs{};
    dealii::Utilities::MPI::MinMaxAvg ghost_neighbors{};
    dealii::Utilities::MPI::MinMaxAvg import_neighbors{};

    // Pure SI kB (bytes / 1000.0)
    double min_msg_kb = 0.0;
    double avg_msg_kb = 0.0;
    double max_msg_kb = 0.0;
  };

  struct OpTimingResult
  {
    std::string   op_name;
    std::uint64_t comm_bytes      = 0ull; // Global MPI bytes transferred per iter
    // Primary statistics from median-of-reps (sorted by max_s across reps)
    double        min_time_s      = 0.0;
    unsigned int  min_rank        = 0u;
    double        avg_time_s      = 0.0;
    double        max_time_s      = 0.0; // Median across reps of critical-path max rank time
    unsigned int  max_rank        = 0u;
    double        best_max_time_s = 0.0; // Min across reps of critical-path max rank time
    double        agg_bw_gbps     = 0.0; // SI GB/s = comm_bytes / (max_time_s * 1e9)
  };

  template <typename Number>
  inline HaloTopologyStats
  compute_topology_stats(
    const unsigned int                         cycle,
    const std::uint64_t                        n_cells_global,
    const double                               setup_s,
    const dealii::Utilities::MPI::Partitioner &partitioner,
    const MPI_Comm                             comm)
  {
    HaloTopologyStats stats;
    stats.cycle          = cycle;
    stats.n_cells_global = n_cells_global;
    stats.n_dofs_global  = static_cast<std::uint64_t>(partitioner.size());
    stats.n_ranks        = dealii::Utilities::MPI::n_mpi_processes(comm);
    stats.dofs_per_rank =
      static_cast<double>(stats.n_dofs_global) / static_cast<double>(stats.n_ranks);
    stats.setup_s = setup_s;

    const std::uint64_t local_owned  = partitioner.locally_owned_size();
    const std::uint64_t local_ghost  = partitioner.n_ghost_indices();
    const std::uint64_t local_import = partitioner.n_import_indices();
    const std::uint64_t local_gneigh = partitioner.ghost_targets().size();
    const std::uint64_t local_ineigh = partitioner.import_targets().size();

    stats.owned_dofs =
      dealii::Utilities::MPI::min_max_avg(static_cast<double>(local_owned), comm);
    stats.ghost_dofs =
      dealii::Utilities::MPI::min_max_avg(static_cast<double>(local_ghost), comm);
    stats.import_dofs =
      dealii::Utilities::MPI::min_max_avg(static_cast<double>(local_import), comm);
    stats.ghost_neighbors =
      dealii::Utilities::MPI::min_max_avg(static_cast<double>(local_gneigh), comm);
    stats.import_neighbors =
      dealii::Utilities::MPI::min_max_avg(static_cast<double>(local_ineigh), comm);

    const std::uint64_t global_ghost =
      dealii::Utilities::MPI::sum(local_ghost, comm);
    const std::uint64_t global_import =
      dealii::Utilities::MPI::sum(local_import, comm);
    AssertThrow(global_ghost == global_import,
                dealii::ExcMessage(
                  "Partitioner conservation check failed: sum(ghost) != sum(import)."));

    stats.global_comm_dofs    = global_import;
    stats.global_oneway_bytes = global_import * sizeof(Number);

    // Peer-to-peer message sizes across all non-zero ghost-target messages (SI kB)
    double        local_min_bytes = std::numeric_limits<double>::max();
    double        local_max_bytes = 0.0;
    std::uint64_t local_msg_count = 0ull;
    for (const auto &target : partitioner.ghost_targets())
      {
        const double msg_bytes =
          static_cast<double>(target.second) * static_cast<double>(sizeof(Number));
        local_min_bytes = std::min(local_min_bytes, msg_bytes);
        local_max_bytes = std::max(local_max_bytes, msg_bytes);
        ++local_msg_count;
      }

    const std::uint64_t global_msg_count =
      dealii::Utilities::MPI::sum(local_msg_count, comm);
    if (global_msg_count > 0ull)
      {
        const double global_min_bytes =
          dealii::Utilities::MPI::min(local_min_bytes, comm);
        const double global_max_bytes =
          dealii::Utilities::MPI::max(local_max_bytes, comm);
        stats.min_msg_kb = global_min_bytes / 1000.0;
        stats.max_msg_kb = global_max_bytes / 1000.0;
        stats.avg_msg_kb =
          (static_cast<double>(stats.global_oneway_bytes) /
           static_cast<double>(global_msg_count)) /
          1000.0;
      }

    return stats;
  }

  template <typename Number>
  inline void
  print_topology_report(const dealii::Utilities::MPI::Partitioner &partitioner,
                        const MPI_Comm                             comm,
                        std::ostream                              &out)
  {
    const unsigned int rank = dealii::Utilities::MPI::this_mpi_process(comm);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "  rank " << std::setw(4) << rank << " | owned=" << std::setw(9)
        << partitioner.locally_owned_size() << " ghost=" << std::setw(8)
        << partitioner.n_ghost_indices() << " import=" << std::setw(8)
        << partitioner.n_import_indices() << " | recv_from("
        << partitioner.ghost_targets().size() << "): [";
    for (std::size_t i = 0; i < partitioner.ghost_targets().size(); ++i)
      {
        const auto  &t  = partitioner.ghost_targets()[i];
        const double kb = static_cast<double>(t.second) * sizeof(Number) / 1000.0;
        if (i > 0)
          oss << ", ";
        oss << "p" << t.first << ":" << t.second << "(" << kb << "kB)";
      }
    oss << "] | send_to(" << partitioner.import_targets().size() << "): [";
    for (std::size_t i = 0; i < partitioner.import_targets().size(); ++i)
      {
        const auto  &t  = partitioner.import_targets()[i];
        const double kb = static_cast<double>(t.second) * sizeof(Number) / 1000.0;
        if (i > 0)
          oss << ", ";
        oss << "p" << t.first << ":" << t.second << "(" << kb << "kB)";
      }
    oss << "]";

    const std::vector<std::string> all_lines =
      dealii::Utilities::MPI::gather(comm, oss.str(), /*root_process=*/0u);
    if (rank == 0u)
      {
        out << "  Halo topology (per-rank ghost/import targets, SI kB = bytes/1000):\n";
        for (const auto &line : all_lines)
          out << line << "\n";
      }
  }

  inline void
  print_halox_line(std::ostream            &out,
                   const HaloTopologyStats &topo,
                   const OpTimingResult    &res)
  {
    const std::ios::fmtflags saved_flags = out.flags();
    const std::streamsize    saved_prec  = out.precision();

    const double comm_mb = static_cast<double>(res.comm_bytes) / 1e6;

    out << "PHALOX"
        << " P=" << topo.n_ranks
        << " cycle=" << topo.cycle
        << " cells=" << topo.n_cells_global
        << " dofs=" << topo.n_dofs_global
        << " dofs_per_rank=" << std::fixed << std::setprecision(1)
        << topo.dofs_per_rank
        << " op=" << res.op_name
        << " comm_bytes=" << res.comm_bytes
        << " comm_MB=" << std::fixed << std::setprecision(6) << comm_mb
        << " recv_neigh_avg=" << std::fixed << std::setprecision(2)
        << topo.ghost_neighbors.avg
        << " send_neigh_avg=" << std::fixed << std::setprecision(2)
        << topo.import_neighbors.avg
        << " min_time_s=" << std::scientific << std::setprecision(6)
        << res.min_time_s
        << " min_rank=" << res.min_rank
        << " avg_time_s=" << std::scientific << std::setprecision(6)
        << res.avg_time_s
        << " max_time_s=" << std::scientific << std::setprecision(6)
        << res.max_time_s
        << " max_rank=" << res.max_rank
        << " best_max_s=" << std::scientific << std::setprecision(6)
        << res.best_max_time_s
        << " agg_BW_GBps=" << std::fixed << std::setprecision(4)
        << res.agg_bw_gbps << "\n";

    out.flags(saved_flags);
    out.precision(saved_prec);
  }

  inline std::string
  csv_escape(const std::string &s)
  {
    if (s.find_first_of(",\"\r\n") == std::string::npos)
      return s;

    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (const char c : s)
      {
        if (c == '"')
          out.push_back('"');
        out.push_back(c);
      }
    out.push_back('"');
    return out;
  }

  class CsvWriter
  {
  public:
    CsvWriter() = default;

    void
    open(const std::string &path, const bool is_root)
    {
      if (!is_root || path.empty())
        return;

      const std::filesystem::path p(path);
      if (p.has_parent_path())
        std::filesystem::create_directories(p.parent_path());

      file.open(path, std::ios::out | std::ios::trunc);
      AssertThrow(file.is_open(),
                  dealii::ExcMessage("Failed to open CSV output file: " + path));

      file
        << "tag,source,run_index,hostname,mpi_library,kokkos_version,"
           "n_ranks,ranks_per_node,ranks_per_gpu,gpu_id,n_threads,"
           "degree,components,ghost_set,precision,memory_space,device_mpi,"
           "warmup,iters,reps,barrier_each,cycle,cells,dofs,dofs_per_rank,"
           "setup_s,owned_avg,ghost_min,ghost_avg,ghost_max,"
           "import_min,import_avg,import_max,"
           "recv_neigh_min,recv_neigh_avg,recv_neigh_max,"
           "send_neigh_min,send_neigh_avg,send_neigh_max,"
           "msg_min_kb,msg_avg_kb,msg_max_kb,comm_bytes,op,"
           "min_time_s,min_rank,avg_time_s,max_time_s,max_rank,"
           "best_max_s,agg_bw_gbps\n";
      source_label = path;
      active       = true;
    }

    void
    write_row(const BenchmarkConfig   &cfg,
              const RuntimeEnvInfo    &env,
              const HaloTopologyStats &topo,
              const OpTimingResult    &res)
    {
      if (!active)
        return;

      const char *device_mpi_str =
#ifdef DEAL_II_MPI_WITH_DEVICE_SUPPORT
        "enabled";
#else
        "disabled";
#endif

      file << std::defaultfloat << csv_escape(cfg.tag) << ","
           << csv_escape(source_label) << ",1," << csv_escape(env.hostname)
           << "," << csv_escape(env.mpi_library) << ","
           << csv_escape(env.kokkos_version) << "," << topo.n_ranks << ","
           << env.ranks_per_node << "," << env.ranks_per_gpu << ","
           << env.gpu_id << "," << dealii::MultithreadInfo::n_threads() << ","
           << cfg.degree << "," << cfg.components << ","
           << to_string(cfg.ghost_set) << "," << to_string(cfg.precision) << ","
           << to_string(cfg.memory_space) << "," << device_mpi_str << ","
           << cfg.warmup << "," << cfg.iters << "," << cfg.reps << ","
           << (cfg.barrier_each ? "true" : "false") << "," << topo.cycle << ","
           << topo.n_cells_global << "," << topo.n_dofs_global << ","
           << std::setprecision(10) << topo.dofs_per_rank << ","
           << topo.setup_s << "," << topo.owned_dofs.avg << ","
           << topo.ghost_dofs.min << "," << topo.ghost_dofs.avg << ","
           << topo.ghost_dofs.max << "," << topo.import_dofs.min << ","
           << topo.import_dofs.avg << "," << topo.import_dofs.max << ","
           << topo.ghost_neighbors.min << "," << topo.ghost_neighbors.avg << ","
           << topo.ghost_neighbors.max << "," << topo.import_neighbors.min
           << "," << topo.import_neighbors.avg << ","
           << topo.import_neighbors.max << "," << topo.min_msg_kb << ","
           << topo.avg_msg_kb << "," << topo.max_msg_kb << ","
           << res.comm_bytes << "," << res.op_name << "," << std::scientific
           << std::setprecision(9) << res.min_time_s << "," << res.min_rank
           << "," << res.avg_time_s << "," << res.max_time_s << ","
           << res.max_rank << "," << res.best_max_time_s << "," << std::fixed
           << std::setprecision(6) << res.agg_bw_gbps << "\n";
      file.flush();
    }

  private:
    std::ofstream file;
    std::string   source_label;
    bool          active = false;
  };

} // namespace Halox

#endif // halox_metrics_h
