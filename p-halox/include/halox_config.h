#ifndef halox_config_h
#define halox_config_h

#include <deal.II/base/numbers.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace Halox
{
  enum class GhostSetMode
  {
    Relevant,
    Active
  };

  enum class PrecisionMode
  {
    FP64,
    FP32
  };

  enum class MemorySpaceMode
  {
    Device,
    Host
  };

  enum class MeshScheduleMode
  {
    CycleSweep,
    SingleRefine,
    SingleCycle
  };

  inline const char *
  to_string(const GhostSetMode mode)
  {
    return (mode == GhostSetMode::Relevant) ? "relevant" : "active";
  }

  inline const char *
  to_string(const PrecisionMode mode)
  {
    return (mode == PrecisionMode::FP64) ? "fp64" : "fp32";
  }

  inline const char *
  to_string(const MemorySpaceMode mode)
  {
    return (mode == MemorySpaceMode::Device) ? "device" : "host";
  }

  struct BenchmarkConfig
  {
    static constexpr unsigned int max_cycle      = 38u;
    static constexpr unsigned int max_degree     = 16u;
    static constexpr unsigned int max_components = 16u;
    static constexpr unsigned int max_refine     = 12u;

    // Mesh & FE settings (3D)
    unsigned int     degree       = dealii::numbers::invalid_unsigned_int;
    unsigned int     components   = 1u;
    GhostSetMode     ghost_set    = GhostSetMode::Active;
    MeshScheduleMode schedule     = MeshScheduleMode::CycleSweep;
    std::uint64_t    min_dofs     = 1000ull;
    std::uint64_t    max_dofs     = 10000000ull;
    unsigned int     refine_level = 0u;
    unsigned int     single_cycle = 0u;

    // Execution & scalar type
    PrecisionMode   precision    = PrecisionMode::FP64;
    MemorySpaceMode memory_space = MemorySpaceMode::Device;

    // Timing & diagnostics
    unsigned int warmup       = 5u;
    unsigned int iters        = 10u;
    unsigned int reps         = 3u;
    bool         barrier_each = false;
    bool         print_topo   = false;
    bool         verify       = true;
    std::string  tag;
    std::string  csv_path;
  };

  namespace detail
  {
    inline std::string
    to_lower(std::string s)
    {
      std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
      return s;
    }

    /**
     * Parses a non-negative integer, optionally given in scientific notation
     * such as "1e6" or "1.5e7". Rejects negative, NaN/Inf, fractional-non-int,
     * and trailing-garbage strings.
     */
    inline std::uint64_t
    parse_u64(const std::string &raw, const char *name, const bool allow_zero)
    {
      if (raw.empty() || raw[0] == '-' || raw[0] == '+')
        throw std::invalid_argument(std::string("Invalid value for ") + name +
                                    ": '" + raw + "'");

      const bool has_sci_or_dot =
        (raw.find_first_of(".eE") != std::string::npos);
      std::uint64_t val = 0;

      if (!has_sci_or_dot)
        {
          std::size_t pos = 0;
          try
            {
              val = std::stoull(raw, &pos, 10);
            }
          catch (const std::exception &)
            {
              throw std::invalid_argument(std::string("Invalid integer for ") +
                                          name + ": '" + raw + "'");
            }
          if (pos != raw.size())
            throw std::invalid_argument(std::string("Invalid integer for ") +
                                        name + ": '" + raw + "'");
        }
      else
        {
          std::size_t pos = 0;
          double      d   = 0.0;
          try
            {
              d = std::stod(raw, &pos);
            }
          catch (const std::exception &)
            {
              throw std::invalid_argument(
                std::string("Invalid numeric value for ") + name + ": '" + raw +
                "'");
            }
          if (pos != raw.size() || !std::isfinite(d) || d < 0.0 ||
              d > static_cast<double>(std::numeric_limits<std::uint64_t>::max()))
            throw std::invalid_argument(
              std::string("Invalid numeric value for ") + name + ": '" + raw +
              "'");
          const double rounded = std::round(d);
          if (std::abs(d - rounded) > 1e-9 * std::max(1.0, std::abs(d)))
            throw std::invalid_argument(std::string("Non-integer value for ") +
                                        name + ": '" + raw + "'");
          val = static_cast<std::uint64_t>(rounded);
        }

      if (!allow_zero && val == 0ull)
        throw std::invalid_argument(std::string("Value for ") + name +
                                    " must be >= 1.");
      return val;
    }

    inline unsigned int
    parse_u32(const std::string &raw, const char *name, const bool allow_zero)
    {
      const std::uint64_t v = parse_u64(raw, name, allow_zero);
      if (v > static_cast<std::uint64_t>(std::numeric_limits<unsigned int>::max()))
        throw std::invalid_argument(std::string("Value out of range for ") +
                                    name + ": '" + raw + "'");
      return static_cast<unsigned int>(v);
    }
  } // namespace detail

  inline void
  print_usage(std::ostream &out)
  {
    out
      << "p-halox — deal.II-based 3D FEM Halo-Exchange Microbenchmark\n\n"
      << "Usage:\n"
      << "  ./p-halox <degree> [min_dofs] [max_dofs] [options]\n"
      << "  ./p-halox --degree <p> [options]\n\n"
      << "Positional arguments (optional if supplied via flags):\n"
      << "  degree                    Polynomial degree p in [1, "
      << BenchmarkConfig::max_degree << "] for FE_Q<3>(p)\n"
      << "  min_dofs                  Min global DoFs in mesh cycle sweep (default: 1000)\n"
      << "  max_dofs                  Max global DoFs in mesh cycle sweep (default: 10000000)\n\n"
      << "Mesh & FE options:\n"
      << "  --degree P                Polynomial degree p in [1, "
      << BenchmarkConfig::max_degree << "]\n"
      << "  --min-dofs N              Min global DoFs in cycle sweep (supports e.g. 1e6)\n"
      << "  --max-dofs N              Max global DoFs in cycle sweep (supports e.g. 1e7)\n"
      << "  --refine N                Run a single mesh at global refinement N in [0, "
      << BenchmarkConfig::max_refine << "] (8^N cells)\n"
      << "  --cycle C                 Run a single mesh cycle C in [0, "
      << BenchmarkConfig::max_cycle << "]\n"
      << "  --components C            FE components in [1, "
      << BenchmarkConfig::max_components
      << "]: 1=FE_Q, >1=FESystem(FE_Q, C) (default: 1)\n"
      << "  --ghost-set active|relevant\n"
      << "                            Ghost DoF set for Utilities::MPI::Partitioner\n"
      << "                              active:   interface DoFs on owned cells only (default)\n"
      << "                              relevant: all DoFs on ghost cells (Portable::MatrixFree)\n\n"
      << "Execution & precision options:\n"
      << "  --precision fp64|fp32     Scalar type: double (fp64) or float (fp32) (default: fp64)\n"
      << "  --memory-space device|host\n"
      << "                            Vector memory space: MemorySpace::Default or Host (default: device)\n"
      << "  --device / --host         Shorthand for --memory-space device / host\n\n"
      << "Timing & diagnostics options:\n"
      << "  --warmup W                Warm-up iterations per operation (default: 5)\n"
      << "  --iters N                 Timed iterations per repetition (default: 10)\n"
      << "  --reps R                  Outer repetitions; median-of-reps is primary, best also logged (default: 3)\n"
      << "  --barrier-each            Barrier + fence before every timed iteration (excluded from timer)\n"
      << "  --print-topo              Print per-rank neighbor & message-size topology table (SI kB)\n"
      << "  --no-verify               Skip pre- and post-timing correctness verification\n"
      << "  --tag LABEL               Optional run tag written to CSV and header\n"
      << "  --csv PATH                Write tidy CSV summary directly from rank 0 (SI kB/MB/GB/s)\n"
      << "  --help, -h                Show this help message\n";
  }

  inline bool
  parse_cli(int argc, char *argv[], BenchmarkConfig &cfg, std::string &err)
  {
    std::vector<std::string> positional;
    bool                     has_degree_flag   = false;
    bool                     has_min_dofs_flag = false;
    bool                     has_max_dofs_flag = false;
    bool                     has_refine_flag   = false;
    bool                     has_cycle_flag    = false;

    auto require_value = [&](int &i, const std::string &flag) -> std::string {
      if (i + 1 >= argc)
        throw std::invalid_argument("Missing value after " + flag + ".");
      return std::string(argv[++i]);
    };

    try
      {
        for (int i = 1; i < argc; ++i)
          {
            const std::string arg(argv[i]);
            if (arg == "--help" || arg == "-h")
              {
                err = "help";
                return false;
              }
            else if (arg == "--degree")
              {
                cfg.degree      = detail::parse_u32(require_value(i, arg),
                                               "degree",
                                               /*allow_zero=*/false);
                has_degree_flag = true;
              }
            else if (arg == "--min-dofs")
              {
                cfg.min_dofs      = detail::parse_u64(require_value(i, arg),
                                                 "min-dofs",
                                                 /*allow_zero=*/false);
                has_min_dofs_flag = true;
              }
            else if (arg == "--max-dofs")
              {
                cfg.max_dofs      = detail::parse_u64(require_value(i, arg),
                                                 "max-dofs",
                                                 /*allow_zero=*/false);
                has_max_dofs_flag = true;
              }
            else if (arg == "--refine")
              {
                cfg.refine_level = detail::parse_u32(require_value(i, arg),
                                                     "refine",
                                                     /*allow_zero=*/true);
                has_refine_flag  = true;
              }
            else if (arg == "--cycle")
              {
                cfg.single_cycle = detail::parse_u32(require_value(i, arg),
                                                     "cycle",
                                                     /*allow_zero=*/true);
                has_cycle_flag   = true;
              }
            else if (arg == "--components")
              {
                cfg.components = detail::parse_u32(require_value(i, arg),
                                                   "components",
                                                   /*allow_zero=*/false);
              }
            else if (arg == "--ghost-set")
              {
                const std::string v = detail::to_lower(require_value(i, arg));
                if (v == "active")
                  cfg.ghost_set = GhostSetMode::Active;
                else if (v == "relevant")
                  cfg.ghost_set = GhostSetMode::Relevant;
                else
                  throw std::invalid_argument(
                    "Invalid --ghost-set value '" + v +
                    "' (expected 'active' or 'relevant').");
              }
            else if (arg == "--precision")
              {
                const std::string v = detail::to_lower(require_value(i, arg));
                if (v == "fp64" || v == "double")
                  cfg.precision = PrecisionMode::FP64;
                else if (v == "fp32" || v == "float")
                  cfg.precision = PrecisionMode::FP32;
                else
                  throw std::invalid_argument(
                    "Invalid --precision value '" + v +
                    "' (expected 'fp64' or 'fp32').");
              }
            else if (arg == "--memory-space")
              {
                const std::string v = detail::to_lower(require_value(i, arg));
                if (v == "device" || v == "gpu" || v == "default")
                  cfg.memory_space = MemorySpaceMode::Device;
                else if (v == "host" || v == "cpu")
                  cfg.memory_space = MemorySpaceMode::Host;
                else
                  throw std::invalid_argument(
                    "Invalid --memory-space value '" + v +
                    "' (expected 'device' or 'host').");
              }
            else if (arg == "--device")
              {
                cfg.memory_space = MemorySpaceMode::Device;
              }
            else if (arg == "--host")
              {
                cfg.memory_space = MemorySpaceMode::Host;
              }
            else if (arg == "--warmup")
              {
                cfg.warmup = detail::parse_u32(require_value(i, arg),
                                               "warmup",
                                               /*allow_zero=*/true);
              }
            else if (arg == "--iters")
              {
                cfg.iters = detail::parse_u32(require_value(i, arg),
                                              "iters",
                                              /*allow_zero=*/false);
              }
            else if (arg == "--reps")
              {
                cfg.reps = detail::parse_u32(require_value(i, arg),
                                             "reps",
                                             /*allow_zero=*/false);
              }
            else if (arg == "--barrier-each")
              {
                cfg.barrier_each = true;
              }
            else if (arg == "--print-topo")
              {
                cfg.print_topo = true;
              }
            else if (arg == "--no-verify")
              {
                cfg.verify = false;
              }
            else if (arg == "--tag")
              {
                cfg.tag = require_value(i, arg);
              }
            else if (arg == "--csv")
              {
                cfg.csv_path = require_value(i, arg);
                if (cfg.csv_path.empty())
                  throw std::invalid_argument("--csv path cannot be empty.");
              }
            else if (!arg.empty() && arg[0] == '-')
              {
                throw std::invalid_argument("Unknown option: " + arg);
              }
            else
              {
                positional.push_back(arg);
              }
          }

        if (positional.size() > 3)
          throw std::invalid_argument(
            "Too many positional arguments (expected at most <degree> [min_dofs] [max_dofs]).");

        if (positional.size() >= 1)
          {
            if (has_degree_flag)
              throw std::invalid_argument(
                "Degree specified both positionally and via --degree.");
            cfg.degree =
              detail::parse_u32(positional[0], "degree", /*allow_zero=*/false);
          }
        if (positional.size() >= 2)
          {
            if (has_min_dofs_flag)
              throw std::invalid_argument(
                "min_dofs specified both positionally and via --min-dofs.");
            cfg.min_dofs = detail::parse_u64(positional[1],
                                             "min_dofs",
                                             /*allow_zero=*/false);
          }
        if (positional.size() >= 3)
          {
            if (has_max_dofs_flag)
              throw std::invalid_argument(
                "max_dofs specified both positionally and via --max-dofs.");
            cfg.max_dofs = detail::parse_u64(positional[2],
                                             "max_dofs",
                                             /*allow_zero=*/false);
          }

        if (cfg.degree == dealii::numbers::invalid_unsigned_int)
          throw std::invalid_argument(
            "Missing required polynomial degree (<degree> or --degree P).");

        if (cfg.degree > BenchmarkConfig::max_degree)
          throw std::invalid_argument(
            "Requested degree " + std::to_string(cfg.degree) +
            " exceeds maximum supported degree (" +
            std::to_string(BenchmarkConfig::max_degree) + ").");

        if (cfg.components > BenchmarkConfig::max_components)
          throw std::invalid_argument(
            "Requested --components " + std::to_string(cfg.components) +
            " exceeds maximum supported components (" +
            std::to_string(BenchmarkConfig::max_components) + ").");

        if (has_refine_flag && has_cycle_flag)
          throw std::invalid_argument(
            "Options --refine and --cycle are mutually exclusive.");

        if (has_refine_flag)
          {
            if (cfg.refine_level > BenchmarkConfig::max_refine)
              throw std::invalid_argument(
                "Requested --refine " + std::to_string(cfg.refine_level) +
                " exceeds maximum refinement level (" +
                std::to_string(BenchmarkConfig::max_refine) + ").");
            cfg.schedule = MeshScheduleMode::SingleRefine;
          }
        else if (has_cycle_flag)
          {
            if (cfg.single_cycle > BenchmarkConfig::max_cycle)
              throw std::invalid_argument(
                "Requested --cycle " + std::to_string(cfg.single_cycle) +
                " exceeds maximum cycle (" +
                std::to_string(BenchmarkConfig::max_cycle) + ").");
            cfg.schedule = MeshScheduleMode::SingleCycle;
          }
        else
          {
            cfg.schedule = MeshScheduleMode::CycleSweep;
            if (cfg.min_dofs > cfg.max_dofs)
              throw std::invalid_argument("min_dofs cannot exceed max_dofs.");
          }
      }
    catch (const std::exception &e)
      {
        err = e.what();
        return false;
      }

    return true;
  }

} // namespace Halox

#endif // halox_config_h
