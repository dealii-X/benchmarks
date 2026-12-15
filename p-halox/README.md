# p-halox — deal.II-based 3D FEM Halo-Exchange Microbenchmark

**p-halox** is a deal.II-based microbenchmark that isolates and measures the MPI halo-exchange duration and effective aggregate bandwidth of stock **deal.II** `LinearAlgebra::distributed::Vector` + `Utilities::MPI::Partitioner` on 3D `parallel::distributed::Triangulation` (p4est) finite-element meshes.

---

## Measured Operations

For every mesh cycle, three distinct halo-exchange operations are benchmarked after warm-up:

| Operation | deal.II Calls Timed | MPI Bytes / Iter | What It Captures |
| :--- | :--- | :--- | :--- |
| `update` | `src.update_ghost_values()` | $B_{\text{oneway}}$ | Forward halo gather: Kokkos pack kernels + fence per neighbor + `MPI_Irecv`/`MPI_Isend` + `MPI_Waitall`. |
| `compress` | `dst.compress(VectorOperation::add)` | $B_{\text{oneway}}$ | Reverse halo scatter-add: fence + `MPI_Irecv`/`MPI_Isend` + `MPI_Waitall` + Kokkos unpack-accumulate (`+=`) per neighbor + ghost tail zeroing. |
| `roundtrip` | `src.update_ghost_values()` + `dst.compress(VectorOperation::add)` + `src.zero_out_ghost_values()` | $2\,B_{\text{oneway}}$ | Full matrix-free `vmult` call sequence (note: stock `dealii::Portable::MatrixFree` pairs this sequence with `--ghost-set relevant`, whereas `p-halox` defaults to the minimal interface-only `--ghost-set active`). |

### Units & Statistics
- **Pure SI units everywhere**: `kB` $= 10^3$ B, `MB` $= 10^6$ B, `GB/s` $= 10^9$ B/s.
- One-way halo volume: $B_{\text{oneway}} = \left(\sum_r n_{\text{import}}(r)\right) \times \text{sizeof}(\text{Number}) = \left(\sum_r n_{\text{ghost}}(r)\right) \times \text{sizeof}(\text{Number})$.
- **Primary statistic**: **median-of-reps** of the per-iteration critical-path (`max` across ranks) duration (`max_time_s`), with **best-of-reps** (`best_max_s`) logged alongside in every `PHALOX` line and CSV row.
- Aggregate effective bandwidth:
  $$\text{agg\_BW\_GBps} = \frac{\text{comm\_bytes}}{\text{max\_time\_s} \times 10^9}.$$

### Ghost DoF Set (`--ghost-set`)
- `active` *(default)*: `DoFTools::extract_locally_active_dofs` — minimal interface-only halo containing only DoFs living on locally owned cells.
- `relevant`: `DoFTools::extract_locally_relevant_dofs` — all DoFs on all ghost cells (exact match to stock `dealii::Portable::MatrixFree`; roughly $(2p+1)\times$ larger halo volume in 3D).

### Runtime Caveats & Built-In Warnings
- **One GPU per MPI rank:** In `device` mode, `p-halox` inspects physical GPU PCI bus IDs across node-local ranks (`MPI_COMM_TYPE_SHARED`) and prints a prominent `WARNING` if multiple ranks share the same physical GPU (context-switching / synchronization contention will otherwise dominate device timings). Bind 1 rank per GPU (e.g. `srun --gpus-per-task=1`) for valid multi-GPU measurements.
- **GPU-aware MPI (`DEAL_II_MPI_WITH_DEVICE_SUPPORT`):** If deal.II was compiled *without* device-aware MPI, deal.II stages the **entire** local vector (owned + ghosts) between GPU and host memory on every exchange. `p-halox` prints an explicit warning in this case because timings and `agg_BW_GBps` then reflect full-vector H2D/D2H copies rather than pure halo communication.
- **Mesh cycle sweep stepping:** The cycle sweep (`cycle = 0..38`) doubles total cells each step via anisotropic subdivisions (`{1,1,1} → {2,1,1} → {2,2,1} → refine`). On 1 of every 3 steps, the cut plane parallel to the doubled axis keeps the same halo size while DoFs double; pass `--x-axis comm_kb` to `scripts/plot_halox.py` to plot directly against per-rank halo volume.

---

## Requirements

- **CMake** $\ge 3.13.4$
- **deal.II** $\ge 9.7.0$ built with `DEAL_II_WITH_MPI=ON`, `DEAL_II_WITH_P4EST=ON`, `DEAL_II_WITH_KOKKOS=ON` (`DEAL_II_MPI_WITH_DEVICE_SUPPORT=ON` required for true GPU-aware halo timings)
- **Python 3** (stdlib only for log-to-CSV extraction; `matplotlib` required only when rendering plots)

---

## Build

On CUDA / NVIDIA HPC SDK toolchains where `mpicxx` defaults to `nvc++`, export `OMPI_CXX=nvcc_wrapper` before configuring (matching your deal.II build):

```bash
export OMPI_CXX=nvcc_wrapper   # CUDA / NVHPC (use hipcc for ROCm, icpx for SYCL)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If deal.II is in a non-standard prefix, export `DEAL_II_DIR=/path/to/dealii` or pass `-Ddeal.II_DIR=/path/to/dealii`.

---

## Usage

```bash
mpirun -np <P> ./build/p-halox <degree> [min_dofs] [max_dofs] [options]
```

### Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `<degree>` / `--degree P` | *required* | Polynomial degree $p \in [1, 16]$ for `FE_Q<3>(p)` |
| `[min_dofs]` / `--min-dofs N` | `1000` | Minimum global DoFs in mesh cycle sweep (accepts e.g. `1e5`) |
| `[max_dofs]` / `--max-dofs N` | `10000000` | Maximum global DoFs in mesh cycle sweep (accepts e.g. `1e7`) |
| `--refine N` | — | Run a single global refinement level $N \in [0, 12]$ ($8^N$ cells; overrides sweep) |
| `--cycle C` | — | Run a single mesh cycle $C \in [0, 38]$ (overrides sweep) |
| `--components C` | `1` | FE components $C \in [1, 16]$ (`1` = scalar `FE_Q`, `3` = vector `FESystem(FE_Q, 3)`) |
| `--ghost-set active\|relevant` | `active` | Ghost DoF set fed to `Utilities::MPI::Partitioner` |
| `--precision fp64\|fp32` | `fp64` | Scalar type (`double` or `float`) |
| `--memory-space device\|host` | `device` | `MemorySpace::Default` (GPU/Kokkos) or `MemorySpace::Host` (CPU). Shorthand: `--device`, `--host` |
| `--warmup W` | `5` | Warm-up iterations per operation before timing |
| `--iters N` | `10` | Timed iterations per outer repetition (increase e.g. `--iters 50 --reps 5` on noisy clusters) |
| `--reps R` | `3` | Outer timing repetitions; median-of-reps is primary, best also logged |
| `--barrier-each` | `false` | Insert `fence + MPI_Barrier` before every timed iteration (barrier latency excluded from measured time) |
| `--print-topo` | `false` | Print per-rank neighbor and message-size table in SI kB (gathered to rank 0) |
| `--no-verify` | `false` | Skip pre- and post-timing exactness check (`gid % 16777213 + 1`) |
| `--tag LABEL` | — | Optional run label written to header and CSV `tag` column |
| `--csv PATH` | — | Write RFC-4180 tidy CSV summary directly from rank 0 |
| `--help`, `-h` | — | Display usage information |

### Examples

```bash
# Multi-GPU FP64 sweep at p=4 (scalar, default active interface halo)
srun --gpus-per-task=1 -n 4 ./build/p-halox 4 1e4 1e7 --iters 50 --reps 5 --tag active --csv results_p4_act.csv

# Compare against full ghost-cell halo (matching stock Portable::MatrixFree)
srun --gpus-per-task=1 -n 4 ./build/p-halox 4 1e4 1e7 --ghost-set relevant --iters 50 --reps 5 --tag relevant --csv results_p4_rel.csv

# Vector 3-component FP32 sweep on GPU
srun --gpus-per-task=1 -n 4 ./build/p-halox 4 1e4 1e7 --components 3 --precision fp32

# Host CPU run with barrier-separated latency and topology printout
mpirun -np 4 ./build/p-halox 3 --refine 3 --host --barrier-each --print-topo
```

---

## Output & Plotting

Every cycle prints:
1. Mesh & halo topology summary (`cells`, `dofs`, `setup_s`, `owned`/`ghost`/`import` min/avg/max, recv/send neighbors min/avg/max, global halo MB, per-peer message SI kB).
2. Pre- and post-timing exact correctness verification (`PASS`).
3. Three machine-parseable `PHALOX ...` key=value lines (`op=update`, `op=compress`, `op=roundtrip`).
4. The cumulative summary `ConvergenceTable` (median-of-reps max-rank duration [s], SI MB & GB/s).

Use [`scripts/plot_halox.py`](scripts/plot_halox.py) to parse raw stdout/Slurm logs or exported CSVs (automatically deduplicating overlapping log+CSV pairs) and generate `phalox_duration.<fmt>` and `phalox_bandwidth.<fmt>`:

```bash
# Extract CSV on HPC node (no matplotlib required)
python3 scripts/plot_halox.py slurm-12345.out --csv summary.csv --no-plot

# Plot median duration (us) with cross-rank [min, max] shading and dotted best overlay
python3 scripts/plot_halox.py results_p4_act.csv results_p4_rel.csv --out-dir plots --rank-band --show-best --split-ops

# Plot against actual per-rank halo volume (SI kB) instead of DoFs/rank
python3 scripts/plot_halox.py results_p4_act.csv results_p4_rel.csv --x-axis comm_kb --out-dir plots_kb --split-ops
```
