# CEED BP1–BP6 (deal.II + Kokkos)

High-order matrix-free GPU implementations of all six **CEED Bake-Off Problems (BP1–BP6)** built on stock **deal.II** distributed linear algebra and **Kokkos**, stock `dealii::LinearAlgebra::distributed::Vector` 3-color MPI overlap, `dealii::VectorTools::create_right_hand_side` and `dealii::SolverCG` solves support for polynomial degrees $p = 1\dots8$.

> **Beginner Architecture Guide:** Open [`docs/ceed_bp_guide.html`](docs/ceed_bp_guide.html) in any browser for a self-contained visual & step-by-step walkthrough of the class hierarchy, execution flow, operator evaluations (`BK1`–`BK6`), stock deal.II MPI ghost communication, and how to extend the operators to multigrid.

---

## Implemented Benchmarks

| Executable | Problem | FE Space | 1D Quadrature | Boundary Conditions | Kernel |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `bp1` | 3D Scalar Mass | `FE_Q<3>(p)` | `QGauss(p + 2)` | Natural (Homog. Neumann) | `BK1` |
| `bp2` | 3D Vector Mass (3 comp) | `FESystem(FE_Q<3>(p), 3)` | `QGauss(p + 2)` | Natural (Homog. Neumann) | `BK2` |
| `bp3` | 3D Scalar Poisson | `FE_Q<3>(p)` | `QGauss(p + 2)` | Homogeneous Dirichlet ($u=0$) | `BK3` |
| `bp4` | 3D Vector Poisson (3 comp) | `FESystem(FE_Q<3>(p), 3)` | `QGauss(p + 2)` | Homogeneous Dirichlet ($u=0$) | `BK4` |
| `bp5` | 3D Scalar Collocated GLL Poisson | `FE_Q<3>(p)` | `QGaussLobatto(p + 1)` | Homogeneous Dirichlet ($u=0$) | `BK5` |
| `bp6` | 3D Vector Collocated GLL Poisson | `FESystem(FE_Q<3>(p), 3)` | `QGaussLobatto(p + 1)` | Homogeneous Dirichlet ($u=0$) | `BK6` |

---

## Requirements & deal.II Dependencies

- **CMake** $\ge$ 3.13.4
- **C++20 compiler** + GPU toolchain (**CUDA**, **ROCm / HIP**, or **Intel SYCL / OpenMP** via Kokkos)
- **MPI** (OpenMPI / MPICH; GPU-aware MPI with `DEAL_II_MPI_WITH_DEVICE_SUPPORT=ON` recommended for multi-GPU runs)
- **p4est** (required for `dealii::parallel::distributed::Triangulation<3>`)
- **Kokkos** built with your target GPU backend
- **deal.II** $\ge$ 9.7.0 (tested with `9.9.0-pre`) built with:
  - `DEAL_II_WITH_MPI=ON`
  - `DEAL_II_WITH_P4EST=ON`
  - `DEAL_II_WITH_KOKKOS=ON`

> **Tip:** If deal.II is installed in a non-standard prefix, export `DEAL_II_DIR=/path/to/dealii` or pass `-Ddeal.II_DIR=/path/to/dealii` to CMake.

---



## Build

By default, CMake builds the six benchmark executables (`bp1`–`bp6`) in parallel:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
```

Enable `-DCEED_BP_BUILD_TESTS=ON` to compile verify_bp (off by default)

---

## Usage

All six benchmark drivers share the same CLI:

```bash
./build/bp<1..6> <degree> [min_dofs] [max_dofs] [options]
```

### Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--overlap` / `--no-overlap` | auto (`ON` if ranks > 1) | Toggle stock deal.II 3-color interior/boundary MPI overlap |
| `--cg-runs N` | `2` | Number of timed CG solve repetitions per cycle |
| `--mv-runs N` | `2` | Number of outer matvec timing loops per cycle |
| `--help` | — | Display usage information |


### Examples

```bash
# FP64 run on BP3 at degree p=4, sweeping 100K to 10M DoFs
mpirun -np 1 ./build/bp3 4 100000 10000000

# Quick sweep across all benchmarks (single MPI rank)
for bp in bp1 bp2 bp3 bp4 bp5 bp6; do
  mpirun -np 1 ./build/$bp 3 1000 50000 --cg-runs 1 --mv-runs 1
done

```

---

## Plotting

[`scripts/plot_bp.py`](scripts/plot_bp.py) parses raw `bp1`–`bp6` stdout to generate per-BP throughput PDF plots and optional CSV summaries.

```bash
python3 scripts/plot_bp.py --help
```

