# Simplex Kernels

This repository implements **$H^1$-conforming** 3D scalar field FEM discretizations for the **Mass** and **Laplace** operators on GPUs through the **Kokkos** portability layer. Tetrahedral elements are used and evaluated in a matrix-free formulation.

## Key Implementations

The repository provides high-performance implementations for the scalar **Mass** and **Laplace** operators:

1. **Serial Reference Kernels** — CPU reference implementations
2. **Kokkos Parallel Kernels** — GPU team-based implementations using shared-memory scratch space and register blocking

These kernels evaluate the weak forms for a scalar field `u`:

- **Mass:** `m(u, v) = ∫ u v dΩ`
- **Laplace:** `a(u, v) = ∫ ∇v · ∇u dΩ`

## Software Dependencies

- [Kokkos](https://github.com/kokkos/kokkos)

## Building the Project

### Kokkos with CUDA backend

```bash
mkdir build && cd build
cmake .. -DKokkos_DIR=<KokkosConfig_cmake_dir> -DCMAKE_CXX_COMPILER=nvcc_wrapper
make -j
```

### Kokkos with HIP backend

```bash
mkdir build && cd build
cmake .. -DKokkos_DIR=<KokkosConfig_cmake_dir> -DCMAKE_CXX_COMPILER=hipcc
make -j
```

### Kokkos with SYCL backend

```bash
source /opt/intel/oneapi/setvars.sh
mkdir build && cd build
cmake .. -DKokkos_DIR=<KokkosConfig_cmake_dir> -DCMAKE_CXX_COMPILER=icpx
make -j
```