#ifndef ceed_bp_kokkos_types_h
#define ceed_bp_kokkos_types_h

#include <deal.II/base/config.h>
#include <deal.II/base/memory_space.h>

#include <Kokkos_Core.hpp>

namespace CeedBP
{
  using namespace dealii;

  using ExecutionSpace =
    typename dealii::MemorySpace::Default::kokkos_space::execution_space;
  using DeviceMemSpace = typename dealii::MemorySpace::Default::kokkos_space;

  template <typename Number>
  using DeviceView = Kokkos::View<Number *, DeviceMemSpace>;

  template <typename Number>
  using ConstDeviceView = Kokkos::View<const Number *, DeviceMemSpace>;

  template <typename Number>
  using RandomAccessDeviceView =
    Kokkos::View<const Number *,
                 DeviceMemSpace,
                 Kokkos::MemoryTraits<Kokkos::RandomAccess>>;

  template <typename Number>
  using SharedView = Kokkos::View<Number *,
                                  ExecutionSpace::scratch_memory_space,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using ConstDoFIndicesView =
    Kokkos::View<const unsigned int **, DeviceMemSpace>;

} // namespace CeedBP

#endif // ceed_bp_kokkos_types_h
