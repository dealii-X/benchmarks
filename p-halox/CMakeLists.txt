cmake_minimum_required(VERSION 3.13.4)

find_package(deal.II 9.7.0
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
)

if(NOT ${deal.II_FOUND})
  message(FATAL_ERROR "Could not locate deal.II (>= 9.7.0). Set DEAL_II_DIR or -Ddeal.II_DIR=/path/to/dealii.")
endif()

if(NOT DEAL_II_WITH_MPI)
  message(FATAL_ERROR "p-halox requires deal.II built with DEAL_II_WITH_MPI=ON.")
endif()
if(NOT DEAL_II_WITH_P4EST)
  message(FATAL_ERROR "p-halox requires deal.II built with DEAL_II_WITH_P4EST=ON.")
endif()
if(NOT DEAL_II_WITH_KOKKOS)
  message(FATAL_ERROR "p-halox requires deal.II built with DEAL_II_WITH_KOKKOS=ON.")
endif()

deal_ii_initialize_cached_variables()
project(p_halox CXX)

# Upgrade optimization flag from deal.II's default -O2 to -O3 for Release builds
# (optimizes header-instantiated Partitioner/Vector packing kernels in main.cc.o)
string(REPLACE "-O2" "-O3" DEAL_II_CXX_FLAGS_RELEASE "${DEAL_II_CXX_FLAGS_RELEASE}")

add_executable(p-halox
  "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cc"
)
set_target_properties(p-halox PROPERTIES CXX_EXTENSIONS OFF)

# Only needed for Release builds against static libkokkoscore.a under nvcc_wrapper,
# where placing unversioned libdeal_II.so ahead of libkokkoscore.a prevents duplicate
# Kokkos CUDA singleton instantiation. Avoid in Debug builds or shared-Kokkos installs.
if(CMAKE_BUILD_TYPE STREQUAL "Release" AND DEAL_II_LIBRARIES MATCHES "libkokkoscore\\.a")
  find_library(DEAL_II_UNVERSIONED_SO NAMES deal_II
    PATHS "${DEAL_II_PATH}/${DEAL_II_LIBRARY_RELDIR}" NO_DEFAULT_PATH)
  if(DEAL_II_UNVERSIONED_SO)
    target_link_libraries(p-halox "${DEAL_II_UNVERSIONED_SO}")
  endif()
endif()

deal_ii_setup_target(p-halox)
target_include_directories(p-halox PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
