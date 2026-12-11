cmake_minimum_required(VERSION 3.13.4)

set(CEED_BP_MIN_DEGREE 1 CACHE STRING "Minimum compiled polynomial degree")
set(CEED_BP_MAX_DEGREE 8 CACHE STRING "Maximum compiled polynomial degree")
option(CEED_BP_BUILD_TESTS "Build the BP1-BP6 verification suite (verify_bp)" OFF)

find_package(deal.II 9.7.0
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
)

if(NOT ${deal.II_FOUND})
  message(FATAL_ERROR "Could not locate deal.II.")
endif()

deal_ii_initialize_cached_variables()
project(ceed_bp_unified CXX)

# Upgrade optimization flag from deal.II's default -O2 to -O3 for all targets
string(REPLACE "-O2" "-O3" DEAL_II_CXX_FLAGS_RELEASE "${DEAL_II_CXX_FLAGS_RELEASE}")

# Locate unversioned libdeal_II.so so nvcc_wrapper places it ahead of static
# libkokkoscore.a in $object_files, preventing duplicate Kokkos CUDA singleton
# instantiation and exit-time double-free (SIGABRT).
find_library(DEAL_II_UNVERSIONED_SO NAMES deal_II
  PATHS "${DEAL_II_PATH}/${DEAL_II_LIBRARY_RELDIR}" NO_DEFAULT_PATH)

function(ceed_bp_add_target target_name)
  cmake_parse_arguments(ARG "" "" "SOURCES;DEFINES" ${ARGN})
  add_executable(${target_name} ${ARG_SOURCES})
  set_target_properties(${target_name} PROPERTIES CXX_EXTENSIONS OFF)
  if(DEAL_II_UNVERSIONED_SO)
    target_link_libraries(${target_name} "${DEAL_II_UNVERSIONED_SO}")
  endif()
  deal_ii_setup_target(${target_name})
  target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  if(ARG_DEFINES)
    target_compile_definitions(${target_name} PRIVATE ${ARG_DEFINES})
  endif()
endfunction()

# 1. CEED BP1 - BP6 benchmark drivers (FP64 by default; change `Number` in src/bp*.cc for FP32)
foreach(bp IN ITEMS bp1 bp2 bp3 bp4 bp5 bp6)
  ceed_bp_add_target(${bp}
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/${bp}.cc"
    DEFINES
      CEED_BP_MIN_DEGREE=${CEED_BP_MIN_DEGREE}
      CEED_BP_MAX_DEGREE=${CEED_BP_MAX_DEGREE}
  )
endforeach()

# 2. Optional unified BP1 - BP6 verification suite (CTest, parallel compilation)
if(CEED_BP_BUILD_TESTS)
  enable_testing()
  ceed_bp_add_target(verify_bp
    SOURCES
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_bp_main.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_bp1.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_bp2.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_bp3.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_bp4.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_bp5.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_bp6.cc"
  )

  find_program(MPIEXEC NAMES mpiexec mpirun)
  if(MPIEXEC)
    add_test(NAME verify_bp COMMAND ${MPIEXEC} -np 1 $<TARGET_FILE:verify_bp>)
  else()
    add_test(NAME verify_bp COMMAND verify_bp)
  endif()
endif()
