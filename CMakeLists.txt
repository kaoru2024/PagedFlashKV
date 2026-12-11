# PagedFlashKV — Phase 1 (host MVP) + Phase 2 (CUDA, opt-in) build.
#
# Presets (see CMakePresets.json):
#   release  : benchmarks, test hooks compiled out, -O3 -DNDEBUG
#   debug    : assertions + test hooks
#   asan     : ASan + UBSan, test hooks on   (sanitizers are mandatory)
#   tsan     : TSan, test hooks on           (races are the point of this project)
#
# Design notes and trade-offs are kept out of this file on purpose.
cmake_minimum_required(VERSION 3.21)
project(PagedFlashKV VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

option(PFKV_ENABLE_CUDA       "Build the Phase 2 CUDA lookahead scheduler"   OFF)
option(PFKV_ENABLE_TENSORRT   "Build the Phase 3 TensorRT vision-feature cache" OFF)
option(PFKV_BUILD_TESTS       "Build the GoogleTest suites"                  ON)
option(PFKV_BUILD_BENCHMARKS  "Build the benchmark executables"              ON)
option(PFKV_ENABLE_TEST_HOOKS "Compile deterministic instrumentation hooks"  OFF)
option(PFKV_WERROR            "Treat compiler warnings as errors"            ON)
option(PFKV_FETCH_GTEST       "Fetch GoogleTest when not vendored"           ON)
set(PFKV_GTEST_URL "https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz"
    CACHE STRING "GoogleTest archive; point at a file:// path for offline or rate-limited builds")
set(PFKV_GTEST_SHA256 "8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7"
    CACHE STRING "SHA256 of PFKV_GTEST_URL")
option(PFKV_ALLOW_NON_POSIX   "Compile host-side logic off-POSIX (never benchmarks)" OFF)

find_package(Threads REQUIRED)

# io_uring is optional: when liburing is present the backend is compiled in and
# selectable, otherwise it opens with Errc::unsupported and says why.
option(PFKV_WITH_IO_URING "Build the io_uring backend (requires liburing)" ON)
if(PFKV_WITH_IO_URING)
  find_library(PFKV_LIBURING uring)
endif()
if(PFKV_WITH_IO_URING AND PFKV_LIBURING)
  message(STATUS "liburing found: io_uring backend enabled")
  add_compile_definitions(PFKV_HAVE_IO_URING=1)
else()
  message(STATUS "liburing not found: io_uring backend reports unsupported")
  add_compile_definitions(PFKV_HAVE_IO_URING=0)
endif()

# CUDA is enabled at the top level (never inside another conditional): CMake
# documents that enabling a language under a condition that later changes leaves
# the build tree in a broken state.
if(PFKV_ENABLE_CUDA)
  # CMake only learned the CUDA C++20 dialect in 3.24; on 3.22 the generator
  # fails with "requires the language dialect CUDA20", which is a worse error
  # than this one.
  if(CMAKE_VERSION VERSION_LESS "3.24")
    message(FATAL_ERROR
      "PFKV_ENABLE_CUDA requires CMake >= 3.24 for the CUDA C++20 dialect (found ${CMAKE_VERSION}). "
      "The host-only build works on 3.21+; install a newer CMake or leave CUDA off.")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
endif()

# The determinism hooks are how the race suites observe the pool's internals; a
# test build without them would silently skip the invariant checks, so they are
# forced on whenever tests are part of the build. Headline benchmarks use the
# 'bench' preset, which turns both off.
if(PFKV_BUILD_TESTS AND NOT PFKV_ENABLE_TEST_HOOKS)
  message(STATUS "PFKV_BUILD_TESTS=ON: forcing PFKV_ENABLE_TEST_HOOKS=ON")
  set(PFKV_ENABLE_TEST_HOOKS ON CACHE BOOL "Compile deterministic instrumentation hooks" FORCE)
endif()

# ---------------------------------------------------------------------------
# Core library. POSIX is a hard requirement (O_DIRECT, posix_memalign, pread).
# Rather than pretending to be portable we fail with a clear message: a Windows
# build of this project would measure a different system.
# ---------------------------------------------------------------------------
if(WIN32 AND NOT PFKV_ALLOW_NON_POSIX)
  message(FATAL_ERROR
    "PagedFlashKV targets native Linux (WSL2 for development). Building on Windows would "
    "measure a different I/O stack; use scripts/wsl_run.ps1, or pass "
    "-DPFKV_ALLOW_NON_POSIX=ON to compile the host-side logic only.")
endif()

set(PFKV_CORE_SOURCES
  src/types.cpp
  src/memory.cpp
  src/xxhash64.cpp
  src/manifest.cpp
  src/backend_probe.cpp
  src/thread_pool_backend.cpp
  src/io_uring_backend.cpp
  src/block_pool.cpp
  src/replay.cpp
  src/timing.cpp
)

add_library(pfkv_core STATIC ${PFKV_CORE_SOURCES})
add_library(PagedFlashKV::Core ALIAS pfkv_core)
target_include_directories(pfkv_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pfkv_core PUBLIC Threads::Threads)
if(PFKV_LIBURING)
  target_link_libraries(pfkv_core PUBLIC ${PFKV_LIBURING})
endif()
target_compile_definitions(pfkv_core PUBLIC
  PFKV_ENABLE_TEST_HOOKS=$<BOOL:${PFKV_ENABLE_TEST_HOOKS}>
  PFKV_ENABLE_CUDA=$<BOOL:${PFKV_ENABLE_CUDA}>)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(pfkv_core PRIVATE
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast
    -Wcast-align -Wunused -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough)
  if(PFKV_WERROR)
    target_compile_options(pfkv_core PRIVATE -Werror)
  endif()
endif()

# ---------------------------------------------------------------------------
# Tools: the offline ingest tool that pre-fills the store before any benchmark.
# ---------------------------------------------------------------------------
add_executable(pfkv_ingest tools/pfkv_ingest.cpp)
target_link_libraries(pfkv_ingest PRIVATE PagedFlashKV::Core)
target_compile_definitions(pfkv_ingest PRIVATE PFKV_VERSION="${PROJECT_VERSION}")

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(PFKV_BUILD_BENCHMARKS)
  add_executable(pfkv_bench_storage benchmarks/exp1_storage_microbench.cpp)
  target_link_libraries(pfkv_bench_storage PRIVATE PagedFlashKV::Core)
  add_executable(pfkv_bench_checksum benchmarks/exp0_checksum_cost.cpp)
  target_link_libraries(pfkv_bench_checksum PRIVATE PagedFlashKV::Core)
  add_executable(pfkv_bench_trace benchmarks/exp4_trace_replay.cpp)
  target_link_libraries(pfkv_bench_trace PRIVATE PagedFlashKV::Core)
  add_executable(pfkv_bench_uring benchmarks/exp9_uring_vs_pread.cpp)
  target_link_libraries(pfkv_bench_uring PRIVATE PagedFlashKV::Core)
endif()

# ---------------------------------------------------------------------------
# Phase 2 (CUDA) — compiled only on request; the interface header is frozen now
# so Phase 2 cannot silently reshape Phase 1's API.
# ---------------------------------------------------------------------------
if(PFKV_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(pfkv_cuda STATIC src/lookahead_scheduler.cu)
  target_include_directories(pfkv_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # PFKV_ENABLE_CUDA is already defined (PUBLIC) by pfkv_core from the option;
  # redefining it here would give the same macro two values in one TU.
  target_link_libraries(pfkv_cuda PUBLIC PagedFlashKV::Core CUDA::cudart CUDA::cublas)

  # Guarded on the sources existing: the CUDA benchmarks are Phase 2 additions and
  # a configure must never fail because one of them has not landed yet.
  if(PFKV_BUILD_BENCHMARKS)
    foreach(bench exp2_paths_comparison exp3_lookahead_overlap)
      if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/${bench}.cpp)
        add_executable(pfkv_bench_${bench} benchmarks/${bench}.cpp)
        target_link_libraries(pfkv_bench_${bench} PRIVATE pfkv_cuda)
      else()
        message(STATUS "benchmark ${bench}.cpp not present yet - target skipped")
      endif()
    endforeach()
  endif()
endif()

# ---------------------------------------------------------------------------
# Phase 3 (TensorRT vision-feature cache) — optional and isolated: it shares the
# error/Result discipline but none of the KV pool's data structures.
# ---------------------------------------------------------------------------
if(PFKV_ENABLE_TENSORRT)
  find_path(PFKV_TRT_INCLUDE NvInfer.h PATHS /usr/include/x86_64-linux-gnu /usr/include)
  find_path(PFKV_ONNX_INCLUDE NvOnnxParser.h PATHS /usr/include/x86_64-linux-gnu /usr/include)
  find_library(PFKV_TRT_LIB nvinfer)
  find_library(PFKV_TRT_PLUGIN_LIB nvinfer_plugin)
  find_library(PFKV_ONNX_LIB nvonnxparser)
  if(NOT PFKV_TRT_INCLUDE OR NOT PFKV_ONNX_INCLUDE OR NOT PFKV_TRT_LIB OR NOT PFKV_ONNX_LIB)
    message(FATAL_ERROR "PFKV_ENABLE_TENSORRT=ON but TensorRT headers/libs were not found")
  endif()
  enable_language(CUDA)  # for CUDA::cudart only; harmless if already enabled
  add_library(pfkv_vision STATIC src/trt_vision_cache.cpp)
  add_library(PagedFlashKV::Vision ALIAS pfkv_vision)
  target_include_directories(pfkv_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                 ${PFKV_TRT_INCLUDE} ${PFKV_ONNX_INCLUDE})
  target_compile_definitions(pfkv_vision PUBLIC PFKV_ENABLE_TENSORRT=1)
  target_link_libraries(pfkv_vision PUBLIC PagedFlashKV::Core ${PFKV_TRT_LIB} ${PFKV_TRT_PLUGIN_LIB}
                                            ${PFKV_ONNX_LIB} ${CMAKE_DL_LIBS})
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(pfkv_vision PUBLIC CUDA::cudart)
  if(PFKV_BUILD_BENCHMARKS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/exp5_vision_cache.cpp)
    add_executable(pfkv_bench_vision benchmarks/exp5_vision_cache.cpp)
    target_link_libraries(pfkv_bench_vision PRIVATE pfkv_vision)
  endif()
  if(PFKV_BUILD_BENCHMARKS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/exp8_vision_blockpool.cpp)
    add_executable(pfkv_bench_vision_blocks benchmarks/exp8_vision_blockpool.cpp)
    target_link_libraries(pfkv_bench_vision_blocks PRIVATE pfkv_vision)
  endif()
endif()

# ---------------------------------------------------------------------------
# Tests (GoogleTest). A vendored directory wins over the network fetch so CI can
# run offline; the pinned archive hash keeps the fetch reproducible.
# ---------------------------------------------------------------------------
if(PFKV_BUILD_TESTS)
  enable_testing()

  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/googletest/CMakeLists.txt)
    add_subdirectory(third_party/googletest EXCLUDE_FROM_ALL)
  elseif(PFKV_FETCH_GTEST)
    include(FetchContent)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    # One source download shared by every preset: the sanitizer builds must not
    # re-download 800 KiB over a link that already proved flaky.
    set(FETCHCONTENT_BASE_DIR "${CMAKE_SOURCE_DIR}/build/_fetch" CACHE PATH "shared FetchContent cache")
    # DOWNLOAD_EXTRACT_TIMESTAMP only exists from CMake 3.24 (policy CMP0135);
    # Ubuntu 22.04 ships 3.22, so pass it only when it is understood.
    set(PFKV_EXTRACT_TS "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
      set(PFKV_EXTRACT_TS DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    endif()
    FetchContent_Declare(googletest
      URL      ${PFKV_GTEST_URL}
      URL_HASH SHA256=${PFKV_GTEST_SHA256}
      ${PFKV_EXTRACT_TS})
    FetchContent_MakeAvailable(googletest)
  else()
    message(FATAL_ERROR "Tests requested but GoogleTest is unavailable (set PFKV_FETCH_GTEST=ON)")
  endif()

  # Shared fixtures/utilities for the suites (fault-injection backend, latches).
  add_library(pfkv_test_support STATIC tests/support/test_support.cpp)
  target_include_directories(pfkv_test_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(pfkv_test_support PUBLIC PagedFlashKV::Core GTest::gmock GTest::gtest)

  if(PFKV_ENABLE_CUDA)
    add_executable(test_lookahead_cuda tests/test_lookahead_cuda.cpp)
    target_link_libraries(test_lookahead_cuda PRIVATE pfkv_test_support pfkv_cuda GTest::gtest_main)
    add_test(NAME test_lookahead_cuda COMMAND test_lookahead_cuda)
    set_tests_properties(test_lookahead_cuda PROPERTIES TIMEOUT 300)
  endif()

  if(PFKV_ENABLE_TENSORRT)
    add_executable(test_vision_cache tests/test_vision_cache.cpp)
    target_link_libraries(test_vision_cache PRIVATE pfkv_vision GTest::gtest_main)
    add_test(NAME test_vision_cache COMMAND test_vision_cache)
    set_tests_properties(test_vision_cache PROPERTIES TIMEOUT 600
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endif()

  foreach(suite
      test_xxhash64
      test_types_contract
      test_block_pool_semantics
      test_loading_dedup
      test_error_propagation
      test_evict_tombstone
      test_lock_discipline
      test_odirect_probe
      test_uring_backend
      test_timing_model
      test_replay_mini)
    add_executable(${suite} tests/${suite}.cpp)
    target_link_libraries(${suite} PRIVATE pfkv_test_support GTest::gtest_main)
    add_test(NAME ${suite} COMMAND ${suite})
    set_tests_properties(${suite} PROPERTIES TIMEOUT 300)
  endforeach()
endif()
