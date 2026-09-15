cmake_minimum_required(VERSION 3.15)

project(InferenceEngine
        VERSION 0.1.0
        DESCRIPTION "Portable INT8 neural-network inference engine"
        LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug/Release)" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(IE_ENABLE_NATIVE "Tune for the build host (-march=native); disable for portable binaries" ON)
option(IE_ENABLE_AVX2   "Compile engine SIMD kernels with AVX2" ON)
option(IE_WERROR        "Treat compiler warnings as errors" ON)
option(IE_ENABLE_TESTS  "Register a CTest smoke test" ON)
option(IE_ENABLE_ASAN   "Build with AddressSanitizer/UBSan (GCC/Clang only)" OFF)

include(CheckCCompilerFlag)
find_package(Threads REQUIRED)

# ---- toolchain detection -------------------------------------------------
if(MSVC)
    set(IE_COMPILER_ID "MSVC")
    set(IE_WARN_FLAGS      /W4)
    set(IE_WERROR_FLAG     /WX)
    set(IE_RELEASE_OPTS    /O2 /DNDEBUG "/arch:AVX2")
    set(IE_DEBUG_OPTS      /Od /Zi /RTC1)
    set(IE_AVX2_BUILD      1)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        set(IE_COMPILER_ID "GCC")
    else()
        set(IE_COMPILER_ID "${CMAKE_C_COMPILER_ID}")
    endif()
    set(IE_WARN_FLAGS      -Wall -Wextra -Wpedantic)
    set(IE_WERROR_FLAG     -Werror)
    set(IE_RELEASE_OPTS    -O3 -DNDEBUG)
    set(IE_DEBUG_OPTS      -g -O0)
    set(IE_AVX2_BUILD      0)
    if(IE_ENABLE_AVX2)
        check_c_compiler_flag("-mavx2" IE_C_HAS_AVX2)
        if(IE_C_HAS_AVX2)
            set(IE_AVX2_FLAG "-mavx2")
            set(IE_AVX2_BUILD 1)
        endif()
    endif()
    if(IE_ENABLE_NATIVE AND NOT CMAKE_CROSSCOMPILING)
        check_c_compiler_flag("-march=native" IE_C_HAS_MARCH_NATIVE)
        if(IE_C_HAS_MARCH_NATIVE)
            list(APPEND IE_RELEASE_OPTS -march=native)
            set(IE_NATIVE_FLAG "-march=native")
        endif()
    endif()
else()
    message(WARNING "Untested compiler '${CMAKE_C_COMPILER_ID}', continuing without warning/optimization flags")
    set(IE_COMPILER_ID  "${CMAKE_C_COMPILER_ID}")
    set(IE_WARN_FLAGS   "")
    set(IE_WERROR_FLAG  "")
    set(IE_RELEASE_OPTS "")
    set(IE_DEBUG_OPTS   "")
    set(IE_AVX2_BUILD   0)
endif()

if(NOT DEFINED IE_AVX2_FLAG)
    set(IE_AVX2_FLAG "")
endif()
if(NOT DEFINED IE_NATIVE_FLAG)
    set(IE_NATIVE_FLAG "")
endif()

# ---- optional sanitizers (GCC/Clang debug builds) -------------------------
if(IE_ENABLE_ASAN AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    check_c_compiler_flag("-fsanitize=address,undefined" IE_C_HAS_SANITIZERS)
    if(IE_C_HAS_SANITIZERS)
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
        set(IE_SANITIZERS "ASan+UBSan")
    else()
        message(WARNING "IE_ENABLE_ASAN=ON but toolchain lacks -fsanitize=address,undefined")
        set(IE_SANITIZERS "none")
    endif()
else()
    set(IE_SANITIZERS "none")
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    string(REPLACE ";" " " IE_CURRENT_OPTS "${IE_DEBUG_OPTS}")
    set(IE_BUILD_TYPE "Debug")
else()
    string(REPLACE ";" " " IE_CURRENT_OPTS "${IE_RELEASE_OPTS}")
    set(IE_BUILD_TYPE "Release")
endif()

if(CMAKE_USE_PTHREADS_INIT)
    set(IE_THREAD_BACKEND "pthread")
elseif(WIN32)
    set(IE_THREAD_BACKEND "win32")
else()
    set(IE_THREAD_BACKEND "none")
endif()

message(STATUS "Toolchain  : ${IE_COMPILER_ID}")
message(STATUS "Build type : ${IE_BUILD_TYPE}")
message(STATUS "C flags    : ${IE_CURRENT_OPTS}")
if(IE_AVX2_FLAG)
    message(STATUS "AVX2       : ${IE_AVX2_FLAG} (compiled into ie_simd object library)")
else()
    message(STATUS "AVX2       : disabled for this toolchain")
endif()
message(STATUS "Threads    : ${IE_THREAD_BACKEND}")
message(STATUS "Sanitizers : ${IE_SANITIZERS}")

# ---- common flags/definitions helper -------------------------------------
function(ie_configure_target tgt)
    if(IE_WARN_FLAGS)
        target_compile_options(${tgt} PRIVATE ${IE_WARN_FLAGS})
    endif()
    if(IE_WERROR AND IE_WERROR_FLAG)
        target_compile_options(${tgt} PRIVATE ${IE_WERROR_FLAG})
    endif()
    target_compile_options(${tgt} PRIVATE
        "$<$<CONFIG:Release>:${IE_RELEASE_OPTS}>"
        "$<$<CONFIG:Debug>:${IE_DEBUG_OPTS}>")
    target_compile_definitions(${tgt} PRIVATE
        IE_COMPILER="${IE_COMPILER_ID}"
        IE_BUILD_TYPE="${IE_BUILD_TYPE}"
        IE_OPT_FLAGS="${IE_CURRENT_OPTS}"
        IE_NATIVE_FLAG="${IE_NATIVE_FLAG}"
        IE_THREAD_BACKEND="${IE_THREAD_BACKEND}")
    target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
endfunction()

# ---- AVX2 SIMD object library (portable scalar fallback built everywhere) -
add_library(ie_simd OBJECT src/ie_simd.c)
set_target_properties(ie_simd PROPERTIES POSITION_INDEPENDENT_CODE ON)
ie_configure_target(ie_simd)
target_compile_definitions(ie_simd PRIVATE IE_HAVE_AVX2=${IE_AVX2_BUILD})
if(IE_AVX2_FLAG)
    target_compile_options(ie_simd PRIVATE ${IE_AVX2_FLAG})
endif()

# ---- CPU/platform library (runtime detection, portable) --------------------
add_library(ie_platform STATIC src/ie_cpu.c src/cpu_features.c)
ie_configure_target(ie_platform)

# ---- environment/diagnostics tool -----------------------------------------
add_executable(inference_env src/main.c)
ie_configure_target(inference_env)
target_compile_definitions(inference_env PRIVATE IE_AVX2_BUILD=${IE_AVX2_BUILD})
target_link_libraries(inference_env PRIVATE Threads::Threads ie_platform ie_simd)

# ---- CPU-features probe (testing) ------------------------------------------
add_executable(cpu_features_probe tests/test_cpu_features.c)
ie_configure_target(cpu_features_probe)
target_compile_definitions(cpu_features_probe PRIVATE IE_AVX2_BUILD=${IE_AVX2_BUILD})
target_link_libraries(cpu_features_probe PRIVATE Threads::Threads ie_platform)

# ---- tensor module -----------------------------------------------------------
add_library(ie_tensor STATIC src/tensor.c)
ie_configure_target(ie_tensor)

add_executable(tensor_probe tests/test_tensor.c)
ie_configure_target(tensor_probe)
target_link_libraries(tensor_probe PRIVATE ie_tensor)

# ---- matmul module -----------------------------------------------------------
add_library(ie_matmul STATIC
    src/matmul_scalar.c
    src/matmul_int8_scalar.c
    src/matmul_blocked.c
    src/matmul_avx2.c)
ie_configure_target(ie_matmul)
# ie_matmul hosts the runtime AVX2 gate (ie_has_avx2) for the SIMD kernel.
target_link_libraries(ie_matmul PRIVATE ie_tensor ie_platform)
# matmul_avx2.c is the only file compiled with the AVX2 ISA, so the rest of
# the library stays portable even on CPUs without AVX2 (-mavx2 for
# GCC/Clang; MSVC gets /arch:AVX2 via the per-config Release opts below).
if(IE_AVX2_BUILD AND IE_AVX2_FLAG)
    set_source_files_properties(src/matmul_avx2.c PROPERTIES
        COMPILE_FLAGS "${IE_AVX2_FLAG}")
endif()

add_executable(matmul_fp32_probe tests/test_matmul_fp32.c)
ie_configure_target(matmul_fp32_probe)
target_link_libraries(matmul_fp32_probe PRIVATE ie_matmul ie_tensor)

add_executable(matmul_int8_probe tests/test_matmul_int8_scalar.c)
ie_configure_target(matmul_int8_probe)
target_link_libraries(matmul_int8_probe PRIVATE ie_matmul ie_quantize ie_tensor)

add_executable(matmul_blocked_probe tests/test_matmul_blocked.c)
ie_configure_target(matmul_blocked_probe)
target_link_libraries(matmul_blocked_probe PRIVATE ie_matmul ie_tensor)

add_executable(matmul_avx2_probe tests/test_matmul_avx2.c)
ie_configure_target(matmul_avx2_probe)
target_link_libraries(matmul_avx2_probe PRIVATE ie_matmul ie_tensor)

add_executable(benchmark_blocked benchmark/benchmark_blocked.c)
ie_configure_target(benchmark_blocked)
target_link_libraries(benchmark_blocked PRIVATE ie_matmul ie_tensor)

# ---- full benchmark harness (all kernels, 1/2/4/8 threads) ----------------
# Not registered with ctest: a full run takes minutes at 512x512x512 scalar.
# Build, then run it on an idle, pinned machine (see benchmark/benchmark.c).
add_executable(benchmark_all benchmark/benchmark.c)
ie_configure_target(benchmark_all)
target_compile_definitions(benchmark_all PRIVATE IE_AVX2_BUILD=${IE_AVX2_BUILD})
if(CMAKE_USE_PTHREADS_INIT)
    target_compile_definitions(benchmark_all PRIVATE IE_HAVE_THREADED=1)
    target_link_libraries(benchmark_all PRIVATE
        ie_matmul ie_matmul_threaded ie_tensor ie_platform Threads::Threads)
else()
    target_compile_definitions(benchmark_all PRIVATE IE_HAVE_THREADED=0)
    target_link_libraries(benchmark_all PRIVATE
        ie_matmul ie_tensor ie_platform)
endif()

# ---- end-to-end inference benchmark (tiny model: latency + accuracy) -------
# Not registered with ctest (timing numbers are environment-dependent; the
# accuracy table is the deterministic part). Run on an idle pinned machine.
add_executable(inference_benchmark benchmark/benchmark_inference.c
               models/tiny_model.c)
ie_configure_target(inference_benchmark)
target_link_libraries(inference_benchmark PRIVATE
    ie_model ie_matmul ie_platform ie_tensor)

# ---- all-validation harness (correctness + memory + perf-regression) --------
# The Phase 9 gate (see tests/test_all_correctness.c for the tool run matrix:
# valgrind / ASan+UBSan / TSan stay outside ctest, invoked with IE_MEMCHECK).
add_executable(test_all_correctness tests/test_all_correctness.c
               models/tiny_model.c)
ie_configure_target(test_all_correctness)
target_compile_definitions(test_all_correctness PRIVATE
    IE_AVX2_BUILD=${IE_AVX2_BUILD})
if(CMAKE_USE_PTHREADS_INIT)
    target_compile_definitions(test_all_correctness PRIVATE IE_HAVE_THREADED=1)
    target_link_libraries(test_all_correctness PRIVATE
        ie_matmul ie_matmul_threaded ie_model ie_platform ie_quantize ie_tensor
        Threads::Threads)
else()
    target_compile_definitions(test_all_correctness PRIVATE IE_HAVE_THREADED=0)
    target_link_libraries(test_all_correctness PRIVATE
        ie_matmul ie_model ie_platform ie_quantize ie_tensor)
endif()

# ---- thread pool + multithreaded blocked matmul (requires pthreads) --------
if(CMAKE_USE_PTHREADS_INIT)
    add_library(ie_threadpool STATIC src/thread_pool.c)
    ie_configure_target(ie_threadpool)
    target_link_libraries(ie_threadpool PRIVATE Threads::Threads)

    add_library(ie_matmul_threaded STATIC src/matmul_multithreaded.c)
    ie_configure_target(ie_matmul_threaded)
    target_link_libraries(ie_matmul_threaded PRIVATE ie_matmul ie_threadpool)
    # PUBLIC so consumers (e.g. ie_model) know the threaded kernel exists.
    target_compile_definitions(ie_matmul_threaded PUBLIC IE_HAVE_THREADED=1)

    add_executable(matmul_threaded_probe tests/test_matmul_threaded.c)
    ie_configure_target(matmul_threaded_probe)
    target_link_libraries(matmul_threaded_probe PRIVATE ie_matmul_threaded ie_tensor)
else()
    message(WARNING "No pthreads on this platform: threaded matmul targets disabled")
endif()

# ---- sequential model execution (src/inference.c + src/model.c) -------------
add_library(ie_model STATIC src/inference.c src/model.c)
ie_configure_target(ie_model)
target_link_libraries(ie_model PRIVATE ie_matmul ie_quantize ie_tensor)
if(CMAKE_USE_PTHREADS_INIT)
    # picks up IE_HAVE_THREADED=1 (PUBLIC) from ie_matmul_threaded
    target_link_libraries(ie_model PRIVATE ie_matmul_threaded)
else()
    # keep the dispatch guard explicit; inference.c degrades to 1-thread.
    target_compile_definitions(ie_model PRIVATE IE_HAVE_THREADED=0)
endif()

# end-to-end tiny-model probe (models/tiny_model.c ships in the repo)
add_executable(inference_probe tests/test_inference.c models/tiny_model.c)
ie_configure_target(inference_probe)
target_link_libraries(inference_probe PRIVATE ie_model ie_tensor)

# ---- quantization module ------------------------------------------------------
add_library(ie_quantize STATIC src/quantize.c)
ie_configure_target(ie_quantize)
target_link_libraries(ie_quantize PRIVATE ie_tensor)

add_executable(quantization_probe tests/test_quantization.c)
ie_configure_target(quantization_probe)
target_link_libraries(quantization_probe PRIVATE ie_quantize ie_tensor)

# ---- smoke tests -----------------------------------------------------------
if(IE_ENABLE_TESTS)
    enable_testing()
    add_test(NAME env_smoke COMMAND inference_env)
    set_tests_properties(env_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "Environment ready")

    add_test(NAME cpu_features_default COMMAND cpu_features_probe)
    set_tests_properties(cpu_features_default PROPERTIES
        PASS_REGULAR_EXPRESSION "cpu_features probe OK")

    add_test(NAME cpu_features_omp COMMAND cpu_features_probe)
    set_tests_properties(cpu_features_omp PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=3"
        PASS_REGULAR_EXPRESSION "max_threads : 3")

    add_test(NAME tensor_smoke COMMAND tensor_probe)
    set_tests_properties(tensor_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "tensor tests OK")

    add_test(NAME matmul_fp32_smoke COMMAND matmul_fp32_probe)
    set_tests_properties(matmul_fp32_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "matmul fp32 tests OK")

    add_test(NAME matmul_int8_smoke COMMAND matmul_int8_probe)
    set_tests_properties(matmul_int8_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "matmul int8 tests OK")

    add_test(NAME matmul_blocked_smoke COMMAND matmul_blocked_probe)
    set_tests_properties(matmul_blocked_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "matmul blocked tests OK")

    add_test(NAME matmul_avx2_smoke COMMAND matmul_avx2_probe)
    set_tests_properties(matmul_avx2_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "matmul avx2 tests OK")

    add_test(NAME benchmark_blocked COMMAND benchmark_blocked)
    set_tests_properties(benchmark_blocked PROPERTIES
        PASS_REGULAR_EXPRESSION "benchmark blocked OK")

    if(CMAKE_USE_PTHREADS_INIT)
        add_test(NAME matmul_threaded_smoke COMMAND matmul_threaded_probe)
        set_tests_properties(matmul_threaded_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "matmul threaded tests OK"
            TIMEOUT 120)
    endif()

    add_test(NAME quantization_smoke COMMAND quantization_probe)
    set_tests_properties(quantization_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "quantization tests OK")

    add_test(NAME inference_smoke COMMAND inference_probe)
    set_tests_properties(inference_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "inference tests OK"
        TIMEOUT 120)
endif()