# 07 — Build System

CMake ≥ 3.15, project `InferenceEngine` v0.1.0, `LANGUAGES C`,
`CMAKE_C_STANDARD 99` (required, extensions off). Build type defaults to
Release when unset. All binaries land in `${CMAKE_BINARY_DIR}/bin`.

## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `IE_ENABLE_NATIVE` | ON | `-march=native` (tuned for the build host); disable for portable binaries. Skipped when cross-compiling or if the compiler lacks the flag. |
| `IE_ENABLE_AVX2` | ON | Compile the SIMD kernels with AVX2 (adds `-mavx2` check). |
| `IE_WERROR` | ON | Treat warnings as errors (`-Werror` / `/WX`). |
| `IE_ENABLE_TESTS` | ON | Register the CTest smoke suite. |
| `IE_ENABLE_ASAN` | OFF | `-fsanitize=address,undefined` (+ `-fno-omit-frame-pointer`) on GNU/Clang. |
| build type | Release | `-O3 -DNDEBUG` (GNU/Clang) or `/O2 /DNDEBUG /arch:AVX2` (MSVC). Debug: `-g -O0` / `/Od /Zi /RTC1`. |

Toolchain detection logic:

- **MSVC**: `IE_WARN_FLAGS=/W4`, `/WX`, Release `/O2 /DNDEBUG /arch:AVX2`,
  Debug `/Od /Zi /RTC1`, `IE_AVX2_BUILD=1` always.
- **GNU/Clang/AppleClang**: `-Wall -Wextra -Wpedantic` + `-Werror`, Release
  `-O3 -DNDEBUG`. `IE_AVX2_BUILD` set to 1 only after
  `check_c_compiler_flag("-mavx2")` succeeds (and `IE_ENABLE_AVX2`).
  `-march=native` appended to release opts when `IE_ENABLE_NATIVE` and not
  cross-compiling.
- **Other**: warning ("Untested compiler"), no flags manipulated,
  `IE_AVX2_BUILD=0`.

Every target goes through the `ie_configure_target(tgt)` helper which applies
the warning/werror/config flags and defines the toolchain-report macros:
`IE_COMPILER`, `IE_BUILD_TYPE`, `IE_OPT_FLAGS`, `IE_NATIVE_FLAG`,
`IE_THREAD_BACKEND`.

Configure-time status lines printed: toolchain, build type, C flags, AVX2
flag, thread backend, sanitizers.

## Thread backend

```
CMAKE_USE_PTHREADS_INIT  → IE_THREAD_BACKEND = "pthread"
   else WIN32            → "win32"
   else                  → "none"
```

- `ie_threadpool` + `ie_matmul_threaded` + `matmul_threaded_probe` are only
  built when pthreads are present.
- `benchmark_all` gets `IE_HAVE_THREADED=1` and links the threaded library
  when pthreads; otherwise `0` and omits the threaded row.
- `ie_model` links `ie_matmul_threaded` when pthreads (picking up the PUBLIC
  `IE_HAVE_THREADED=1`), else defines `IE_HAVE_THREADED=0` so `model_infer`
  degrades to 1-thread.

## AVX2 isolation

`src/matmul_avx2.c` is the **only** file compiled with the AVX2 ISA flag
(`COMPILE_FLAGS "${IE_AVX2_FLAG}"` on GCC/Clang; MSVC gets `/arch:AVX2` via
the per-config release opts). The rest of the library stays portable. Inside
the file, the SIMD code is `#if defined(__AVX2__)` so a compiler that can't
emit AVX2 never builds the vector path.

## Target inventory

Libraries (static): `ie_simd` (OBJECT), `ie_platform`, `ie_tensor`,
`ie_quantize`, `ie_matmul`, `ie_threadpool`, `ie_matmul_threaded`, `ie_model`.

Executables:

| Target | Sources | Link | Notes |
|--------|---------|------|-------|
| `inference_env` | `src/main.c` | `ie_platform + ie_simd + Threads` | env report binary |
| `cpu_features_probe` | `tests/test_cpu_features.c` | `ie_platform + Threads` | ctest |
| `tensor_probe` | `tests/test_tensor.c` | `ie_tensor` | ctest |
| `matmul_fp32_probe` | `tests/test_matmul_fp32.c` | `ie_matmul + ie_tensor` | ctest |
| `matmul_int8_probe` | `tests/test_matmul_int8_scalar.c` | `+ ie_quantize` | ctest |
| `matmul_blocked_probe` | `tests/test_matmul_blocked.c` | `ie_matmul + ie_tensor` | ctest |
| `matmul_avx2_probe` | `tests/test_matmul_avx2.c` | `ie_matmul + ie_tensor` | ctest |
| `matmul_threaded_probe` | `tests/test_matmul_threaded.c` | `ie_matmul_threaded + ie_tensor` | ctest (pthreads) |
| `quantization_probe` | `tests/test_quantization.c` | `ie_quantize + ie_tensor` | ctest |
| `inference_probe` | `tests/test_inference.c` + `models/tiny_model.c` | `ie_model + ie_tensor` | ctest |
| `benchmark_blocked` | `benchmark/benchmark_blocked.c` | `ie_matmul + ie_tensor` | ctest (regex) |
| `benchmark_all` | `benchmark/benchmark.c` | `ie_matmul (+ ie_matmul_threaded) + ie_tensor + ie_platform + Threads` | NOT ctest (minutes) |
| `inference_benchmark` | `benchmark/benchmark_inference.c` + `models/tiny_model.c` | `ie_model + ie_matmul + ie_platform + ie_tensor` | NOT ctest |
| `test_all_correctness` | `tests/test_all_correctness.c` + `models/tiny_model.c` | `ie_matmul_threaded + ie_model + ie_platform + ie_quantize + ie_tensor + Threads` | Phase-9 harness |

## CTest registration (`IE_ENABLE_TESTS=ON`)

| Test | Regex / timeout |
|------|-----------------|
| `env_smoke` | `Environment ready` |
| `cpu_features_default` | `cpu_features probe OK` |
| `cpu_features_omp` | env `OMP_NUM_THREADS=3` → `max_threads : 3` |
| `tensor_smoke` | `tensor tests OK` |
| `matmul_fp32_smoke` | `matmul fp32 tests OK` |
| `matmul_int8_smoke` | `matmul int8 tests OK` |
| `matmul_blocked_smoke` | `matmul blocked tests OK` |
| `matmul_avx2_smoke` | `matmul avx2 tests OK` |
| `benchmark_blocked` | `benchmark blocked OK` |
| `matmul_threaded_smoke` | `matmul threaded tests OK` (timeout 120) |
| `quantization_smoke` | `quantization tests OK` |
| `inference_smoke` | `inference tests OK` (timeout 120) |

## Optional kernel instrumentation

- `-DIE_BLOCKED_PROFILE` when building `src/matmul_blocked.c`: per-call
  wall-clock + GOPS debug print to stderr.
- `-DIE_AVX2_PROFILE` when building `src/matmul_avx2.c`: same, for AVX2.
- `-DIE_BLOCKED_PROFILE` also gates the `perf stat` hardware-counter recipe in
  the file header (the library itself never reads hardware counters to stay
  dependency-free).

## Worked examples

Release build with tests:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DIE_ENABLE_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Portable (no `-march=native`), no AVX2, no werror:

```bash
cmake -S . -B build -DIE_ENABLE_NATIVE=OFF -DIE_ENABLE_AVX2=OFF \
      -DIE_WERROR=OFF -DCMAKE_BUILD_TYPE=Release
```

Sanitized debug build (ASan+UBSan):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DIE_ENABLE_ASAN=ON \
      -DIE_ENABLE_TESTS=OFF
cmake --build build-asan -j
./build-asan/bin/test_all_correctness
```

See [09-testing-validation.md](09-testing-validation.md) for the full Phase-9
verification matrix and the Docker recipe used to validate without a local
toolchain, and [10-results.md](10-results.md) for the recorded outcomes.