# 01 — Overview

## What this is

A small, **portable INT8 neural-network inference engine** and dense GEMM
library written in **C99**, with **zero external runtime dependencies**. It
implements the pieces needed to run a small feed-forward/sequential neural
network entirely in integer math on the CPU:

- dense N-D tensor containers
- affine FP32 ↔ INT8 quantization
- four GEMM kernels (scalar FP32, scalar INT8, cache-blocked INT8, AVX2 INT8)
- a simple pthread-based multi-threaded GEMM path
- a sequential model/layer/inference engine
- a deterministic demo model (`tiny_model.c`)
- probe programs + a full benchmark suite + an all-validation test harness

The engine is deliberately **single-CPU, no GPU**, no runtime dependency on
BLAS/OpenBLAS/MKL, and no libm in the core kernels (rounding is integer
arithmetic). It is structured so that a future `ie_<backend>.c` (GPU, etc.)
could slot in behind the same API.

## Mission

Provide a **correct, documented, portable, dependency-free** INT8 inference
and GEMM reference implementation whose numeric behavior is *exactly
specified*, so that:

1. results are **bit-identical** across every kernel variant (scalar,
   blocked, AVX2, threaded) for the same inputs — the signature property that
   lets a test suite assert exact equality rather than tolerance;
2. performance trade-offs are *measured and reported* (blocked vs scalar,
   thread scaling, AVX2) rather than asserted;
3. memory safety is checked in CI-grade tooling (Valgrind / ASan+UBSan /
   TSan) rather than assumed.

## Design principles (as encoded in the code)

- **Exact integers, then one FP32 dequant.** The INT8 GEMM is accumulated in
  `int32` with a provable no-overflow k-bound, so *no summation order can
  change a result* — this is why blocked/AVX2/threaded are bit-identical.
- **Symmetric quantization as the v1 default.** `scale = max(|min|,|max|)/127`,
  `zero_point == 0`. Removes per-element adds from the inner loop and is the
  natural fit for zero-centred weights.
- **FP32 inter-layer activations.** Each layer re-quantizes its *incoming*
  activation with its own `qA_in`; `qA_out` is informational. Prevents
  requantization error compounding and keeps FP32 as the "fused" intermediate.
- **No OS-specific code in the core.** Only `src/ie_cpu.c` touches platform
  APIs; everything else compiles anywhere a C99 compiler exists.
- **Warnings are errors.** `-Wall -Wextra -Wpedantic -Werror` (GCC/Clang),
  `/W4 /WX` (MSVC), `-O3`/`-O2`.
- **Determinism.** All demo/test weights, inputs and PRNGs are seeded and
  reproducible.

## Current capabilities (v1)

| Area | Capability |
|------|------------|
| Tensors | 1–4 D row-major, FP32/INT8/INT32/INT64, aligned or plain alloc |
| Quantization | symmetric + asymmetric params, quantize/dequantize, error metrics |
| GEMM | `matmul_fp32_scalar`, `matmul_int8_scalar`, `matmul_int8_blocked`, `matmul_int8_avx2`, `matmul_int8_blocked_threaded` |
| Model | sequential `model_t` of `LAYER_MATMUL`/`RELU`/`OUTPUT`, deep-copy add, summary print |
| Inference | `model_infer` (1-D or 2-D input, thread count-forwarded) |
| Model IO | native-endian binary save/load (declared; implementation lands in a future IO step) |
| CPU detection | vendor, brand, cores, cache sizes, AVX2 usability — runtime probe |
| SIMD | AVX2 int8 accumulate (per-source compiled, runtime-gated, auto-fallback) |
| Threading | explicit fork/join pthread pool, M row-band partitioning, max 8 threads |
| Harness | CTest smoke suite + `test_all_correctness` (correctness/memory/perf gate) |
| Benchmarks | kernel table, blocked crossover, end-to-end inference (accuracy+latency+memory) |

## Current status

- **Green**: correctness, memory-safety matrix, inference-accuracy gate, all
  CTest probes. Verified on Docker `gcc:14` (see [09-testing-validation.md](
  09-testing-validation.md) and [10-results.md](10-results.md)).
- **Not yet measured**: real-machine GEMM throughput / latency numbers
  (cells in `RESULTS.md` are marked `DOC`, i.e. documented design targets).
- **Not yet implemented**: `model_save_to_binary`/`model_load_from_binary`
  (contract fully specified in `include/model.h`, code lands in a future
  model-IO step); combined `AVX2+threaded` kernel (documented Phase 9+ target).

## File tree (annotated)

```
include/          Public headers — the API contract
  tensor.h        tensor_t container, create/free/accessors/validate
  quantization.h  quantization_params_t, quantize/dequantize/calibrate
  matmul.h        all GEMM kernels, validate_gemm_shapes, compute_gops
  layer.h         layer_t graph node (MATMUL / RELU / OUTPUT)
  model.h         model_t lifecycle + binary format spec
  inference.h     public API umbrella + ie_cpu/ie_has_avx2/ie_add_epi8
  tiny_model.h    create_tiny_model() builder
  cpu_features.h  detect_cpu_features()/get_max_threads()
  thread_pool.h   task_t + thread_pool_t contract
  ie_timer.h      header-only monotonic ns timer
src/
  tensor.c
  quantize.c
  matmul_scalar.c       matmul_fp32_scalar + validate_gemm_shapes + compute_gops
  matmul_int8_scalar.c  matmul_int8_scalar
  matmul_blocked.c      matmul_int8_blocked + _blocked_rows + ie_validate_blocked_gemm
  matmul_avx2.c         matmul_int8_avx2 (runtime-gated)
  matmul_multithreaded.c matmul_int8_blocked_threaded
  thread_pool.c         pthread pool
  model.c               model_create/add_layer/free/print_summary
  inference.c           model_infer (nodes executed sequentially)
  cpu_features.c        portable feature/topology detection
  ie_cpu.c              OS-specific (CPUID/sysfs/sysctl/win32) — the ONLY non-portable file
  ie_simd.c             ie_add_epi8 + core kernels, AVX2-guarded
  main.c                inference_env: environment report binary
benchmark/
  benchmark.c           benchmark_all — kernel table 1/2/4/8 threads
  benchmark_blocked.c   scalar vs blocked crossover study
  benchmark_inference.c latency + accuracy + memory of the tiny model
models/tiny_model.c     deterministic 8-16-16-10 MLP builder
python/                 reserved (empty)
tests/
  test_*.c              10 probe programs consumed by CTest
  test_all_correctness.c Phase-9 all-validation harness
CMakeLists.txt          full build
RESULTS.md              design envelop + measurement tracker
```

See [02-architecture.md](02-architecture.md) for the build graph and data
flow, or [07-build.md](07-build.md) for the CMake targets.