# Inference Engine — Project Documentation

Documentation index for the **INT8 Inference Engine** (v0.1.0), a portable,
dependency-free dense GEMM / neural-network inference engine written in C99.

This folder is the authoritative narrative companion to the source tree. Every
`include/` header carries a precise contract; these docs explain *why* the
engine is built the way it is, how the pieces fit together, and how to build,
test, benchmark and extend it.

## Reading order

| Doc | Covers |
|-----|--------|
| [01-overview.md](01-overview.md) | What the engine is, its mission, goals and current status |
| [02-architecture.md](02-architecture.md) | Repository layout, module map, build graph, data flow |
| [03-numerics-contract.md](03-numerics-contract.md) | Quantization scheme, int32 accumulation invariants, what "bit-identical" means and why it holds |
| [04-gemm-kernels.md](04-gemm-kernels.md) | The four GEMM kernels (FP32 scalar, INT8 scalar, blocked, AVX2) + threading |
| [05-model-inference.md](05-model-inference.md) | Model/layer/inference pipeline, the tiny demo model, binary format |
| [06-platform.md](06-platform.md) | CPU detection, timers, SIMD gating, per-OS code |
| [07-build.md](07-build.md) | Build system, CMake options, toolchain matrix, warnings policy |
| [08-tools-benchmarks.md](08-tools-benchmarks.md) | The binaries: probes, benchmarks, env report; protocols and methodology |
| [09-testing-validation.md](09-testing-validation.md) | The CTest suite, the Phase-9 all-validation harness, memory matrix |
| [10-results.md](10-results.md) | Measured results, how to reproduce them, and a pointer to `RESULTS.md` |
| [11-roadmap-history.md](11-roadmap-history.md) | Git history, roadmap/future work, known gaps |

## Quick reference

- **Language / standard**: C99 (`-std=c99`, extensions off), no external
  libraries, no libm in the core.
- **License / owner conventions**: none specified — treat as research code.
- **Top-level structure**:
  - `include/` — public headers (10 files), each self-documenting.
  - `src/` — implementation (13 files; `src/ie_cpu.c` is the *only*
    OS-specific source).
  - `benchmark/` — benchmark harnesses (3 programs).
  - `models/` — demo model builders (`tiny_model.c`, header-style).
  - `tests/` — probe programs consumed by CTest (10 files) + the Phase-9
    all-validation harness (`test_all_correctness.c`).
  - `python/` — reserved, currently empty.
- **Binaries built**: `inference_env`, `cpu_features_probe`, `tensor_probe`,
  `matmul_fp32_probe`, `matmul_int8_probe`, `matmul_blocked_probe`,
  `matmul_avx2_probe`, `matmul_threaded_probe`, `quantization_probe`,
  `inference_probe`, `benchmark_blocked`, `benchmark_all`,
  `inference_benchmark`, `test_all_correctness`. All land in
  `build/bin/` (`CMAKE_RUNTIME_OUTPUT_DIRECTORY`).
- **Build** (see [07-build.md](07-build.md)):
  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DIE_ENABLE_TESTS=ON
  cmake --build build -j
  ctest --test-dir build --output-on-failure
  ```
- **Verify quickly** (fast gate):
  ```bash
  cmake --build build --target test_all_correctness
  ./build/bin/test_all_correctness
  ```

## Status summary

- **Correctness**: all CTest smoke tests pass; the Phase-9 all-validation
  harness passes on a Docker `gcc:14` build (correctness + inference-accuracy
  + determinism gates).
- **Memory safety**: clean under Valgrind (0 errors), ASan+UBSan (clean) and
  ThreadSanitizer (clean) on the Phase-9 harness.
- **Inference accuracy**: 98.7% (1.3% relative L1) vs the FP32 reference on
  the tiny model — inside the <5% budget.
- **Performance**: GEMM throughput figures in `RESULTS.md` are documented
  design envelopes (`DOC`), not yet measured on a reference machine. See
  [10-results.md](10-results.md) for exactly which cells are speculative.
- **Uncommitted state**: `git status` at the time of writing shows 9 modified
  files + `tests/test_all_correctness.c` untracked (the Phase-9 harness).
  HEAD is commit `8c716db "final integration"`. See
  [11-roadmap-history.md](11-roadmap-history.md).