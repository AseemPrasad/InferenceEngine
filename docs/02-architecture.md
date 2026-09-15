# 02 — Architecture

This page describes the repository structure, the module ownership, the CMake
build graph, and the end-to-end data flow of a single inference.

## Library-layer dependency graph

Libraries are static (`STATIC`), with one object library and a strict
dependency order. Bottom-up:

| Library | Source(s) | Dependencies | Purpose |
|---------|-----------|--------------|---------|
| `ie_simd` (OBJECT) | `src/ie_simd.c` | none | portable + AVX2 core element kernels (`ie_add_epi8`) |
| `ie_platform` | `src/ie_cpu.c`, `src/cpu_features.c` | none | runtime CPU detection; the **only** OS-specific code |
| `ie_tensor` | `src/tensor.c` | none | dense tensor container |
| `ie_quantize` | `src/quantize.c` | `ie_tensor` | FP32↔INT8 affine quantization |
| `ie_matmul` | `matmul_scalar.c`, `matmul_int8_scalar.c`, `matmul_blocked.c`, `matmul_avx2.c` | `ie_tensor`, `ie_platform` | all GEMM kernels; hosts the AVX2 runtime gate via `ie_has_avx2()` |
| `ie_threadpool` | `src/thread_pool.c` | pthreads | minimal synchronous task pool (only when pthreads found) |
| `ie_matmul_threaded` | `src/matmul_multithreaded.c` | `ie_matmul`, `ie_threadpool` | threaded blocked GEMM; exports `IE_HAVE_THREADED=1` PUBLICly |
| `ie_model` | `src/inference.c`, `src/model.c` | `ie_matmul`, `ie_quantize`, `ie_tensor`, (`ie_matmul_threaded`) | model lifecycle + sequential `model_infer()` |

Key CMake details:

- **AVX2 is isolated to one file.** `src/matmul_avx2.c` is the only
  translation unit compiled with the AVX2 ISA flag (`-mavx2` GCC/Clang;
  `/arch:AVX2` Release for MSVC via per-config flags). Everything else stays
  portable. The SIMD code is additionally `#if defined(__AVX2__)` at the top
  of the file, so even the flag alone can't emit AVX2 where the compiler
  lacks it.
- `ie_platform` is linked into `ie_matmul` for `ie_has_avx2()` (defined in
  `src/ie_cpu.c`, cached CPUID + XCR0).
- The threaded library is conditionally built off `CMAKE_USE_PTHREADS_INIT`;
  on non-pthread platforms `IE_HAVE_THREADED` is defined to `0` for consumers
  and `model_infer` silently runs single-threaded (identical output).
- Every target runs through the `ie_configure_target()` helper which applies
  the warning/werror/opt flags and injects the toolchain-report macros
  (`IE_COMPILER`, `IE_BUILD_TYPE`, `IE_OPT_FLAGS`, `IE_NATIVE_FLAG`,
  `IE_THREAD_BACKEND`).

## Executables (all into `build/bin/`)

| Binary | Source | Purpose |
|--------|--------|---------|
| `inference_env` | `src/main.c` | environment report (CPU, SIMD, toolchain) |
| `cpu_features_probe` | `test_cpu_features.c` | smoke detector (env `OMP_NUM_THREADS` honored) |
| `tensor_probe` | `test_tensor.c` | tensor container tests |
| `matmul_fp32_probe` | `test_matmul_fp32.c` | FP32 GEMM tests |
| `matmul_int8_probe` | `test_matmul_int8_scalar.c` | scalar INT8 GEMM tests |
| `matmul_blocked_probe` | `test_matmul_blocked.c` | blocked kernel tests |
| `matmul_avx2_probe` | `test_matmul_avx2.c` | AVX2 kernel tests |
| `matmul_threaded_probe` | `test_matmul_threaded.c` | threaded kernel tests (pthreads) |
| `quantization_probe` | `test_quantization.c` | quantization tests |
| `inference_probe` | `test_inference.c` + `tiny_model.c` | end-to-end tiny-model tests |
| `benchmark_blocked` | `benchmark/benchmark_blocked.c` | blocked vs scalar crossover |
| `benchmark_all` | `benchmark/benchmark.c` | full kernel × size × thread table |
| `inference_benchmark` | `benchmark/benchmark_inference.c` + `tiny_model.c` | accuracy + latency + memory |
| `test_all_correctness` | `test_all_correctness.c` + `tiny_model.c` | Phase-9 all-validation harness |

The probe binaries are registered in CTest only when `IE_ENABLE_TESTS=ON`;
`benchmark_all` and `inference_benchmark` are *not* in CTest by design (a full
`benchmark_all` run takes minutes at 512³ scalar).

## Data flow: one inference

```
 input tensor (FP32, 1-D or 2-D)
        │
        ▼
 model_infer(m, input, output, num_threads)
        │  checks: num_threads in [1,8], input/output dtype FP32,
        │          input cols == m->input_size, output count == m->output_size
        │  promotes 1-D → [1 x input_size] (temporary 'promoted')
        ▼
 ┌─ for each layer i (array order) ─────────────────────────────┐
 │  LAYER_MATMUL                                                │
 │    1. weights = layer->weights  (INT8 [k x n])               │
 │       checks: m==rows, k==cols, weights [k x n]              │
 │    2. quantize current activation → A_i8 (INT8 [m x k])      │
 │       using l->qA_in (symmetric, zero_point==0)              │
 │    3. cfg: m/k/n from layer, alpha=1.0, beta=0.0,            │
 │       num_threads forwarded                                │
 │       dispatch: num_threads>1 && IE_HAVE_THREADED            │
 │                  → matmul_int8_blocked_threaded              │
 │                 else → matmul_int8_avx2 (runtime AVX2 gate,  │
 │                        else blocked fallback, bit-identical) │
 │    4. C = FP32 dequant : (float)int32_acc * qA_in.scale *    │
 │                          qW.scale                            │
 │    5. bias (FP32 or INT32, 1-D [n], optional) added per      │
 │       output column in FP32                                  │
 │    6. store m->layer_outputs[i] = C; current = C             │
 │  LAYER_RELU                                                  │
 │    output = max(0, x) elementwise, FP32, shape preserved     │
 │    store m->layer_outputs[i]; current = out                  │
 │  LAYER_OUTPUT  → terminal marker (m->layer_outputs[i]=NULL)  │
 └──────────────────────────────────────────────────────────────┘
        │
        ▼
 final FP32 activation raw-copied into caller `output` tensor
 (current->nbytes ≤ output->nbytes; count == output_size)
```

Notes:

- The **activation cache** (`m->layer_outputs`) is fully release-and-NULLed
  at the start of every `model_infer` call, then re-allocated layer by layer.
  A failed run leaves the partial cache intact for inspection.
- The transient `A_i8` matmul input is freed right after each GEMM.
- `model_infer` return codes: `0` ok, `-1` invalid args/shapes, `-2` invalid
  config (dtype, layer type, num_threads range, quant params), `-3` OOM.
  Kernel error codes propagate unchanged.

## Model ownership

- `model_add_layer(m, layer)` **deep-copies** the layer struct, its borrowed
  `name` string, and the `weights`/`bias` tensor storage into the next free
  slot; the caller may free its originals immediately.
- `input_size` is fixed by the *first* MATMUL layer's `k`; `output_size` is
  overwritten by every MATMUL's `n` (so the last one wins).
- Non-MATMUL layers copy only struct + name (RELU/OUTPUT carry no tensors).
- `model_free` releases layers, tensors, names, activation cache, model name,
  and the model struct — NULL-safe.

## Module-by-module notes

- **`src/quantize.c`**: no libm. `round_away` is integer-implemented
  "round half away from zero"; clamping threshold windows (`>127.5`, `<=-128.5`)
  keep the float→int cast far from overflow. NaN/Inf rejected with a warning +
  `-1`. Returns the *count of clipped elements* (0 = clean).
- **`src/matmul_blocked.c`**: tile loop `i -> k -> j` with MC/KC/NC chunks and
  64-byte-aligned scratch; per-tile `c_accum[MC][NC]` int32 stack buffer.
- **`src/matmul_avx2.c`**: same tiling; the inner k loop is vectorized in the
  **j (store) dimension** with 8×8 int32 lane accumulators fed by
  `_mm256_cvtepi8_epi16` → `_mm256_mullo_epi16` → `_mm256_cvtepi16_epi32` +
  `_mm256_add_epi32`. See [04-gemm-kernels.md](04-gemm-kernels.md).
- **`src/thread_pool.c`**: synchronous pool — `wait_all()` creates one
  pthread per task, joins, collects `TASK_ERROR` statuses. No persistent
  workers, no stealing, no affinity (documented v1 limitations).
- **`src/ie_cpu.c`**: the only file with `#if defined(_WIN32)`,
  `<cpuid.h>`/`<immintrin.h>` on x86, sysfs/sysctl. Everything else in the
  engine is portable.

## Threading model

- `matmul_int8_blocked_threaded` partitions **M into contiguous row bands**
  (`rows_per_thread = m/num_threads`, first `remainder` bands +1). Each band
  runs `matmul_int8_blocked_rows` on its own rows with its own scratch.
- No locks in the hot path: A, B read-only; C written row-disjoint, row-major
  ⇒ cache-line-disjoint bands (no false sharing); no explicit barriers
  (pthread create/join pairs each access).
- `num_threads == 1` bypasses the pool entirely.
- Bit-identical to the single-threaded kernel because the int32 accumulation
  can't overflow (see [03-numerics-contract.md](03-numerics-contract.md)).

## Get more detail

- [03-numerics-contract.md](03-numerics-contract.md) — why bit-identity holds
- [04-gemm-kernels.md](04-gemm-kernels.md) — each kernel's strategy and tuning
- [05-model-inference.md](05-model-inference.md) — model/layer/binary format
- [07-build.md](07-build.md) — full CMake option matrix