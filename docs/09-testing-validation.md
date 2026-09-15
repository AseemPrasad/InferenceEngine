# 09 — Testing & Validation

Two layers of testing:

1. **CTest smoke suite** — one probe per module, `exit 0` + regex-asserted
   stdout. Runs in seconds.
2. **`test_all_correctness`** — the Phase-9 all-validation harness: a single
   binary that runs correctness + inference-accuracy + determinism +
   performance-regression gates and doubles as the memory-safety target for
   Valgrind / ASan+UBSan / TSan.

## 1. CTest smoke suite

Registered when `IE_ENABLE_TESTS=ON` (default). All tests are deterministic.

| Test | Target binary | Asserted output |
|------|---------------|-----------------|
| `env_smoke` | `inference_env` | `Environment ready` |
| `cpu_features_default` | `cpu_features_probe` | `cpu_features probe OK` |
| `cpu_features_omp` | `cpu_features_probe` (env `OMP_NUM_THREADS=3`) | `max_threads : 3` |
| `tensor_smoke` | `tensor_probe` | `tensor tests OK` |
| `matmul_fp32_smoke` | `matmul_fp32_probe` | `matmul fp32 tests OK` |
| `matmul_int8_smoke` | `matmul_int8_probe` | `matmul int8 tests OK` |
| `matmul_blocked_smoke` | `matmul_blocked_probe` | `matmul blocked tests OK` |
| `matmul_avx2_smoke` | `matmul_avx2_probe` | `matmul avx2 tests OK` |
| `benchmark_blocked` | `benchmark_blocked` | `benchmark blocked OK` |
| `matmul_threaded_smoke` | `matmul_threaded_probe` (timeout 120) | `matmul threaded tests OK` |
| `quantization_smoke` | `quantization_probe` | `quantization tests OK` |
| `inference_smoke` | `inference_probe` (timeout 120) | `inference tests OK` |

### What each probe covers

- **`test_tensor.c`** — create/create_aligned semantics (`owner`, `aligned`),
  `tensor_free` NULL-safety + double-free abort (debug, fork-based on POSIX),
  byte strides (row-major, last == element size), bounds-checked accessors,
  `tensor_validate()` never crashes. OOB/alignment abort in debug by design;
  release-safe.
- **`test_cpu_features.c`** — smoke only (never asserts beyond "not
  crashing"); the ctest harness additionally verifies the `OMP_NUM_THREADS`
  path.
- **`test_matmul_fp32.c`** — FP32 GEMM vs an independent raw-pointer
  reference reproducing NumPy `matmul` within 1e-5 relative; known values,
  α/β scaling + α==0 shortcut, all four transposes, random 64×64, non-square,
  `compute_gops()`, error returns.
- **`test_matmul_int8_scalar.c`** — vs the exact int64 dot-product reference;
  edge values (-128×127), identity, zero contributions, all four transposes
  (33×45×17), INT8 requant round-trip, error returns + int32 guard, full
  quantize→GEMM→dequantize pipeline.
- **`test_matmul_blocked.c`** — vs int64 reference (tile-boundary bugs),
  **bit-for-bit** vs scalar (FP32 and INT8 out), shared validation matrix +
  blocked-only transpose rejection.
- **`test_matmul_avx2.c`** — bit-identical to blocked via memcmp; edge
  values, sub-tile shapes, j-tail widths (<32, 32–64, ==64), tile remainders
  (132×132 k=520), exact multiples (128×128 k=1024), benchmark sizes. On
  hosts without AVX2 the entry falls back to blocked, so the test doubles as
  a fallback smoke test.
- **`test_matmul_threaded.c`** — bit-identical output at {1,2,4,8} threads;
  zero-row bands (m < nthreads); tile remainders in m/n/k; validation matrix;
  prints a ThreadCount/Time/speedup table against the documented scaling.
- **`test_quantization.c`** — symmetric + asymmetric param derivation,
  round-trip (2–3% budget), clamping counted + never silent, non-finite
  rejected, error metrics.
- **`test_inference.c`** — end-to-end tiny-model: shape bookkeeping, forward
  pass into [1 x 10], all six activation slots cached, threaded (2 and max)
  runs bit-identical, 1-D→[1×8] promotion identical, ReLU invariant + no
  constant-degeneracy, error paths (-1/-2).

## 2. `test_all_correctness` — the Phase-9 harness

`tests/test_all_correctness.c`. Gate budgets (`#define`s at the top):

| Gate | Budget | Notes |
|------|--------|-------|
| FP32 vs FP64 | `IE_MAX_GEMM_ERR 1e-4` | 33×45×17, relative max error |
| INT8 vs FP32 GEMM | `IE_QUANT_ERR_MAX 5.0%` | relative-L1, 32×32×48 |
| Blocked / AVX2 identity | exact memcmp | 64³ + remainder tiles + tails |
| Threaded identity | exact memcmp at 2/4/8 | + 8-vs-1 speedup (min-of-reps) |
| Inference accuracy | `IE_INF_ERR_MAX 5.0%` | 20-sample deterministic batch |
| Determinism | exact memcmp on re-run | same input → bit-identical |
| Perf regression | `IE_REGRESS_FACTOR 0.90x` | per-kernel baseline file, below 0.9× flags |

Exit codes: `0` all gates pass; `1` a correctness/accuracy/determinism/
regression check failed; `2` `IE_GEMM_BASELINE` set but unreadable/unparsable.

Stable summary block (the sign-off contract):

```
CORRECTNESS TESTS
  FP32 GEMM PASS max_error 1e-6
  INT8 GEMM PASS 2.3%
  Blocked PASS
  Threaded PASS + speedup
  AVX2 PASS bit-identical
  Inference PASS 97.7%
MEMORY SAFETY
  VALGRIND PASS
  ASAN PASS
  TSAN PASS
PHASE 9 EXIT CRITERION
  correctness    MET
  inference      MET  (accuracy = 98.7%, budget 95%)
  determinism    PASS
  ...
SUMMARY: ALL TESTS PASSED
```

### Performance-regression gate

Optional. Set `IE_GEMM_BASELINE=/path/to/file` with one `<kernel> <gops>` per
line:

```
fp32_scalar 4.2
int8_scalar 9.1
blocked 95.0
avx2 130.0
threaded8 420.0
```

- Measured at 192³ (PERF_N), min-of-8 (best of `PERF_REPS`), warmup 4.
- A measured GOPS below `0.90 ×` baseline ⇒ `REGRESSION` (exit 1).
- Without a baseline, the table still prints (seed the file from a verified
  run). `threaded8` is 0/skipped on non-pthread builds.

## 3. Memory-safety matrix

Run the **same** `test_all_correctness` binary under these tools. The
`IE_MEMCHECK` env var makes the harness print the matching PASS line:

```bash
# Valgrind
IE_MEMCHECK=valgrind valgrind --leak-check=full --show-leak-kinds=all \
    --error-exitcode=1 ./bin/test_all_correctness

# ASan + UBSan (build with -DIE_ENABLE_ASAN=ON, GCC/Clang)
IE_MEMCHECK=asan ./bin/test_all_correctness

# TSan (build with -DCMAKE_C_FLAGS="-fsanitize=thread", or gcc -fsanitize=thread)
IE_MEMCHECK=tsan ./bin/test_all_correctness
```

Recorded results (see [10-results.md](10-results.md)): **Valgrind 0 errors /
exit 0**, **ASan+UBSan clean**, **TSan clean exit 0** on a Docker `gcc:14`
build.

## 4. Notes, gotchas, and historical context

- **`beta == 0` C read-back**: `matmul_fp32_scalar` skips reading `C` when
  `beta == 0`. An earlier version read uninitialized `C` → 125 Valgrind
  uninitialized-read errors; fixed in `src/matmul_scalar.c`. Run the full
  memory matrix again if the FP32 path changes.
- **ASLR + TSan**: one earlier TSan run exited 66 with no diagnostics — a
  transient environment/aslr issue, not a race; rerun clean. If you see it,
  rerun before chasing anything.
- **tiny-model scale choice**: uniform `1/128` activation scales (not the
  earlier widening `1/128→1/16→1/2`) is what gives 98.7% and a handful of
  clamps per 20-sample batch. Decoupling the scale from the model's hidden
  magnitudes is the documented lesson.
- **Double-free test** (`tensor_probe`) uses `fork()`, so that specific check
  only runs in debug builds on POSIX hosts.
- **"no tools on the host" pattern**: this repo was validated on a Windows
  host with no local gcc/cl/cmake by running the whole matrix inside a Docker
  `gcc:14` container; the exact recipe is in
  [07-build.md](07-build.md) / [10-results.md](10-results.md).