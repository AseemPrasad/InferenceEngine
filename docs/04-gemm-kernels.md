# 04 — GEMM Kernels

All kernels share `C[m x n] = alpha * A[m x k] @ B[k x n] + beta * C`, with
row-major `tensor_t` operands. Variant selectors (`GEMM_SCALAR_FP32`,
`GEMM_SCALAR_INT8`, `GEMM_BLOCKED_INT8`, `GEMM_AVX2_INT8`) exist for a future
dispatcher. Max threads is `GEMM_MAX_THREADS = 8`.

Return-code convention across all kernels:

| Code | Meaning |
|------|---------|
| 0 | success |
| -1 | invalid tensor shapes / storage / dtype mismatch |
| -2 | invalid config (num_threads range, transpose not 0/1, INT8 alpha/beta not 1.0/0.0, int32 accumulator bound, ...) |
| -3 | allocation failure |

## 1. `matmul_fp32_scalar` — portable FP32 GEMM

`src/matmul_scalar.c`

```
for i in 0..m:
  for j in 0..n:
    sum = 0 (double)
    for p in 0..k:
      sum += (double)A[i][p] * (double)B[p][j]
    C[i][j] = (float)(alpha * sum + beta * C[i][j])
```

- Accumulates in **`double`** and computes `alpha*sum`/`beta*C` in double
  before the float store ⇒ matches NumPy `matmul` within 1e-5 relative.
- Supports all four `transposeA`/`transposeB` combinations (addressable
  access via the dtype-aware accessors).
- `alpha == 0` skips the k-loop entirely; `beta == 0` skips the C read-back
  (so memory checkers see value-defined output).
- Also implements `validate_gemm_shapes()` (shape/layout consistency,
  returns 0 or -1) and `compute_gops()` (2·m·n·k / t / 1e9, 0 on non-positive
  time).
- Uses `tensor_get_f32`/`tensor_set_f32` — bounds-checked in debug builds.

## 2. `matmul_int8_scalar` — exact-int32 INT8 GEMM

`src/matmul_int8_scalar.c`

```
for i in 0..m:
  for j in 0..n:
    sum = 0 (int32)
    for p in 0..k:
      sum += (int32)A[i][p] * (int32)B[p][j]
    real = (float)sum * qA->scale * qB->scale
    C[i][j] = (dtype of C_out) requantized (INT8) or real (FP32)
```

The **v1 locked contract** (see [03-numerics-contract.md](
03-numerics-contract.md)):
- `A`, `B` INT8, symmetric params (finite `scale > 0`, `zero_point == 0`).
- `alpha == 1.0f`, `beta == 0.0f` exactly.
- dequant once: `out = (float)sum * qA->scale * qB->scale`.
- `C_out` FP32 or INT8 (via `qC_out->scale`, zero-point forced 0).
- k-bound guard: `k <= INT32_MAX / (128*127)` (`-2` beyond).
- `qC_in` reserved/unused.

## 3. `matmul_int8_blocked` — cache-blocked INT8 GEMM

`src/matmul_blocked.c`. Signature difference vs the others: it also exposes
`matmul_int8_blocked_rows` (internal, row-parameterized, safe to call from
any thread) and `ie_validate_blocked_gemm` (shared validation used by both
blocked and threaded entries).

Algorithm (tile loop `i -> k -> j`):

```
for each C tile [i : i+MC) x [j : j+NC):
    zero c_accum[MC][NC] (int32)
    for each k chunk [kb : kb+KC):
        copy A chunk -> a_block (64B-aligned scratch)
        copy B chunk -> b_block
        for i in tile:
            for p in chunk:
                for j in tile:
                    c_accum[i][j] += a_block[i][p] * b_block[p][j]
    store finished tile (FP32 dequant or INT8 requant)
```

- **Tunables** (compile-time `#ifndef` macros): `MC = 64`, `KC = 512`,
  `NC = 64`; cache budgets `IE_BLOCKED_L1_BYTES = 32 KB`,
  `IE_BLOCKED_L2_BYTES = 512 KB`; single `malloc` + 64-byte overalign per call
  for the A/B scratch. Override on the command line: `-DMC=.. -DKC=.. -DNC=..`
  (all three must be ≥1).
- Working-set analysis: A chunk 32 KB, B chunk 32 KB, C_accum 16 KB ⇒ ~80 KB
  total fits the 512 KB L2; C_accum stays L1-resident across the k sweep.
  A/B sources re-copied per tile stay hot in L2, so memcpys are cache-served.
- **Why memcpy preloads**: moves the container/accessor bounds checks out of
  the hot loop and gives the compiler's vectorizer/unroller contiguous
  addresses. The `i->p->j` order keeps the j sweep (the vectorized dimension)
  reading b_block rows contiguously.
- **Transposes rejected** (`-2`): transposed operand strides k by a full row
  width → one element per cache line → the cache-hostile case this exists to
  avoid. Fall back to scalar.
- Compile-time budget checks via `#error`; runtime defensive duplicate via
  `-2` in `ie_validate_blocked_gemm`.
- **Perf profile vs scalar**: scalar wins ≤ ~64×64 (scratch + preload
  overhead); blocked leads ~2–4x from ~256×256. `benchmark_blocked` measures
  the crossover.
- **`IE_BLOCKED_PROFILE`** builds a per-call wall-clock + GOPS debug print to
  stderr (see [07-build.md](07-build.md) and [08-tools-benchmarks.md](
  08-tools-benchmarks.md)).

## 4. `matmul_int8_avx2` — AVX2 SIMD INT8 GEMM

`src/matmul_avx2.c`. Same v1 contract and numerics; output **bit-identical**
to scalar and blocked.

Strategy (j-vectorized accumulation, per tile row):
- Same tiling/scratch as blocked.
- For each tile row, keep **8 × 8 int32 lane accumulators**:
  ```
  acc[0..3] ← c_accum row lanes j0+0..31  (from prior k chunks)
  for p in chunk:
      vav = broadcast A[i][p]  (int16 scalar)
      vb  = load 32 B bytes at B[p][j0 : j0+32)     (VWIDTH=32)
      vblo = cvtepi8_epi16(bytes[0:16])  → 16 int16
      vbhi = cvtepi8_epi16(bytes[16:32]) → 16 int16
      plo = mullo_epi16(vav, vblo);  phi = mullo_epi16(vav, vbhi)
      acc[0] += cvtepi16_epi32(plo lo); acc[1] += ...(plo hi)
      acc[2] += cvtepi16_epi32(phi lo); acc[3] += ...(phi hi)
  ... then a second 32-wide unit covers columns j0+32..63 (NC=64 ⇒ n_vec=2)
  scalar j-tail (up to 31 cols) accumulated exactly
  fold acc[0..7] back into the c_accum row (int32, exact)
  ```
- `VWIDTH = 32` enforced (`#error` otherwise). Unaligned loads throughout
  (`_mm256_loadu_si256`) — no 32-byte alignment requirement; scratch is
  64-byte aligned but B rows inside it are j_span apart so aligned loads are
  intentionally not used.
- **Why j not k**: k-vectorization for one output needs a B transpose (extra
  pass) and yields 1 output per 32-element vector; j-vectorization yields 32
  outputs per vector (64 for two 32-byte halves of an NC=64 row) with the
  identical instruction chain, and no horizontal sum. The hsum
  (`hsum_epi32_avx2`) still exists and is exercised once per process by the
  AVX2 self-check before the fast path is trusted.
- **Runtime gating** (`matmul_int8_avx2` public entry):
  1. validate via `ie_validate_blocked_gemm`,
  2. if `__AVX2__` defined **and** `ie_has_avx2()` (CPUID + XCR0, cached)
     **and** the one-time `avx2_selftest()` passes → `matmul_avx2_compute`,
  3. else → `matmul_int8_blocked()` (bit-identical fallback, invisible to
     callers except by timing).
- `IE_AVX2_PROFILE` adds a per-call time + GOPS debug print (same interface
  as `IE_BLOCKED_PROFILE`).

## 5. `matmul_int8_blocked_threaded` — multi-threaded INT8 blocked GEMM

`src/matmul_multithreaded.c` + `src/thread_pool.c`.

- Validates once via `ie_validate_blocked_gemm`, then partitions **M into
  `num_threads` contiguous row bands**:
  `rows_per_thread = m / num_threads`, first `m % num_threads` bands get one
  extra row (cursor-based, no work dropped).
- One `task_t` per band (`TASK_MATMUL_BLOCK`), each running
  `matmul_int8_blocked_rows` on its slice with its **own scratch** — safe to
  call from any thread.
- No locks in the hot path: A/B read-only, C band-disjoint (row-major ⇒ no
  false sharing), pthread create/join pair each access (no explicit barriers).
- `num_threads == 1` → straight to the single-threaded blocked kernel (no
  pool overhead).
- Errors: pool/task alloc failure → `-3`; any `TASK_ERROR` → `-1`.
- **Documented scaling expectations (4C/8T, e.g. Ryzen 3 5300U)**: 1→2
  ~1.8x, 1→4 ~3.6x (near-linear on physical cores), 1→8 ~3.8–4.0x (SMT
  saturation, shared L3 bandwidth).
- Limitations (all documented in the source): per-call pool construction, no
  worker affinity, synchronous fork/join, no persistence, no task stealing.

## The thread pool

`src/thread_pool.c` — minimal *synchronous* pool:

- `thread_pool_create(n)` allocates `n` pthread slots + task-pointer array +
  mutex.
- `thread_pool_submit_task(pool, task)`: mutex-serialized enqueue; `-1` when
  full.
- `thread_pool_wait_all(pool)`: **creates one pthread per submitted task**,
  joins them all, collects `TASK_ERROR` statuses, resets the counter, returns
  `0`/`-1`. No persistent worker loops, no stealing — intentionally minimal.
- `thread_pool_free`, `thread_pool_num_threads`.

## Bit-identity summary

All INT8 kernels produce identical output for identical inputs because the
int32 accumulation can't overflow (k-bound guard). The FP32 scalar kernel is
the *tolerance reference*; the INT8 kernels are the *exact* engine.

## Where this is discussed further

- Tunables, cache analysis, perf profile, and profiling hooks in
  [07-build.md](07-build.md) (build flags) + the file headers.
- Measurement methodology and the blocaked/scalar/threaded/AVX2 table in
  [08-tools-benchmarks.md](08-tools-benchmarks.md).