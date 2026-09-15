# 03 — Numerics Contract

This is the heart of the engine's correctness story. Everything about the INT8
path is engineered around a single invariant: **the int32 accumulator cannot
overflow**, which makes every kernel variant bit-identical for the same inputs,
and lets the test suite assert exact equality (`memcmp`) instead of tolerance.

## Quantization scheme (v1)

Affine mapping (from `include/quantization.h`):

```
q = round((x - zero_point) / scale)      clamped to [-128, 127]
x = q * scale + zero_point
```

Two schemes are implemented:

| Scheme | scale | zero_point | Use in v1 |
|--------|-------|-----------|-----------|
| `QUANT_SYMMETRIC` (default) | `max(|min|,|max|) / 127` | `0` | **Only scheme the matmul contract accepts** for A/B operands |
| `QUANT_ASYMMETRIC` | `(max - min) / 255` | `round(min + 128*scale)` | Implemented in `quantize.c`; reserved for future paths (not accepted by the INT8 GEMM kernel in v1) |

Symmetric is the v1 default because:
1. Weights are naturally zero-centered — symmetric wastes no int8 range.
2. `zero_point == 0` removes a per-element add/subtract from the GEMM inner
   loop; the accumulator is exactly `sum(Aq[p] * Bq[p])`.
3. It's the only scheme the v1 matmul contract accepts for A/B.
4. Constant/all-zero data → `scale = 1.0`, `zero_point = 0` (everything maps
   to `q = 0` exactly).

Rounding is **round-half-away-from-zero**, implemented with integer arithmetic
in `src/quantize.c` (no libm). Every out-of-range value is **clamped** to
`[-128,127]`, counted, and logged — never silently truncated. NaN / ±Inf are
rejected with a warning and `-1`.

## Error metrics (quantization.h)

- `MAE = mean(|original - dequantized|)`
- `MSE = mean((original - dequantized)^2)`
- relative error `= MAE / mean(|original|)`
- `measure_quantization_error()` also warns for elements with >1% relative
  round-trip error.

Per-element quantization error is bounded by `0.5 * scale` (half a quantum).

## The int32 accumulation invariant

In `matmul_int8_*`:

- Both A and B must be `DTYPE_INT8` with symmetric params: `scale > 0`
  (finite), `zero_point == 0`.
- `alpha` must be exactly `1.0f`, `beta` exactly `0.0f` (integer storage has
  no FP32 C read-back and no alpha/beta scaling in v1).
- Every `|a*b| <= 128*127 = 16256`, so each exact int32 accumulator is bounded
  by `k * 16256`.
- The engine rejects `k > INT32_MAX / 16256` (≈ 132,104) with `-2` before any
  integer work runs. This makes **int32 overflow impossible by construction**,
  and therefore **any summation order produces the identical int32 result**:
  - scalar: `i -> j -> k` in-order dot
  - blocked: tiled `i -> j -> k` chunks, `k` in KC-sized chunks
  - AVX2: 8-lane int32 accumulators over 32-wide j slices, folded back per row
  - threaded: row bands, each running the blocked kernel

Since the dequantization `(float)sum * qA->scale * qB->scale` applied per
output element is a single multiply that does not depend on summation order,
**all four kernels produce bit-identical FP32 (and bit-identical INT8
requantized) output for identical inputs.** That is the property the tests in
`test_matmul_avx2.c`, `test_matmul_blocked.c`, `test_matmul_threaded.c` and
`test_all_correctness.c` rely on.

> Note on the FP32 scalar kernel: `matmul_fp32_scalar` is a *float* kernel —
> it accumulates in `double` (matching NumPy `allclose` within 1e-5 relative),
> so it is *not* bit-locked to anything. It is the *reference* the INT8 kernels
> are compared against at tolerance.

## Dequantization / requantization

- FP32 output path: `out = (float)int32_accum * qA->scale * qB->scale`
  (one multiply, no output scaling, no zero-point adjustment).
- INT8 output path (`C_out` dtype INT8): `q = round(real / qC_out->scale)`
  clamped to `[-128,127]`, zero-point must be `0` (no adjustment). Uses the
  same `requant_int8` helper in every kernel (scalar/blocked/AVX2), so the
  rounding is bit-identical across kernels.
- `qC_in` is reserved for a future INT32-accumulator path; v1 accepts (and
  ignores) any value/NULL.

## The blocked-kernel contract details

- `transposeA == transposeB == 0` ONLY (else `-2`). A transposed operand
  strides k by a full row width → one element per cache line → destroys the
  KC working-set bound. Callers needing transposes use `matmul_int8_scalar`.
- Cache-budget validation happens twice:
  - **at compile time**: `#error` if `C_accum (MC*NC*4) > L1` or the tile
    working set `((MC+NC)*KC + MC*NC*4) > L2`;
  - **at kernel entry**: defensive `-2` (keeps behavior safe if tunables ever
    go dynamic).
- `matmul_int8_blocked_rows` is the internal row-parameterized compute core;
  callers must pre-validate (the threaded entry calls
  `ie_validate_blocked_gemm` once, then splits M into bands).

## The AVX2 kernel specifics

- Vectorized along the **store (j) dimension**: each 32-byte B row-chunk feeds
  4 × 8-lane int32 accumulators → 32 output columns per chunk; two chunks
  cover an NC=64 tile row. There is **no k-vectorization** for a single output
  element — the classic sketch requires a B transpose (extra pass) and yields
  1 output per 32-element vector; j-vectorization yields 32 outputs per vector
  with the same `cvtepi8_epi16 → mullo_epi16 → cvtepi16_epi32 → add_epi32`
  chain (see `matmul_avx2.c` header for the full lane-layout diagram).
- j-tail (`j_span % 32 != 0`) falls to a scalar loop (exact int32, still
  bit-identical). k-remainders handled by plain loop bounds (A factor enters
  as a broadcast scalar), so there is no "vector K tail".
- `_mm256_loadu_si256` is used (unaligned loads) — A/B storage never needs
  32-byte alignment.
- **Runtime gating**: compiled only with `__AVX2__`; at runtime requires
  `ie_has_avx2()` (CPUID + XCR0, cached) AND a one-time hsum self-check;
  otherwise degrades to `matmul_int8_blocked()` which is bit-identical, so the
  fallback is invisible to callers except by timing.

## Numerics in the tiny model

`models/tiny_model.c` (8-16-16-10 MLP, all layers symmetric, single-batch):

- Weights: synthetic int8 in `[-8, 7]`, `qW.scale = 8/127` ⇒ real weights
  bounded `|w| <= ~0.5`.
- Activation scale: **`1/128` on every layer** (uniform). This matches the
  actual hidden magnitudes (fc2 ~0.3, fc3 ~0.7 for realistic inputs). The
  earlier widening scheme (`1/128 → 1/16 → 1/2`) split fc3 activations around
  a 0.5 step against ~0.5 values, wasting accuracy; the uniform 1/128 makes
  the INT8 path track an FP32 reference to <5% relative error with no overflow.
- Worst-case int32 accumulation = `k * (127*8) ≈ 16256` per element — fits
  int32 with room to spare; k=16 here.
- Bias: small FP32 in `[-0.1, 0.1)` per output column.
- Clamping is bounded and rare (a handful per 20-sample batch), only clipping
  |fc2| activations above ~0.99.
- Inputs are deterministic (xorshift32) bounded to `[-0.9, 0.9]` in
  `benchmark_inference.c` so fc1 with qA_in=1/128 stays inside `[-115,115]`
  ints: no int8 clamp is ever logged; the INT8 output stays exactly comparable.

## Error analysis (design expectations)

- Per-element: `|x - dequant(x)| <= 0.5 * scale`.
- `quantize_tensor_f32_to_int8` returns the **number of clipped elements**
  (0 = clean); those are logged with a warning.
- The <5% relative-error budget is verified in `test_all_correctness` and
  `inference_benchmark` (§accuracy section) against the FP32 reference.
  Measured: **1.3% relative L1 → 98.7% accuracy** (Phase 9 gate, 20-sample
  batch) — see [10-results.md](10-results.md).

## Where the "bit-identical" promise is tested

- `test_matmul_blocked.c`: blocked vs scalar (bit-for-bit, FP32 + INT8 out)
  + vs exact int64 dot-product reference.
- `test_matmul_avx2.c`: AVX2 vs blocked (memcmp) on edge values, sub-tile
  shapes, j-tail widths, tile remainders, benchmark sizes.
- `test_matmul_threaded.c`: threaded vs single-threaded at {1,2,4,8} threads,
  zero-row bands (`m < num_threads`), tile remainders in m/n/k.
- `test_matmul_int8_scalar.c`: scalar vs exact int64 reference + full
  quantize→GEMM→dequantize pipeline vs FP32 path.
- `test_inference.c`: threaded and single-threaded `model_infer` bit-identical.

See [09-testing-validation.md](09-testing-validation.md) for the full test
matrix.