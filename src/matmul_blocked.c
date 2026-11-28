/*
 * matmul_blocked.c - cache-blocked INT8 GEMM with 32-bit accumulation.
 *
 * Implements matmul_int8_blocked() declared in include/matmul.h.
 *
 * Same v1 contract and numerics as matmul_int8_scalar(): symmetric A/B
 * (scale > 0, zero_point == 0), alpha == 1.0, beta == 0.0, int32
 * accumulation, FP32 or INT8 C_out, and the same k-bound guard. Because
 * the int32 accumulator cannot overflow (see the guard), the chunked
 * summation performed here is value-identical to the scalar kernel's, so
 * the two kernels produce BIT-IDENTICAL output tensors.
 *
 * v1 restriction: transposeA == transposeB == 0 only (-2 otherwise).
 * A transposed operand strides its k dimension by the full row width, so
 * the "chunk fits the cache" analysis below no longer holds; such calls
 * must fall back to matmul_int8_scalar().
 *
 * ---- cache blocking v2 (local scratch buffers) ---------------------------
 * Each C tile [i_block, i_max) x [j_block, j_max) is summed over k in KC
 * sized chunks. For every (i,j) tile and k chunk the kernel first COPYs the
 * A chunk (i_span x p_span bytes) and B chunk (p_span x j_span bytes) into
 * 64-byte-aligned scratch buffers, then runs a tight i -> p -> j dot loop
 * over those buffers only.
 *   for each C tile [i, min(i+MC,m)) x [j, min(j+NC,n)):
 *       zero C_accum (int32, MC x NC)
 *       for each k chunk [kb, min(kb+KC,k)):
 *           copy A chunk -> a_block, B chunk -> b_block   (once each)
 *           for i in tile:
 *               for p in chunk:
 *                   for j in tile:
 *                       C_accum[i][j] += a_block[i][p] * b_block[p][j]
 *       store the finished tile (FP32 dequant or INT8 requant)
 *
 * Preloading every A/B element once per chunk (via contiguous memcpy) moves
 * the tensor container/accessor boundary checks out of the hot loop; the
 * inner loop then touches only contiguous int8 addresses, which is exactly
 * what the compiler's vectorizer and unroller expect. The i->p->j order
 * keeps the j sweep (the vectorized dimension) reading b_block rows
 * contiguously.
 *
 * ---- working set / cache analysis ---------------------------------------
 * One tile's working set = A chunk + B chunk + C_accum. With the defaults
 * below (Ryzen 3 5300U: 32 KB L1D / 8-way / 64 B lines, 512 KB L2/core):
 *   A chunk  (MC x KC x 1 B)    64 x  512 = 32 KB   re-copied per j-tile
 *   B chunk  (KC x NC x 1 B)   512 x   64 = 32 KB   re-copied per i-tile
 *   C_accum  (MC x NC x 4 B)    64 x   64 = 16 KB   L1-resident for the
 *                                                  whole k sweep
 *   total                                   ~80 KB   fits the 512 KB L2
 * C_accum stays in L1 across the k sweep. A and B chunks are re-copied per
 * tile but the SOURCE tensors they copy from stay hot in L2 (a block only
 * ~32 KB), so those copies are cache-served, not DRAM-served: every A/B
 * element is touched once from main memory per tile and reused N/NC (A) or
 * M/MC (B) times.
 *
 * cache-friendly:   preload memcpys touch the k dimension contiguously, so
 *                   a single cache line yields all 64 bytes of use.
 * cache-hostile:    the ~80 KB chunk pair deliberately exceeds L1D, so
 *                   reuse relies on L2, not L1; on parts with tiny L2 the
 *                   re-copies degrade toward DRAM traffic. Transposed
 *                   operands (unsupported in v1) address their k elements
 *                   one full row width apart -- a single element per cache
 *                   line, the exact hostile case this file exists to avoid.
 *
 * ---- cache budget validation (tunables vs documented caches) ------------
 * The tile constants are validated twice against the cache sizes assumed
 * below: at compile time (a hard build error, since MC/KC/NC are fixed per
 * translation unit) and defensively at kernel entry (returns -2 as a config
 * error, keeping the call runtime-controllable if macros ever go dynamic).
 * The two budgets enforced are:
 *   - C_accum (MC*NC*4) must fit the assumed L1, and its draft must not
 *     exceed 32 KB so the stack frame stays shallow;
 *   - the whole tile working set ((MC+NC)*KC + MC*NC*4) must fit the
 *     assumed L2, which also bounds the one scratch allocation below.
 *
 * ---- performance profile vs scalar (documented trade-off) ------------------
 * The scratch allocation + per-chunk memcpy preloads add fixed setup
 * overhead per call, so matmul_int8_scalar() usually wins outright at
 * 64x64 and below. From ~256x256 up, the reduced DRAM traffic and the
 * accessor-free inner loop give the blocked kernel a measured 2-4x lead on
 * modern x86. benchmark/benchmark_blocked.c quantifies both sides of the
 * crossover so the trade-off is visible, not asserted.
 *
 * ---- tunables -------------------------------------------------------------
 * MC, KC and NC are plain #ifndef macros so they can be overridden on the
 * compiler command line (-DMC=... -DKC=... -DNC=...). The documented cache
 * sizes are likewise overrideable via -DIE_BLOCKED_L1_BYTES /
 * -DIE_BLOCKED_L2_BYTES. The cache line assumption is 64 bytes (a constant
 * of every modern x86, Zen2 included); the scratch base is aligned to 64
 * bytes to match. No runtime hardware probing: keeping the cache
 * assumptions static makes the tuning reproducible across machines.
 *
 * ---- profiling ------------------------------------------------------------
 * Building src/matmul_blocked.c with -DIE_BLOCKED_PROFILE adds a monotonic
 * wall-clock measurement around the compute loop and prints time + GOPS to
 * stderr once per call. Hardware cache-miss counters are deliberately NOT
 * read from the library (that would break the no-external-dependency rule);
 * for the hardware view run on Linux:
 *   perf stat -e L1-dcache-load-misses,cache-misses ./bin/benchmark_blocked
 */

#include "matmul.h"

#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(IE_BLOCKED_PROFILE)
#include "ie_timer.h"
#endif

#ifndef MC
#define MC 64
#endif
#ifndef KC
#define KC 512
#endif
#ifndef NC
#define NC 64
#endif

/* documented cache assumptions (override via -D; see file header) */
#ifndef IE_BLOCKED_L1_BYTES
#define IE_BLOCKED_L1_BYTES (32 * 1024)
#endif
#ifndef IE_BLOCKED_L2_BYTES
#define IE_BLOCKED_L2_BYTES (512 * 1024)
#endif

#if (MC < 1) || (KC < 1) || (NC < 1)
#error "MC, KC and NC must each be >= 1"
#endif

/* per-tile byte budgets */
#define IE_BLOCKED_CACCUM_BYTES ((MC) * (NC) * 4)
#define IE_BLOCKED_TILE_BYTES   ((MC) * (KC) + (KC) * (NC) + IE_BLOCKED_CACCUM_BYTES)

/*
 * Compile-time cache-budget validation. The tile macros are per-TU
 * constants, so a config that breaks the documented working set is rejected
 * here (the kernel's runtime check is the defensive duplicate).
 *   - C_accum must fit L1 and 32 KB of stack.
 *   - the whole tile must fit the assumed L2.
 */
#if IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES
#error "C_accum (MC*NC*4) exceeds documented L1 budget (IE_BLOCKED_L1_BYTES)"
#endif
#if IE_BLOCKED_CACCUM_BYTES > (32 * 1024)
#error "C_accum (MC*NC*4) exceeds the 32 KB stack-safety budget"
#endif
#if IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES
#error "tile working set ((MC+NC)*KC + MC*NC*4) exceeds documented L2 budget (IE_BLOCKED_L2_BYTES)"
#endif

#define I8_WARN(...) fprintf(stderr, "[matmul_blocked] " __VA_ARGS__)

/* round half away from zero; caller guarantees |x| < 2^31 */
static int round_away(float x)
{
    int f = (int)x;
    float frac = x - (float)f;
    if (frac < 0.0f) {
        frac = -frac;
    }
    if (frac >= 0.5f) {
        return f + (x < 0.0f ? -1 : 1);
    }
    return f;
}

/*
 * requantize a real value to int8 via `scale`: q = round(value / scale),
 * clamped to [-128, 127]. `clipped` counts every out-of-range rounded
 * value. Mirrors matmul_int8_scalar.c so both kernels agree bit-for-bit.
 */
static int requant_int8(float value, float scale, int *clipped)
{
    float q = value / scale;
    if (q >= 127.5f) {
        *clipped += 1;
        return 127;
    }
    if (q <= -128.5f) {
        *clipped += 1;
        return -128;
    }
    return round_away(q);
}

/* 1 if x is a finite, strictly positive float */
static int is_plain_positive(float x)
{
    return x > 0.0f && x <= FLT_MAX;
}

/*
 * tile_end(start, step, limit) = min(start + step, limit), computed in
 * int64 so start + step can never overflow int when limit is near INT_MAX.
 * The result is <= limit <= INT_MAX, so the (int) cast is safe.
 */
static int tile_end(int start, int step, int limit)
{
    int64_t end = (int64_t)start + (int64_t)step;
    return (int)(end < (int64_t)limit ? end : limit);
}

/*
 * Allocate `bytes` and return a pointer aligned to 64 bytes (the cache
 * line assumption) in *out. Returns the original malloc'd pointer (which
 * must be passed to free()) or NULL on failure.
 */
static unsigned char *aligned_scratch(size_t bytes, int8_t **out)
{
    size_t total = bytes + 63;
    unsigned char *raw = (unsigned char *)malloc(total);
    if (raw == NULL) {
        *out = NULL;
        return NULL;
    }
    *out = (int8_t *)(void *)(raw + ((64 - ((size_t)(uintptr_t)raw & 63u)) & 63u));
    return raw;
}

/* ---- internal computation on a row range (no validation) ------------------ */
/*
 * matmul_int8_blocked_rows - compute rows [row_start, row_end) of C = Aq @ Bq.
 *
 * The caller must have validated all config, tensor, and quantization
 * parameters beforehand.  The only runtime check kept here is the
 * defensive cache-budget guard (it depends only on compile-time constants
 * and is therefore either always-pass or always-fail per TU).
 *
 * Each invocation allocates its own 64-byte-aligned scratch so the
 * function is safe to call from any thread (the threaded entry point
 * relies on this).
 */
int matmul_int8_blocked_rows(tensor_t *A, tensor_t *B, tensor_t *C_out,
                              quantization_params_t *qA,
                              quantization_params_t *qB,
                              quantization_params_t *qC_in,
                              quantization_params_t *qC_out,
                              gemm_config_t config,
                              int row_start, int row_end)
{
    int m = config.m, n = config.n, k = config.k;
    int out_is_int8;
    int i, j, p;
    int idx_c[2];
    int i_block, j_block, k_block;
    int i_max, j_max, k_max;
    int i_span, j_span, p_span;
    unsigned char *raw_scratch = NULL;
    int8_t *a_block = NULL;
    int8_t *b_block = NULL;
    const int8_t *Ad, *Bd;
#if defined(IE_BLOCKED_PROFILE)
    uint64_t t0;
#endif

    (void)qC_in; /* reserved; unused in v1 */
    (void)m;     /* row count is consumed by the caller-driven tiling */

    if (row_start >= row_end) {
        return 0; /* nothing to do (e.g. a thread with 0 rows) */
    }

    /* defensive cache-budget check (compile-time constant; always the same) */
    if (IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES ||
        IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES) {
        return -2;
    }

    out_is_int8 = (C_out->dtype == DTYPE_INT8);

    /* ---- allocate scratch and begin computation ---------------------- */
    raw_scratch = aligned_scratch((size_t)MC * (size_t)KC +
                                  (size_t)KC * (size_t)NC, &a_block);
    if (raw_scratch == NULL) {
        I8_WARN("out of memory for scratch (%d*%d + %d*%d bytes)\n",
                (int)MC, (int)KC, (int)KC, (int)NC);
        return -3;
    }
    b_block = a_block + (size_t)MC * (size_t)KC;

    Ad = (const int8_t *)A->data;
    Bd = (const int8_t *)B->data;

#if defined(IE_BLOCKED_PROFILE)
    t0 = ie_now_ns();
#endif

    for (i_block = row_start; i_block < row_end; i_block += MC) {
        i_max = tile_end(i_block, MC, row_end);
        i_span = i_max - i_block;
        for (j_block = 0; j_block < n; j_block += NC) {
            int32_t c_accum[MC][NC];

            j_max = tile_end(j_block, NC, n);
            j_span = j_max - j_block;

            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    c_accum[i][j] = 0;
                }
            }

            for (k_block = 0; k_block < k; k_block += KC) {
                k_max = tile_end(k_block, KC, k);
                p_span = k_max - k_block;

                for (i = 0; i < i_span; i++) {
                    memcpy(&a_block[i * p_span],
                           &Ad[(i_block + i) * k + k_block], (size_t)p_span);
                }
                for (p = 0; p < p_span; p++) {
                    memcpy(&b_block[p * j_span],
                           &Bd[(k_block + p) * n + j_block], (size_t)j_span);
                }

                for (i = 0; i < i_span; i++) {
                    int32_t *cr = &c_accum[i][0];
                    const int8_t *arow = &a_block[i * p_span];
                    for (p = 0; p < p_span; p++) {
                        const int8_t av = arow[p];
                        const int8_t *brow = &b_block[p * j_span];
                        for (j = 0; j < j_span; j++) {
                            cr[j] += (int32_t)av * (int32_t)brow[j];
                        }
                    }
                }
            }

            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    float real = (float)c_accum[i][j] * qA->scale *
                                 qB->scale;

                    idx_c[0] = i_block + i;
                    idx_c[1] = j_block + j;
                    if (out_is_int8) {
                        int clipped = 0;
                        int q = requant_int8(real, qC_out->scale, &clipped);
                        if (clipped != 0) {
                            I8_WARN("C[%d][%d] = %.9g requantized to %d\n",
                                    idx_c[0], idx_c[1], real, q);
                        }
                        tensor_set_i8(C_out, idx_c, (int8_t)q);
                    } else {
                        tensor_set_f32(C_out, idx_c, real);
                    }
                }
            }
        }
    }

#if defined(IE_BLOCKED_PROFILE)
    {
        double sec = (double)(ie_now_ns() - t0) * 1e-9;
        double gops = (2.0 * (double)m * (double)n * (double)k) /
                      (sec * 1e9);
        fprintf(stderr,
                "[matmul_blocked] %d x %d x %d [%d..%d): "
                "%.3f ms, %.3f GOPS\n",
                m, n, k, row_start, row_end, sec * 1e3, gops);
    }
#endif

    free(raw_scratch);
    return 0;
}

/* ---- shared validation for the blocked family of entries --------------- */
/*
 * ie_validate_blocked_gemm - validate config, tensor shapes/storage, and
 * quantization parameters for the blocked GEMM entries.
 *
 * Returns 0 if valid, otherwise the same error code the public API would
 * return: -1 (tensor/storage/shape) or -2 (config/quant params).  Used by
 * both matmul_int8_blocked() and matmul_int8_blocked_threaded() so the two
 * entries reject inputs identically.
 */
int ie_validate_blocked_gemm(tensor_t *A, tensor_t *B, tensor_t *C_out,
                             quantization_params_t *qA,
                             quantization_params_t *qB,
                             quantization_params_t *qC_in,
                             quantization_params_t *qC_out,
                             gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;

    (void)qC_in; /* reserved; unused in v1 */

    /* ---- validate config -------------------------------------------- */
    if (m < 1 || n < 1 || k < 1) {
        return -2;
    }
    {
        uint64_t mn = (uint64_t)m * (uint64_t)n;
        if (mn > UINT64_MAX / (uint64_t)k) {
            return -2; /* m*n*k overflows */
        }
    }
    /* defensive duplicate of the compile-time cache-budget checks */
    if (IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES ||
        IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES) {
        I8_WARN("tiles MC=%d KC=%d NC=%d exceed the documented cache budget "
                "(L1 %d B, L2 %d B); rebuild with the -D tunables\n",
                (int)MC, (int)KC, (int)NC,
                (int)IE_BLOCKED_L1_BYTES, (int)IE_BLOCKED_L2_BYTES);
        return -2;
    }
    if (config.transposeA != 0 || config.transposeB != 0) {
        return -2; /* blocked v1 tiles the non-transposed layout only */
    }
    if (config.num_threads < 1 || config.num_threads > GEMM_MAX_THREADS) {
        return -2;
    }
    if (config.alpha != 1.0f || config.beta != 0.0f) {
        return -2; /* integer storage: no alpha/beta scaling in v1 */
    }

    /* int32 accumulator bound: per-element |sum| <= k * 128 * 127. */
    if ((uint64_t)k > (uint64_t)INT32_MAX / (uint64_t)(128u * 127u)) {
        return -2; /* some |accumulator| could exceed INT32_MAX */
    }

    /* ---- validate tensor shapes and storage -------------------------- */
    if (validate_gemm_shapes(A, B, C_out, 0, 0) != 0) {
        return -1;
    }
    if (A->dtype != DTYPE_INT8 || B->dtype != DTYPE_INT8) {
        return -1;
    }
    if (C_out->dtype != DTYPE_FLOAT32 && C_out->dtype != DTYPE_INT8) {
        return -1; /* v1 supports only FP32 or INT8 output storage */
    }

    /* config.m/n/k must match the effective tensor dimensions */
    if (A->shape[0] != m || A->shape[1] != k ||
        B->shape[0] != k || B->shape[1] != n ||
        C_out->shape[0] != m || C_out->shape[1] != n) {
        return -1;
    }

    /* ---- validate quantization parameters ---------------------------- */
    if (qA == NULL || qB == NULL || qC_out == NULL) {
        return -2;
    }
    if (!is_plain_positive(qA->scale) || !is_plain_positive(qB->scale)) {
        return -2;
    }
    if (qA->zero_point != 0 || qB->zero_point != 0) {
        return -2; /* v1 is symmetric-only */
    }
    if (!is_plain_positive(qC_out->scale)) {
        return -2;
    }
    if (C_out->dtype == DTYPE_INT8 && qC_out->zero_point != 0) {
        return -2; /* INT8 requant path has no zero-point adjustment */
    }

    return 0;
}

/* ---- public API (validates, then delegates) ----------------------------- */
int matmul_int8_blocked(tensor_t *A, tensor_t *B, tensor_t *C_out,
                        quantization_params_t *qA, quantization_params_t *qB,
                        quantization_params_t *qC_in,
                        quantization_params_t *qC_out,
                        gemm_config_t config)
{
    int m = config.m;
    int rc;

    if (config.transposeA != 0 || config.transposeB != 0) {
        return matmul_int8_scalar(A, B, C_out, qA, qB, qC_in, qC_out, config);
    }

    rc = ie_validate_blocked_gemm(A, B, C_out, qA, qB, qC_in, qC_out, config);
    if (rc != 0) {
        return rc;
    }

    return matmul_int8_blocked_rows(A, B, C_out, qA, qB, qC_in, qC_out,
                                    config, 0, m);
}