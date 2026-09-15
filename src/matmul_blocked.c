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
 * the "A/B chunk fits the cache" analysis below no longer holds; such
 * calls must fall back to matmul_int8_scalar().
 *
 * ---- loop order ----------------------------------------------------------
 * The classic sketch iterates i_block -> k_block -> j_block with one MC x NC
 * accumulator tile. That ordering is only correct if the accumulator spans
 * the whole MC x N row band (so all j tiles finish their k-sweep before a
 * store), which contradicts the 16 KB tile budget below. This file instead
 * uses the equivalent i_block -> j_block -> k_block order: the k dimension
 * is the INNER block loop, the tile completes its full k-sweep in the int32
 * stack accumulator, and the finished tile is stored after the sweep.
 *   for each C tile [i_block, min(i_block+MC,m)) x [j_block, min(j_block+NC,n)):
 *       zero C_accum[MC*NC] (int32)
 *       for each k chunk [k_block, min(k_block+KC,k)):
 *           for i, j in tile:  for p in chunk:
 *               C_accum[i][j] += A[i][p] * B[p][j]
 *       store C_accum tile to C_out (FP32 dequant or INT8 requant)
 *
 * ---- working set / cache analysis ---------------------------------------
 * Tiles with the defaults below (Ryzen 3 5300U: 32 KB L1D, 512 KB L2/core):
 *   A chunk (MC x KC x 1 B)    64 x 512 = 32 KB    re-read once per j-tile
 *   B chunk (KC x NC x 1 B)   512 x  64 = 32 KB    re-read once per i-tile
 *   C_accum (MC x NC x 4 B)    64 x  64 = 16 KB    L1-hot across the k-sweep
 *   total                                    ~80 KB, fits the 512 KB L2
 * For one (i,j) tile the A/B k-chunks come from DRAM once and are then
 * re-served from L2 across the whole inner loop; the 16 KB C tile mostly
 * stays in L1 for the entire sweep.
 *
 * cache-friendly: A[i][p] walks a contiguous row segment as p advances;
 *                 B[p][j] touches one contiguous 64-byte span in j;
 *                 C_accum[i][j] rows are contiguous (and fully L1-resident).
 * cache-hostile:  the A+B chunk pair (64 KB) deliberately exceeds L1D, so
 *                 reuse relies on L2, not L1; on parts with tiny L2 the
 *                 inner re-reads degrade toward DRAM traffic. Transposed
 *                 operands (unsupported in v1) address their k elements one
 *                 full row width apart -- a single element per cache line,
 *                 the hostile case this file exists to avoid.
 *
 * ---- tunable parameters --------------------------------------------------
 * MC, KC and NC are plain #ifndef macros so they can be overridden on the
 * compiler command line (-DMC=... -DKC=... -DNC=...). The compile-time
 * checks below reject C_accum drafts larger than 64 KB (stack safety) and
 * non-positive tiles. Rule of thumb: keep MC*NC*4 in L1 and (MC+NC)*KC in
 * L2.
 */

#include "matmul.h"

#include <float.h>
#include <stdint.h>
#include <stdio.h>

#ifndef MC
#define MC 64
#endif
#ifndef KC
#define KC 512
#endif
#ifndef NC
#define NC 64
#endif

#if (MC < 1) || (KC < 1) || (NC < 1)
#error "MC, KC and NC must each be >= 1"
#endif
/* C_accum is a stack array: negative dimension -> compile error if > 64 KB */
typedef char ie_stack_c_accum_ok[(MC * NC * 4) <= (64 * 1024) ? 1 : -1];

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

int matmul_int8_blocked(tensor_t *A, tensor_t *B, tensor_t *C_out,
                        quantization_params_t *qA, quantization_params_t *qB,
                        quantization_params_t *qC_in,
                        quantization_params_t *qC_out,
                        gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;
    int out_is_int8;
    int i, j, p;
    int idx_a[2], idx_b[2], idx_c[2];
    int i_block, j_block, k_block;
    int i_max, j_max, k_max;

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
    out_is_int8 = (C_out->dtype == DTYPE_INT8);
    if (!out_is_int8 && C_out->dtype != DTYPE_FLOAT32) {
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
    if (out_is_int8 && qC_out->zero_point != 0) {
        return -2; /* INT8 requant path has no zero-point adjustment */
    }
    (void)qC_in; /* reserved for the INT32-accumulator path; unused in v1 */

    /* ---- compute C = Aq @ Bq in MC x NC tiles ------------------------ */
    for (i_block = 0; i_block < m; i_block += MC) {
        i_max = tile_end(i_block, MC, m);
        for (j_block = 0; j_block < n; j_block += NC) {
            int32_t c_accum[MC][NC];
            int i_span = i_max - i_block;
            int j_span = tile_end(j_block, NC, n) - j_block;

            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    c_accum[i][j] = 0;
                }
            }

            for (k_block = 0; k_block < k; k_block += KC) {
                k_max = tile_end(k_block, KC, k);

                for (i = 0; i < i_span; i++) {
                    for (j = 0; j < j_span; j++) {
                        int32_t sum = 0;

                        for (p = k_block; p < k_max; p++) {
                            idx_a[0] = i_block + i;
                            idx_a[1] = p;
                            idx_b[0] = p;
                            idx_b[1] = j_block + j;
                            sum += (int32_t)tensor_get_i8(A, idx_a) *
                                   (int32_t)tensor_get_i8(B, idx_b);
                        }
                        c_accum[i][j] += sum;
                    }
                }
            }

            /* store the finished tile: FP32 dequant or INT8 requant */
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
    return 0;
}