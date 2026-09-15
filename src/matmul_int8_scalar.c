/*
 * matmul_int8_scalar.c - portable scalar INT8 GEMM with 32-bit accumulation.
 *
 * Implements matmul_int8_scalar() declared in include/matmul.h.
 *
 * v1 contract (locked):
 *   - A and B are DTYPE_INT8 with symmetric per-tensor params qA/qB
 *     (scale finite and > 0, zero_point == 0); alpha is exactly 1.0 and
 *     beta exactly 0.0 (no FP32 C read-back through integer storage).
 *   - The dot product is accumulated in int32 and dequantized once per
 *     output element:
 *         out = (float)sum(qA[p] * qB[p]) * qA->scale * qB->scale
 *     with no output scaling and no zero-point adjustment.
 *   - C_out is DTYPE_FLOAT32 (dequantized result) or DTYPE_INT8
 *     (requantized through qC_out->scale; the same round-half-away/clamp
 *     policy as quantize.c, but with no zero-point adjustment).
 *   - qC_in is reserved for a future INT32-accumulator path; ignored here.
 *
 * Numerics:
 *   Every int8 product satisfies |a*b| <= 128*127 = 16256, so each
 *   accumulator is bounded by |sum| <= k * 16256. k is rejected when
 *   k > INT32_MAX / 16256, which makes int32 overflow impossible and keeps
 *   the pre-flight guard itself overflow-free (it never multiplies m, n, k
 *   together). Rounding is implemented in integer arithmetic (no libm),
 *   mirroring quantize.c.
 */

#include "matmul.h"

#include <float.h>
#include <stdint.h>
#include <stdio.h>

#define I8_WARN(...) fprintf(stderr, "[matmul_int8] " __VA_ARGS__)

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
 * value. The comparison windows (>127.5 / <= -128.5) keep round_away()
 * far from the int-cast overflow threshold.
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

int matmul_int8_scalar(tensor_t *A, tensor_t *B, tensor_t *C_out,
                       quantization_params_t *qA, quantization_params_t *qB,
                       quantization_params_t *qC_in,
                       quantization_params_t *qC_out,
                       gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;
    int tA = config.transposeA, tB = config.transposeB;
    int out_is_int8;
    int i, j, p;
    int idx_a[2], idx_b[2], idx_c[2];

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
    if (tA != 0 && tA != 1) {
        return -2;
    }
    if (tB != 0 && tB != 1) {
        return -2;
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
    if (validate_gemm_shapes(A, B, C_out, tA, tB) != 0) {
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
    {
        int eff_m = tA ? A->shape[1] : A->shape[0];
        int eff_k = tA ? A->shape[0] : A->shape[1];
        int eff_n = tB ? B->shape[0] : B->shape[1];
        if (eff_m != m || eff_k != k || eff_n != n) {
            return -1;
        }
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

    /* ---- compute C = (A q) @ (B q) ----------------------------------- */
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            int32_t sum = 0;

            for (p = 0; p < k; p++) {
                if (tA) {
                    idx_a[0] = p; /* A stored as k x m */
                    idx_a[1] = i;
                } else {
                    idx_a[0] = i; /* A stored as m x k */
                    idx_a[1] = p;
                }
                if (tB) {
                    idx_b[0] = j; /* B stored as n x k */
                    idx_b[1] = p;
                } else {
                    idx_b[0] = p; /* B stored as k x n */
                    idx_b[1] = j;
                }

                sum += (int32_t)tensor_get_i8(A, idx_a) *
                       (int32_t)tensor_get_i8(B, idx_b);
            }

            idx_c[0] = i;
            idx_c[1] = j;
            {
                float real = (float)sum * qA->scale * qB->scale;

                if (out_is_int8) {
                    int clipped = 0;
                    int q = requant_int8(real, qC_out->scale, &clipped);
                    if (clipped != 0) {
                        I8_WARN("C[%d][%d] = %.9g requantized to %d\n",
                                i, j, real, q);
                    }
                    tensor_set_i8(C_out, idx_c, (int8_t)q);
                } else {
                    tensor_set_f32(C_out, idx_c, real);
                }
            }
        }
    }
    return 0;
}