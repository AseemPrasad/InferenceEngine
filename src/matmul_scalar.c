/*
 * matmul_scalar.c - portable scalar FP32 GEMM, shape validation, and
 * throughput helper.
 *
 * Implements the scalar path declared in include/matmul.h:
 *   - matmul_fp32_scalar():  C = alpha * A @ B + beta * C, row-major FP32,
 *                            double accumulation (matches NumPy allclose
 *                            within 1e-5 relative tolerance).
 *   - validate_gemm_shapes(): shape/layout consistency check.
 *   - compute_gops():         post-benchmark throughput.
 *
 * Numerics:
 *   The inner dot product is accumulated in `double`; the product alpha*sum
 *   and the beta*C contribution are also computed in double before the final
 *   float store. This keeps scalar results at what IEEE double rounding gives
 *   for one 2*flops pass, comfortably under the 1e-5 relative target.
 */

#include "matmul.h"

#include <stdint.h>

/* ------------------------------------------------------------------ */
/* shape validation                                                    */
/* ------------------------------------------------------------------ */

int validate_gemm_shapes(tensor_t *A, tensor_t *B, tensor_t *C,
                         int transposeA, int transposeB)
{
    int m, n, kA, kB;

    if (A == NULL || B == NULL || C == NULL) {
        return -1;
    }
    if (A->ndim != 2 || B->ndim != 2 || C->ndim != 2) {
        return -1;
    }
    if (A->shape[0] < 1 || A->shape[1] < 1 ||
        B->shape[0] < 1 || B->shape[1] < 1 ||
        C->shape[0] < 1 || C->shape[1] < 1) {
        return -1;
    }

    /* effective A: m x k */
    if (transposeA) {
        m  = A->shape[1];
        kA = A->shape[0];
    } else {
        m  = A->shape[0];
        kA = A->shape[1];
    }

    /* effective B: k x n */
    if (transposeB) {
        n  = B->shape[0];
        kB = B->shape[1];
    } else {
        kB = B->shape[0];
        n  = B->shape[1];
    }

    if (kA != kB) {
        return -1; /* inner dimensions disagree */
    }
    if (C->shape[0] != m || C->shape[1] != n) {
        return -1; /* C must be m x n */
    }

    return 0;
}

/* ------------------------------------------------------------------ */
/* throughput helper                                                   */
/* ------------------------------------------------------------------ */

float compute_gops(int m, int n, int k, float time_seconds)
{
    double flops;

    if (time_seconds <= 0.0f) {
        return 0.0f;
    }
    flops = 2.0 * (double)m * (double)n * (double)k;
    return (float)(flops / (double)time_seconds / 1.0e9);
}

/* ------------------------------------------------------------------ */
/* scalar FP32 GEMM                                                    */
/* ------------------------------------------------------------------ */

int matmul_fp32_scalar(tensor_t *A, tensor_t *B, tensor_t *C,
                       gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;
    int tA = config.transposeA, tB = config.transposeB;
    double alpha = (double)config.alpha, beta = (double)config.beta;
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

    /* ---- validate tensor shapes -------------------------------------- */
    if (validate_gemm_shapes(A, B, C, tA, tB) != 0) {
        return -1;
    }
    if (A->dtype != DTYPE_FLOAT32 || B->dtype != DTYPE_FLOAT32 ||
        C->dtype != DTYPE_FLOAT32) {
        return -1; /* FP32 kernel requires FP32 storage */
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

    /* ---- compute C = alpha * A @ B + beta * C ------------------------ */
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            double sum = 0.0;

            /* alpha == 0: A @ B contributes nothing; skip the k-loop */
            if (alpha != 0.0) {
                for (p = 0; p < k; p++) {
                    float a_val, b_val;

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

                    a_val = tensor_get_f32(A, idx_a);
                    b_val = tensor_get_f32(B, idx_b);
                    sum += (double)a_val * (double)b_val;
                }
            }

            idx_c[0] = i;
            idx_c[1] = j;
            if (beta == 0.0) {
                /* pure-output GEMM: never read C back (keeps the result
                 * value-defined for memory checkers) */
                tensor_set_f32(C, idx_c, (float)(alpha * sum));
            } else {
                tensor_set_f32(C, idx_c,
                               (float)(alpha * sum +
                                       beta * (double)tensor_get_f32(C, idx_c)));
            }
        }
    }
    return 0;
}