#ifndef MATMUL_H_INCLUDED
#define MATMUL_H_INCLUDED

/*
 * matmul.h - dense matrix multiplication kernels for the INT8 engine.
 *
 * Convention: C[m x n] = alpha * (A[m x k] @ B[k x n]) + beta * C[m x n].
 * A, B and C must be 2-D row-major tensor_t views with shape[0] = rows and
 * shape[1] = columns; the dtype is FP32 for the scalar FP32 kernel and INT8/
 * INT32 for the quantized kernel.
 *
 * `transposeA`/`transposeB` select the trailing dimensions used as the
 * matmul inner dimension:
 *   transposeA == 0: A is m x k   |   transposeA == 1: A is k x m
 *   transposeB == 0: B is k x n   |   transposeB == 1: B is n x k
 *
 * RETURN CODES (all kernels):
 *   0  success
 *  -1  invalid tensor shapes (mismatched/oversized; see validate_gemm_shapes)
 *  -2  invalid config (num_threads out of [1, GEMM_MAX_THREADS], alpha/beta
 *      outside [0,1] for INT8 with integer storage, transpose not 0/1, ...)
 *  -3  allocation failure
 */

#include "tensor.h"

/* ---- GEMM variant selectors (for the future dispatcher) ---------------- */
#define GEMM_SCALAR_FP32   0   /* portable fp32 triple loop                  */
#define GEMM_SCALAR_INT8   1   /* portable int8 triple loop (all dtypes)     */
#define GEMM_BLOCKED_INT8  2   /* cache-blocked int8 kernels                 */
#define GEMM_AVX2_INT8     3   /* AVX2/vpmaddubsw int8 kernel (x86 runtime)  */

#define GEMM_MAX_THREADS   8

/* ---- quantized storage parameters ---------------------------------------- */
/*
 * quantization_params_t - affine quantization mapping
 *   real   = (q - zero_point) * scale
 *   q      = round((real / scale) + zero_point)
 * Per-tensor (single scale/zero-point) for inputs A, B and accumulator C.
 */
typedef struct {
    float    scale;      /* > 0 */
    int32_t  zero_point; /* int8 range [-128, 127] for qA/qB */
} quantization_params_t;

/* ---- GEMM configuration -------------------------------------------------- */
typedef struct {
    int  m, n, k;              /* C[m x n] = A[m x k] @ B[k x n]            */
    int  transposeA;           /* 0 or 1                                    */
    int  transposeB;           /* 0 or 1                                    */
    float alpha;               /* C = alpha*AB + beta*C                     */
    float beta;                /*                                         */
    int  num_threads;          /* 1 .. GEMM_MAX_THREADS                     */
} gemm_config_t;

/*
 * matmul_fp32_scalar - portable FP32 GEMM, C = alpha*A@B + beta*C.
 * All tensors must be DTYPE_FLOAT32. Returns 0 on success.
 */
int  matmul_fp32_scalar(tensor_t *A, tensor_t *B, tensor_t *C,
                        gemm_config_t config);

/*
 * matmul_int8_scalar - quantized GEMM with 32-bit accumulation.
 * A, B are INT8 with qA/qB (0 permitted only for fp32 fallback), C is
 * INT32 (accumulator) with qC applied on store. Returns 0 on success.
 */
int  matmul_int8_scalar(tensor_t *A, tensor_t *B, tensor_t *C,
                        quantization_params_t *qA, quantization_params_t *qB,
                        quantization_params_t *qC, gemm_config_t config);

/*
 * compute_gops - throughput of a completed gemm:
 *   gops = (2 * m * n * k) / time_seconds / 1e9
 * Guards against non-positive time (returns 0.0f).
 */
float compute_gops(int m, int n, int k, float time_seconds);

/*
 * validate_gemm_shapes - checks that A, B, C exist with 2-D shapes and
 * that the m/n/k implied by the shapes are consistent with the
 * transposes and with C. Returns 0 if everything is consistent
 * (== the code for "not invalid"), -1 otherwise.
 */
int validate_gemm_shapes(tensor_t *A, tensor_t *B, tensor_t *C,
                         int transposeA, int transposeB);

#endif /* MATMUL_H_INCLUDED */