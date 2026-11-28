#ifndef MATMUL_H_INCLUDED
#define MATMUL_H_INCLUDED

/*
 * matmul.h - dense matrix multiplication kernels for the INT8 engine.
 *
 * Convention: C[m x n] = alpha * (A[m x k] @ B[k x n]) + beta * C[m x n].
 * A, B and C must be 2-D row-major tensor_t views with shape[0] = rows and
 * shape[1] = columns; the dtype is FP32 for the scalar FP32 kernel and INT8
 * for the quantized kernel (C_out is FP32 or INT8, see the INT8 contract).
 *
 * `transposeA`/`transposeB` select the trailing dimensions used as the
 * matmul inner dimension:
 *   transposeA == 0: A is m x k   |   transposeA == 1: A is k x m
 *   transposeB == 0: B is k x n   |   transposeB == 1: B is n x k
 *
 * RETURN CODES (all kernels):
 *   0  success
 *  -1  invalid tensor shapes (mismatched/oversized; see validate_gemm_shapes)
 *  -2  invalid config: k > 132,104 (mathematical INT32 accumulator overflow limit),
 *      num_threads out of [1, GEMM_MAX_THREADS], transpose not 0/1,
 *      or INT8 alpha/beta not exactly 1.0/0.0.
 *  -3  allocation failure
 */

#include "tensor.h"
#include "quantization.h"

/* ---- GEMM variant selectors (for the future dispatcher) ---------------- */
#define GEMM_SCALAR_FP32   0   /* portable fp32 triple loop                  */
#define GEMM_SCALAR_INT8   1   /* portable int8 triple loop (all dtypes)     */
#define GEMM_BLOCKED_INT8  2   /* cache-blocked int8 kernel (i->j->k tiles)  */
#define GEMM_AVX2_INT8     3   /* AVX2/vpmaddubsw int8 kernel (x86 runtime)  */

#define GEMM_MAX_THREADS   8

/* ---- quantized storage parameters ---------------------------------------- */
/*
 * quantization_params_t (scale, zero_point, scheme, calibration range) is
 * defined in quantization.h; the int8 kernels consume per-tensor parameters
 * for the A/B inputs and the requantization of the C_out result.
 */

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
 *
 * v1 contract (locked):
 *   - A and B must be DTYPE_INT8 with symmetric params: qA/qB scales finite
 *     and > 0, zero_point == 0 for both.
 *   - alpha must be exactly 1.0f and beta exactly 0.0f (integer storage has
 *     no FP32 C read-back and no alpha/beta scaling in v1).
 *   - The dot product is accumulated in int32 and dequantized once per
 *     output element:
 *         out = (float)sum(A_q[p] * B_q[p]) * qA->scale * qB->scale
 *     with no output scaling and no zero-point adjustment.
 *   - C_out is DTYPE_FLOAT32 (dequantized) or DTYPE_INT8 (requantized via
 *     qC_out->scale: round-half-away from zero, clamped to [-128,127] and
 *     logged; no zero-point adjustment, so qC_out->zero_point must be 0).
 *   - qC_in is reserved for the future INT32-accumulator path; any value
 *     (including NULL) is accepted and ignored in v1.
 *   - Every |int8 product| <= 128*127, so each accumulator is bounded by
 *     k * 128*127. k > INT32_MAX / (128*127) (~132104) can overflow int32
 *     and is rejected with -2 before any integer work runs.
 * Returns 0 on success.
 */
int  matmul_int8_scalar(tensor_t *A, tensor_t *B, tensor_t *C_out,
                        quantization_params_t *qA, quantization_params_t *qB,
                        quantization_params_t *qC_in,
                        quantization_params_t *qC_out,
                        gemm_config_t config);

/*
 * matmul_int8_blocked - cache-blocked sibling of matmul_int8_scalar().
 * Same v1 contract and numerics; results are bit-identical because the
 * int32 accumulator cannot overflow, so the chunked summation order
 * (i -> j -> k tiles, MC x NC accumulator tiles, KC k-steps) cannot change
 * a single output element.
 *
 * v1 restriction: transposeA and transposeB must BOTH be 0, otherwise -2
 * is returned. A transposed operand strides its k dimension by the full
 * row width, which destroys the KC working-set bound (32 KB A/B chunks)
 * documented in src/matmul_blocked.c; transposed calls must fall back to
 * matmul_int8_scalar().
 *
 * Cache blocking v2: for each MC x NC tile and KC k-step the kernel copies
 * the A and B chunks into 64-byte-aligned scratch buffers (single malloc +
 * 64-byte over-alignment per call) and runs the dot over those local
 * buffers, so the accessor/container boundary checks stay out of the hot
 * loop. The tile working set ( (MC+NC)*KC + MC*NC*4 bytes) is validated
 * against the documented L1/L2 cache budgets both at compile time and at
 * kernel entry (-2 if violated).
 *
 * Tunables: MC, KC, NC, IE_BLOCKED_L1_BYTES and IE_BLOCKED_L2_BYTES are
 * #ifndef macros (-DMC=... etc.); the 64-byte cache-line assumption, the
 * working-set analysis and the documented scalar-vs-blocked trade-off
 * (scalar wins ~64x64, blocked 2-4x from ~256x256) are at the top of
 * src/matmul_blocked.c. Building with -DIE_BLOCKED_PROFILE adds per-call
 * wall-clock timing/GOPS output. benchmark/benchmark_blocked.c quantifies
 * the crossover.
 */
int  matmul_int8_blocked(tensor_t *A, tensor_t *B, tensor_t *C_out,
                         quantization_params_t *qA, quantization_params_t *qB,
                         quantization_params_t *qC_in,
                         quantization_params_t *qC_out,
                         gemm_config_t config);

/*
 * matmul_int8_avx2 - AVX2 SIMD sibling of matmul_int8_blocked().
 * Same v1 contract and numerics; results are bit-identical to scalar and
 * blocked because the int32 accumulator is exact (see matmul_int8_scalar
 * for the k-bound guard that makes that true).
 *
 * The k-accumulation is vectorized along the STORE dimension: each 32-byte
 * B row-chunk feeds 4 x 8-lane int32 accumulators (32 output columns per
 * chunk, two chunks cover an NC=64 tile row). See src/matmul_avx2.c for
 * the lane layout and why k cannot be vectorized element-wise on row-major
 * B without a transpose.
 *
 * The SIMD path is compiled only when the translation unit is built with
 * AVX2 enabled (-mavx2 / /arch:AVX2, see CMake's per-source flag for
 * src/matmul_avx2.c) AND __AVX2__ is defined. At runtime it additionally
 * requires ie_has_avx2() (CPUID + XCR0) and a one-time hsum self-check;
 * on any of those being false the call degrades to matmul_int8_blocked(),
 * which is bit-identical, so callers cannot observe the fallback except
 * by timing.
 */
int  matmul_int8_avx2(tensor_t *A, tensor_t *B, tensor_t *C_out,
                      quantization_params_t *qA, quantization_params_t *qB,
                      quantization_params_t *qC_in,
                      quantization_params_t *qC_out,
                      gemm_config_t config);

/*
 * matmul_int8_neon - ARM NEON vector sibling of matmul_int8_blocked().
 * Same contract and numerics; bit-identical to scalar, blocked, and AVX2.
 * Enabled on ARMv8/ARMv9 (NEON / DotProd); falls back to blocked on other targets.
 */
int  matmul_int8_neon(tensor_t *A, tensor_t *B, tensor_t *C_out,
                      quantization_params_t *qA, quantization_params_t *qB,
                      quantization_params_t *qC_in,
                      quantization_params_t *qC_out,
                      gemm_config_t config);

/*
 * matmul_int8_blocked_rows - row-parameterized blocked GEMM (internal).
 *
 * Computes rows [row_start, row_end) of C = Aq @ Bq using the same
 * cache-blocked algorithm as matmul_int8_blocked.  The caller must have
 * validated all config/tensor/quantization parameters; this function
 * only checks the cache budget defensively and returns early on
 * row_start >= row_end.
 *
 * Each invocation allocates its own scratch, so it is safe to call from
 * any thread (the threaded entry point relies on this).
 *
 * Returns 0 on success, -2 if the cache budget is violated, -3 on OOM.
 */
int  matmul_int8_blocked_rows(tensor_t *A, tensor_t *B, tensor_t *C_out,
                               quantization_params_t *qA,
                               quantization_params_t *qB,
                               quantization_params_t *qC_in,
                               quantization_params_t *qC_out,
                               gemm_config_t config,
                               int row_start, int row_end);

/*
 * ie_validate_blocked_gemm - shared validation for the blocked GEMM
 * entries (internal; exposed so matmul_multithreaded.c uses the exact
 * same checks as matmul_int8_blocked()).
 *
 * Returns 0 if valid, else the error code the public entries return:
 * -1 (tensor shape/storage) or -2 (config/quantization parameters).
 */
int  ie_validate_blocked_gemm(tensor_t *A, tensor_t *B, tensor_t *C_out,
                               quantization_params_t *qA,
                               quantization_params_t *qB,
                               quantization_params_t *qC_in,
                               quantization_params_t *qC_out,
                               gemm_config_t config);

/*
 * matmul_int8_blocked_threaded - multi-threaded INT8 blocked GEMM.
 *
 * Same contract and return codes as matmul_int8_blocked().  The M
 * dimension is partitioned into config.num_threads contiguous row bands:
 * each thread gets rows_per_thread = m/num_threads rows, and the first
 * m%num_threads threads get one extra row (a cursor-based split, so no
 * work is dropped and every thread touches a disjoint row band of C).
 * Each thread independently calls the blocked kernel on its row slice;
 * no locks are needed because A and B are read-only and each thread
 * writes a disjoint row band of C (row-major layout guarantees no false
 * sharing).
 *
 * When config.num_threads == 1 this function falls through to the
 * single-threaded blocked kernel directly (no thread-pool overhead).
 *
 * Shared resources across threads:
 *   A, B, qA, qB, qC_out: read-only
 *   C: disjoint row writes (no false sharing)
 */
int  matmul_int8_blocked_threaded(tensor_t *A, tensor_t *B, tensor_t *C_out,
                                   quantization_params_t *qA,
                                   quantization_params_t *qB,
                                   quantization_params_t *qC_in,
                                   quantization_params_t *qC_out,
                                   gemm_config_t config);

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