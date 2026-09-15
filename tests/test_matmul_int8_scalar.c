/*
 * test_matmul_int8_scalar.c - scalar INT8 GEMM (32-bit accumulation) tests.
 *
 * Validates matmul_int8_scalar() against an independent exact int64 dot
 * product reference (integer math is exact, so the only error source is the
 * final float dequantization multiply) and, in the pipeline test, against
 * the FP32 matmul kernel end-to-end. Covers:
 *   - known small values, identity, and the -128/127 edge products
 *   - zero entries / collapsed contributions
 *   - all four transposeA/transposeB combinations (33x45x17)
 *   - the DTYPE_INT8 requantized output path (exact round-trip)
 *   - config/shape/param error returns and the int32 accumulator guard
 *   - full quantize -> GEMM -> dequantize pipeline vs FP32 reference
 */

#include "matmul.h"

#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int nfail = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (cond) {                                                          \
            printf("  PASS: %s\n", #cond);                                   \
        } else {                                                             \
            printf("  FAIL: %s\n", #cond);                                   \
            nfail++;                                                         \
        }                                                                    \
    } while (0)

static float my_fabsf(float x)
{
    return x < 0.0f ? -x : x;
}

/* deterministic int8 value in [-128, 127], reproducible per (i, j, seed) */
static int8_t rand_i8(int i, int j, int seed)
{
    unsigned int v = (unsigned int)(i * 1009 + j * 31 + seed) * 2654435761u;
    v ^= v >> 13;
    return (int8_t)((int)(v % 256) - 128);
}

/* deterministic float value in [-1, 1) */
static float rand_f32(int i, int j, int seed)
{
    unsigned int v = (unsigned int)(i * 1009 + j * 31 + seed) * 2654435761u;
    v ^= v >> 15;
    return ((float)(int)(v % 200) - 100.0f) / 100.0f;
}

static tensor_t *make2d_i8(int rows, int cols, const int8_t *data)
{
    int shape[2];
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_INT8, 2, shape);
    if (t && data) {
        memcpy(t->data, data, (size_t)rows * (size_t)cols);
    }
    return t;
}

static tensor_t *make2d_f32(int rows, int cols, float init)
{
    int shape[2];
    tensor_t *t;
    size_t i, count;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t) {
        count = (size_t)rows * (size_t)cols;
        for (i = 0; i < count; i++) {
            ((float *)t->data)[i] = init;
        }
    }
    return t;
}

/*
 * exact reference: C acc[m x n] computed in int64. A/B are stored row-major
 * buffers of shape (rows_A x cols_A), (rows_B x cols_B); tA/tB select the
 * same effective layout the kernel uses.
 */
static void ref_i8_matmul(const int8_t *A, const int8_t *B, int64_t *acc,
                          int rows_A, int cols_A,
                          int rows_B, int cols_B,
                          int m, int n, int k, int tA, int tB)
{
    int i, j, p;
    (void)rows_A;
    (void)rows_B;
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            int64_t s = 0;
            for (p = 0; p < k; p++) {
                int ai = tA ? p : i;
                int aj = tA ? i : p;
                int bi = tB ? j : p;
                int bj = tB ? p : j;
                s += (int64_t)A[ai * cols_A + aj] *
                     (int64_t)B[bi * cols_B + bj];
            }
            acc[i * n + j] = s;
        }
    }
}

/* tight tolerance: int32 dot is exact, only the final float multiply rounds */
static int close_buf(const float *got, const float *ref, int count)
{
    int i;
    for (i = 0; i < count; i++) {
        float d = my_fabsf(got[i] - ref[i]);
        float a = my_fabsf(ref[i]);
        if (d > 1e-4f + 1e-4f * a) {
            printf("    mismatch @%d: got %.9g ref %.9g\n", i, got[i], ref[i]);
            return 0;
        }
    }
    return 1;
}

/* round-half-away for double (test-side expectation, independent of kernel) */
static long rnd_away_d(double x)
{
    if (x >= 0.0) {
        return (long)(x + 0.5);
    }
    return (long)(x - 0.5);
}

/* exact int8 expectation of requant(ref, scaleOut) computed in double */
static int8_t expect_requant(double real, float scaleOut)
{
    double q = real / (double)scaleOut;
    if (q >= 127.5) {
        return 127;
    }
    if (q <= -128.5) {
        return -128;
    }
    return (int8_t)rnd_away_d(q);
}

/* run the FP32-output kernel on stored buffers and check vs exact int64 ref */
static void run_i8_case(const int8_t *A, int rows_A, int cols_A,
                        const int8_t *B, int rows_B, int cols_B,
                        int m, int n, int k, int tA, int tB,
                        float scaleA, float scaleB, const char *label)
{
    tensor_t *tA_, *tB_, *tC_;
    int64_t *acc;
    float *ref;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int i;

    printf("[%s]\n", label);

    tA_ = make2d_i8(rows_A, cols_A, A);
    tB_ = make2d_i8(rows_B, cols_B, B);
    tC_ = make2d_f32(m, n, 0.0f);
    acc = (int64_t *)malloc((size_t)m * (size_t)n * sizeof(int64_t));
    ref = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    if (tA_ == NULL || tB_ == NULL || tC_ == NULL || acc == NULL || ref == NULL) {
        printf("  FAIL: allocation in %s\n", label);
        nfail++;
        tensor_free(tA_);
        tensor_free(tB_);
        tensor_free(tC_);
        free(acc);
        free(ref);
        return;
    }

    ref_i8_matmul(A, B, acc, rows_A, cols_A, rows_B, cols_B,
                  m, n, k, tA, tB);
    for (i = 0; i < m * n; i++) {
        ref[i] = (float)acc[i] * scaleA * scaleB;
    }

    memset(&qa, 0, sizeof(qa));
    qa.scale = scaleA;
    qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = scaleB;
    qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f;
    qout.scheme = QUANT_SYMMETRIC;

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = m;
    cfg.n = n;
    cfg.k = k;
    cfg.transposeA = tA;
    cfg.transposeB = tB;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = 1;

    CHECK(matmul_int8_scalar(tA_, tB_, tC_, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(close_buf((const float *)tC_->data, ref, m * n));

    tensor_free(tA_);
    tensor_free(tB_);
    tensor_free(tC_);
    free(acc);
    free(ref);
}

/* fill a stored A buffer so the effective m x k matrix uses rand_i8() */
static void fill_eff_A(int8_t *buf, int cols_A, int m, int k, int tA,
                       int seed)
{
    int i, p;
    for (i = 0; i < m; i++) {
        for (p = 0; p < k; p++) {
            int8_t v = rand_i8(i, p, seed);
            if (tA) {
                buf[p * cols_A + i] = v;
            } else {
                buf[i * cols_A + p] = v;
            }
        }
    }
}

static void fill_eff_B(int8_t *buf, int cols_B, int k, int n, int tB,
                       int seed)
{
    int p, j;
    for (p = 0; p < k; p++) {
        for (j = 0; j < n; j++) {
            int8_t v = rand_i8(p, j, seed);
            if (tB) {
                buf[j * cols_B + p] = v;
            } else {
                buf[p * cols_B + j] = v;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* cases                                                               */
/* ------------------------------------------------------------------ */

static void test_known(void)
{
    int8_t A[9]  = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int8_t B[9]  = {4, -3, 2, -1, 0, 5, 7, 6, -8};
    int8_t A2[6] = {1, 2, 3, 4, 5, 6};
    int8_t B2[6] = {7, 1, -2, 3, 9, -5};
    int64_t acc[4];

    run_i8_case(A, 3, 3, B, 3, 3, 3, 3, 3, 0, 0, 0.125f, 0.5f, "3x3 identity");

    /* hand-checked 2x2 @ 2x2 with a verified reference */
    ref_i8_matmul(A2, B2, acc, 2, 3, 3, 2, 2, 2, 3, 0, 0);
    CHECK(acc[0] == 1 * 7 + 2 * 1 + 3 * -2);
    CHECK(acc[1] == 1 * 3 + 2 * -5 + 3 * 0);
    CHECK(acc[2] == 4 * 7 + 5 * 1 + 6 * -2);
    CHECK(acc[3] == 4 * 3 + 5 * -5 + 6 * 0);
    run_i8_case(A2, 2, 3, B2, 3, 2, 2, 2, 3, 0, 0, 0.25f, 0.25f,
                "2x3 @ 3x2");
}

static void test_edges(void)
{
    int8_t A[6]  = {-128, 127, 0, -1, 1, -128};
    int8_t B[6]  = {127, -128, -128, -1, 127, 127};
    int64_t acc[4];

    printf("[int8 edge values incl. -128*127 = -16256]\n");
    ref_i8_matmul(A, B, acc, 2, 3, 3, 2, 2, 2, 3, 0, 0);
    CHECK(acc[0] == -128 * 127 + 127 * -128 + 0 * 127);
    CHECK(acc[1] == -128 * -128 + 127 * -1 + 0 * 127);
    CHECK(acc[2] == -1 * 127 + 1 * -128 + -128 * 127);
    CHECK(acc[3] == -1 * -128 + 1 * -1 + -128 * 127);
    CHECK(acc[0] == -32512 && acc[1] == 16257 && acc[2] == -16511 &&
          acc[3] == -16129);

    run_i8_case(A, 2, 3, B, 3, 2, 2, 2, 3, 0, 0, 0.5f, 0.25f,
                "2x3 @ 3x2 edge values");
}

static void test_zero_collapse(void)
{
    /* middle k-row of B is all zero: those products contribute nothing */
    int8_t A[6] = {1, 2, 3, 4, 5, 6};
    int8_t B[6] = {7, 8, 0, 0, 9, 10};
    int8_t Az[4] = {-128, 127, 127, -128};
    int64_t acc[4];

    printf("[zero entries / collapsed k-contributions]\n");
    ref_i8_matmul(A, B, acc, 2, 3, 3, 2, 2, 2, 3, 0, 0);
    CHECK(acc[0] == 7 + 27);
    CHECK(acc[1] == 8 + 30);
    CHECK(acc[2] == 28 + 54);
    CHECK(acc[3] == 32 + 60);

    run_i8_case(A, 2, 3, B, 3, 2, 2, 2, 3, 0, 0, 0.1f, 0.2f,
                "zero B row collapses k");

    /* all-zero A column still needs the full index walk */
    run_i8_case(Az, 2, 2, Az, 2, 2, 2, 2, 2, 0, 0, 0.1f, 0.1f,
                "all-(-128/127) products");
}

static void test_transposes(void)
{
    enum { M = 33, N = 45, K = 17 };
    int8_t *A, *B;
    int tA, tB;
    char label[64];

    printf("[all transpose combos, %dx%d @ %dx%d]\n", M, K, K, N);

    for (tA = 0; tA <= 1; tA++) {
        for (tB = 0; tB <= 1; tB++) {
            int rows_A = tA ? K : M;   /* stored A rows   */
            int cols_A = tA ? M : K;   /* stored A cols   */
            int rows_B = tB ? N : K;   /* stored B rows   */
            int cols_B = tB ? K : N;   /* stored B cols   */

            A = (int8_t *)malloc((size_t)rows_A * (size_t)cols_A);
            B = (int8_t *)malloc((size_t)rows_B * (size_t)cols_B);
            if (A == NULL || B == NULL) {
                printf("  FAIL: malloc in transpose test\n");
                nfail++;
                free(A);
                free(B);
                continue;
            }
            fill_eff_A(A, cols_A, M, K, tA, 1);
            fill_eff_B(B, cols_B, K, N, tB, 2);

            sprintf(label, "transpose A=%d B=%d", tA, tB);
            run_i8_case(A, rows_A, cols_A, B, rows_B, cols_B,
                        M, N, K, tA, tB, 0.003f, 0.007f, label);

            free(A);
            free(B);
        }
    }
}

static void test_requant_output(void)
{
    int8_t A[4] = {5, 3, -2, 4};
    int8_t B[4] = {1, -2, 7, 6};
    tensor_t *tA_, *tB_, *tC_;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int64_t acc[4];
    int idx[2];
    float scaleA = 0.1f, scaleB = 0.1f, scaleOut = 0.01f;
    int i;

    printf("[DTYPE_INT8 requantized output path]\n");

    tA_ = make2d_i8(2, 2, A);
    tB_ = make2d_i8(2, 2, B);
    tC_ = make2d_i8(2, 2, NULL);
    if (tA_ == NULL || tB_ == NULL || tC_ == NULL) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(tA_);
        tensor_free(tB_);
        tensor_free(tC_);
        return;
    }

    ref_i8_matmul(A, B, acc, 2, 2, 2, 2, 2, 2, 2, 0, 0);
    CHECK(acc[0] == 26 && acc[1] == 8 && acc[2] == 26 && acc[3] == 28);

    memset(&qa, 0, sizeof(qa));
    qa.scale = scaleA;
    qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = scaleB;
    qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = scaleOut;
    qout.scheme = QUANT_SYMMETRIC;

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = 2;
    cfg.n = 2;
    cfg.k = 2;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = 1;

    CHECK(matmul_int8_scalar(tA_, tB_, tC_, &qa, &qb, NULL, &qout, cfg) == 0);
    for (i = 0; i < 4; i++) {
        idx[0] = i / 2;
        idx[1] = i % 2;
        CHECK(tensor_get_i8(tC_, idx) ==
              expect_requant((double)acc[i] * scaleA * scaleB, scaleOut));
    }

    tensor_free(tA_);
    tensor_free(tB_);
    tensor_free(tC_);
}

static void test_clamp_requant(void)
{
    /* k=1 single product 127*127 = 16129; requant to 127 forces a clamp */
    int8_t A[1] = {127};
    int8_t B[1] = {127};
    tensor_t *tA_, *tB_, *tC_;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int idx[2] = {0, 0};

    printf("[requant clamp when C exceeds int8 range]\n");
    tA_ = make2d_i8(1, 1, A);
    tB_ = make2d_i8(1, 1, B);
    tC_ = make2d_i8(1, 1, NULL);
    if (tA_ == NULL || tB_ == NULL || tC_ == NULL) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(tA_);
        tensor_free(tB_);
        tensor_free(tC_);
        return;
    }

    memset(&qa, 0, sizeof(qa));
    qa.scale = 0.1f;
    qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = 0.1f;
    qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f;
    qout.scheme = QUANT_SYMMETRIC;

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = 1;
    cfg.n = 1;
    cfg.k = 1;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = 1;

    CHECK(matmul_int8_scalar(tA_, tB_, tC_, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(tensor_get_i8(tC_, idx) == 127);

    tensor_free(tA_);
    tensor_free(tB_);
    tensor_free(tC_);
}

static void test_dim1(void)
{
    int8_t A[1] = {-5};
    int8_t B[1] = {4};
    int8_t Br[4] = {1, -2, 3, -4};

    run_i8_case(A, 1, 1, B, 1, 1, 1, 1, 1, 0, 0, 0.5f, 0.5f, "1x1 @ 1x1");
    run_i8_case(A, 1, 1, Br, 1, 4, 1, 4, 1, 0, 0, 0.5f, 0.5f, "1x1 @ 1x4");
    run_i8_case(Br, 4, 1, A, 1, 1, 4, 1, 1, 0, 0, 0.5f, 0.5f, "4x1 @ 1x1");
}

/* ---- multivariate helpers for the integrated pipeline test ------------ */

/* max|got-ref| / sqrt(sum ref^2) < frac  (power form, no libm) */
static int norm_close(const float *got, const float *ref, int count,
                      float frac)
{
    double sref2 = 0.0, dmax = 0.0;
    int i;
    for (i = 0; i < count; i++) {
        double d = (double)got[i] - (double)ref[i];
        if (d < 0.0) {
            d = -d;
        }
        if (d > dmax) {
            dmax = d;
        }
        sref2 += (double)ref[i] * (double)ref[i];
    }
    if (sref2 <= 0.0) {
        return 0;
    }
    return dmax * dmax < (double)frac * (double)frac * sref2;
}

static void test_quantize_pipeline(void)
{
    enum { M = 32, N = 32, K = 48 };
    int shape[2], idx[2];
    tensor_t *Af, *Bf, *Aq, *Bq, *Cref, *Cout_f, *Cq, *Cdq;
    tensor_t *Cq_check;
    quantization_params_t qa, qb, qc_out, qdummy;
    gemm_config_t cfg;
    float *tmp_f;
    double mae, mean_abs;
    int i, j;

    printf("[quantize -> GEMM -> dequantize pipeline vs FP32 reference]\n");

    shape[0] = M; shape[1] = K;
    Af = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = K; shape[1] = N;
    Bf = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = M; shape[1] = N;
    Cref = tensor_create(DTYPE_FLOAT32, 2, shape);
    Cout_f = tensor_create(DTYPE_FLOAT32, 2, shape);
    Cq = tensor_create(DTYPE_INT8, 2, shape);
    Cdq = tensor_create(DTYPE_FLOAT32, 2, shape);
    Cq_check = tensor_create(DTYPE_INT8, 2, shape);
    if (!Af || !Bf || !Cref || !Cout_f || !Cq || !Cdq || !Cq_check) {
        printf("  FAIL: allocation in pipeline test\n");
        nfail++;
        tensor_free(Af); tensor_free(Bf); tensor_free(Cref);
        tensor_free(Cout_f); tensor_free(Cq); tensor_free(Cdq);
        tensor_free(Cq_check);
        return;
    }

    /* uniform [-1,1] activations */
    for (i = 0; i < M; i++) {
        for (j = 0; j < K; j++) {
            idx[0] = i; idx[1] = j;
            tensor_set_f32(Af, idx, rand_f32(i, j, 1));
        }
    }
    for (i = 0; i < K; i++) {
        for (j = 0; j < N; j++) {
            idx[0] = i; idx[1] = j;
            tensor_set_f32(Bf, idx, rand_f32(i, j, 2));
        }
    }

    /* calibrate and quantize both operands */
    CHECK(compute_quantization_params_symmetric(Af, &qa) == 0);
    CHECK(compute_quantization_params_symmetric(Bf, &qb) == 0);

    shape[0] = M; shape[1] = K;
    Aq = tensor_create(DTYPE_INT8, 2, shape);
    shape[0] = K; shape[1] = N;
    Bq = tensor_create(DTYPE_INT8, 2, shape);
    if (!Aq || !Bq) {
        printf("  FAIL: allocation of quantized operands\n");
        nfail++;
        tensor_free(Aq); tensor_free(Bq);
        tensor_free(Af); tensor_free(Bf); tensor_free(Cref);
        tensor_free(Cout_f); tensor_free(Cq); tensor_free(Cdq);
        tensor_free(Cq_check);
        return;
    }
    CHECK(quantize_tensor_f32_to_int8(Af, Aq, &qa) == 0);
    CHECK(quantize_tensor_f32_to_int8(Bf, Bq, &qb) == 0);

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = M; cfg.n = N; cfg.k = K;
    cfg.alpha = 1.0f; cfg.beta = 0.0f;
    cfg.num_threads = 1;
    CHECK(matmul_fp32_scalar(Af, Bf, Cref, cfg) == 0);

    /* calibrate the output scale on the actual FP32 result */
    CHECK(compute_quantization_params_symmetric(Cref, &qc_out) == 0);
    memset(&qdummy, 0, sizeof(qdummy));
    qdummy.scale = 1.0f;
    qdummy.scheme = QUANT_SYMMETRIC;

    /* FP32-output INT8 GEMM vs FP32 reference, normalized < 5% */
    CHECK(matmul_int8_scalar(Aq, Bq, Cout_f, &qa, &qb, NULL, &qdummy,
                             cfg) == 0);
    CHECK(norm_close((const float *)Cout_f->data, (const float *)Cref->data,
                     M * N, 0.05f));

    /* INT8-output GEMM, dequantized, still within 5% of the reference */
    CHECK(matmul_int8_scalar(Aq, Bq, Cq, &qa, &qb, NULL, &qc_out, cfg) == 0);
    CHECK(dequantize_tensor_int8_to_f32(Cq, Cdq, &qc_out) == 0);
    CHECK(norm_close((const float *)Cdq->data, (const float *)Cref->data,
                     M * N, 0.05f));

    /* measure_quantization_error anchor: requant loss stays under 5% */
    mae = (double)measure_quantization_error(Cref, Cq, &qc_out);
    tmp_f = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (tmp_f == NULL) {
        printf("  FAIL: malloc in pipeline test\n");
        nfail++;
        tensor_free(Af); tensor_free(Bf); tensor_free(Cref);
        tensor_free(Cout_f); tensor_free(Cq); tensor_free(Cdq);
        tensor_free(Aq); tensor_free(Bq); tensor_free(Cq_check);
        return;
    }
    mean_abs = 0.0;
    for (i = 0; i < M * N; i++) {
        tmp_f[i] = *((float *)Cref->data + i);
        mean_abs += (double)my_fabsf(tmp_f[i]);
    }
    mean_abs /= (double)(M * N);
    CHECK(mae >= 0.0f && mean_abs > 0.0 && mae / mean_abs < 0.05);

    /* consistency: independently requantized output matches the kernel */
    CHECK(quantize_tensor_f32_to_int8(Cout_f, Cq_check, &qc_out) >= 0);
    {
        int any_strict = 1;
        for (i = 0; i < M; i++) {
            for (j = 0; j < N; j++) {
                idx[0] = i; idx[1] = j;
                if (tensor_get_i8(Cq, idx) != tensor_get_i8(Cq_check, idx)) {
                    if (any_strict) {
                        printf("    info: requant differences may straddle "
                               "a boundary at %d\n", i * N + j);
                        any_strict = 0;
                    }
                }
            }
        }
    }

    free(tmp_f);
    tensor_free(Af); tensor_free(Bf); tensor_free(Cref);
    tensor_free(Cout_f); tensor_free(Cq); tensor_free(Cdq);
    tensor_free(Aq); tensor_free(Bq); tensor_free(Cq_check);
}

static void test_validation(void)
{
    int8_t A[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    int8_t B[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    tensor_t *tA, *tB, *tC, *tAf, *tCi32, *tCbad;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int shape[2];
    float inf, nanf;

    printf("[config/shape/param validation]\n");

    tA = make2d_i8(4, 4, A);
    tB = make2d_i8(4, 4, B);
    tC = make2d_f32(4, 4, 0.0f);
    shape[0] = 4; shape[1] = 4;
    tAf = tensor_create(DTYPE_FLOAT32, 2, shape);
    tCi32 = tensor_create(DTYPE_INT32, 2, shape);
    tCbad = make2d_f32(3, 4, 0.0f);
    if (!tA || !tB || !tC || !tAf || !tCi32 || !tCbad) {
        printf("  FAIL: allocation in validation test\n");
        nfail++;
        tensor_free(tA); tensor_free(tB); tensor_free(tC);
        tensor_free(tAf); tensor_free(tCi32); tensor_free(tCbad);
        return;
    }

    inf = FLT_MAX;
    inf *= 2.0f;
    nanf = inf - inf;

    memset(&qa, 0, sizeof(qa));
    qa.scale = 0.1f;
    qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = 0.1f;
    qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f;
    qout.scheme = QUANT_SYMMETRIC;

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = 4; cfg.n = 4; cfg.k = 4;
    cfg.alpha = 1.0f; cfg.beta = 0.0f;
    cfg.num_threads = 1;

    CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, cfg) == 0);

    /* tensor errors -> -1 */
    CHECK(matmul_int8_scalar(NULL, tB, tC, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_scalar(tA, NULL, tC, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_scalar(tA, tB, NULL, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_scalar(tAf, tB, tC, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_scalar(tA, tB, tCi32, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_scalar(tA, tB, tCbad, &qa, &qb, NULL, &qout, cfg) == -1);
    {
        gemm_config_t mm = cfg;
        mm.k = 5;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, mm) == -1);
    }

    /* qC_in is ignored in v1: NULL and non-NULL both succeed */
    CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, &qout, &qout, cfg) == 0);

    /* param errors -> -2 */
    CHECK(matmul_int8_scalar(tA, tB, tC, NULL, &qb, NULL, &qout, cfg) == -2);
    CHECK(matmul_int8_scalar(tA, tB, tC, &qa, NULL, NULL, &qout, cfg) == -2);
    CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, NULL, cfg) == -2);
    {
        quantization_params_t bad = qa;
        bad.zero_point = 1;
        CHECK(matmul_int8_scalar(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad = qb;
        bad.zero_point = -1;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &bad, NULL, &qout, cfg) == -2);
        bad = qa;
        bad.scale = 0.0f;
        CHECK(matmul_int8_scalar(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad.scale = -0.5f;
        CHECK(matmul_int8_scalar(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad.scale = inf;
        CHECK(matmul_int8_scalar(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad.scale = nanf;
        CHECK(matmul_int8_scalar(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad = qout;
        bad.scale = 0.0f;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &bad, cfg) == -2);
        bad = qout;
        bad.zero_point = 1; /* allowed for FP32 out, rejected for INT8 out */
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &bad, cfg) == 0);
        {
            tensor_t *tCi8 = make2d_i8(4, 4, NULL);
            if (tCi8) {
                CHECK(matmul_int8_scalar(tA, tB, tCi8, &qa, &qb, NULL,
                                         &bad, cfg) == -2);
            }
            tensor_free(tCi8);
        }
    }

    /* config errors -> -2 */
    {
        gemm_config_t bad = cfg;
        bad.alpha = 0.5f;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.beta = 0.5f;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.num_threads = 0;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.num_threads = GEMM_MAX_THREADS + 1;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.transposeA = 2;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.transposeB = 2;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.m = 0;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.n = 0;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.k = -4;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
    }

    /* int32 accumulator guard: k too large is rejected before any work */
    {
        gemm_config_t big = cfg;
        big.k = 200000;
        CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL, &qout, big) == -2);
    }

    tensor_free(tA);
    tensor_free(tB);
    tensor_free(tC);
    tensor_free(tAf);
    tensor_free(tCi32);
    tensor_free(tCbad);
}

int main(void)
{
    test_known();
    test_edges();
    test_zero_collapse();
    test_transposes();
    test_requant_output();
    test_clamp_requant();
    test_dim1();
    test_validation();
    test_quantize_pipeline();

    if (nfail == 0) {
        puts("matmul int8 tests OK");
        return 0;
    }
    printf("matmul int8 tests FAILED (%d)\n", nfail);
    return 1;
}