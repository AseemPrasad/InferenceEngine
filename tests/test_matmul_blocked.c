/*
 * test_matmul_blocked.c - cache-blocked INT8 GEMM tests.
 *
 * Validates matmul_int8_blocked() three ways:
 *   - against the exact int64 dot-product reference (tile-boundary bugs,
 *     especially on shapes with remainders in m, n and k, must show up here)
 *   - bit-for-bit against matmul_int8_scalar() (both FP32 and INT8 output:
 *     the int32 accumulator cannot overflow, so the tile/chunk summation
 *     order cannot change a single result)
 *   - against the shared config/shape/param validation matrix, plus the
 *     blocked-only transpose rejection (v1 tiles the transposed layout not
 *     at all, so transposeA/transposeB must be 0)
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

/* effective A is m x k, effective B is k x n (blocked v1: no transposes) */
static void fill_rand_A(int8_t *buf, int m, int k, int seed)
{
    int i, p;
    for (i = 0; i < m; i++) {
        for (p = 0; p < k; p++) {
            buf[i * k + p] = rand_i8(i, p, seed);
        }
    }
}

static void fill_rand_B(int8_t *buf, int k, int n, int seed)
{
    int p, j;
    for (p = 0; p < k; p++) {
        for (j = 0; j < n; j++) {
            buf[p * n + j] = rand_i8(p, j, seed);
        }
    }
}

/* exact reference: C acc[m x n] computed in int64, row-major buffers */
static void ref_i8_matmul(const int8_t *A, const int8_t *B, int64_t *acc,
                          int m, int n, int k)
{
    int i, j, p;
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            int64_t s = 0;
            for (p = 0; p < k; p++) {
                s += (int64_t)A[i * k + p] * (int64_t)B[p * n + j];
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

/* round-half-away for double (test-side expectation, kernel-independent) */
static long rnd_away_d(double x)
{
    if (x >= 0.0) {
        return (long)(x + 0.5);
    }
    return (long)(x - 0.5);
}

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

/* build params/cfg for m x n x k, run the blocked kernel into tensors */
static void make_cfg(int m, int n, int k, gemm_config_t *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->m = m;
    cfg->n = n;
    cfg->k = k;
    cfg->alpha = 1.0f;
    cfg->beta = 0.0f;
    cfg->num_threads = 1;
}

static void make_params(float scaleA, float scaleB, float scaleOut,
                        quantization_params_t *qa, quantization_params_t *qb,
                        quantization_params_t *qout)
{
    memset(qa, 0, sizeof(*qa));
    qa->scale = scaleA;
    qa->scheme = QUANT_SYMMETRIC;
    memset(qb, 0, sizeof(*qb));
    qb->scale = scaleB;
    qb->scheme = QUANT_SYMMETRIC;
    memset(qout, 0, sizeof(*qout));
    qout->scale = scaleOut;
    qout->scheme = QUANT_SYMMETRIC;
}

/* blocked FP32 output vs deterministic int64 reference */
static void run_blocked_case(const int8_t *A, const int8_t *B,
                             int m, int n, int k,
                             float scaleA, float scaleB, const char *label)
{
    tensor_t *tA, *tB, *tC;
    int64_t *acc;
    float *ref;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int i;

    printf("[%s]\n", label);

    tA = make2d_i8(m, k, A);
    tB = make2d_i8(k, n, B);
    tC = make2d_f32(m, n, 0.0f);
    acc = (int64_t *)malloc((size_t)m * (size_t)n * sizeof(int64_t));
    ref = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    if (tA == NULL || tB == NULL || tC == NULL || acc == NULL || ref == NULL) {
        printf("  FAIL: allocation in %s\n", label);
        nfail++;
        tensor_free(tA);
        tensor_free(tB);
        tensor_free(tC);
        free(acc);
        free(ref);
        return;
    }

    ref_i8_matmul(A, B, acc, m, n, k);
    for (i = 0; i < m * n; i++) {
        ref[i] = (float)acc[i] * scaleA * scaleB;
    }

    make_params(scaleA, scaleB, 1.0f, &qa, &qb, &qout);
    make_cfg(m, n, k, &cfg);

    CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(close_buf((const float *)tC->data, ref, m * n));

    tensor_free(tA);
    tensor_free(tB);
    tensor_free(tC);
    free(acc);
    free(ref);
}

/*
 * scalar vs blocked must be BIT-IDENTICAL (FP32 dequant and INT8 requant),
 * and both must match the exact int64 reference.
 */
static void run_cross_kernel(const int8_t *A, const int8_t *B,
                             int m, int n, int k,
                             float scaleA, float scaleB, float scaleOut,
                             const char *label)
{
    tensor_t *tA, *tB;
    tensor_t *cfl, *cbk, *cil, *cbk8;
    int64_t *acc;
    float *ref;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int idx[2];
    int i, j;

    printf("[%s]\n", label);

    tA = make2d_i8(m, k, A);
    tB = make2d_i8(k, n, B);
    cfl = make2d_f32(m, n, 0.0f);
    cbk = make2d_f32(m, n, 0.0f);
    cil = make2d_i8(m, n, NULL);
    cbk8 = make2d_i8(m, n, NULL);
    acc = (int64_t *)malloc((size_t)m * (size_t)n * sizeof(int64_t));
    ref = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    if (!tA || !tB || !cfl || !cbk || !cil || !cbk8 || !acc || !ref) {
        printf("  FAIL: allocation in %s\n", label);
        nfail++;
        tensor_free(tA); tensor_free(tB);
        tensor_free(cfl); tensor_free(cbk);
        tensor_free(cil); tensor_free(cbk8);
        free(acc);
        free(ref);
        return;
    }

    ref_i8_matmul(A, B, acc, m, n, k);
    for (i = 0; i < m * n; i++) {
        ref[i] = (float)acc[i] * scaleA * scaleB;
    }

    make_params(scaleA, scaleB, scaleOut, &qa, &qb, &qout);
    make_cfg(m, n, k, &cfg);

    CHECK(matmul_int8_scalar(tA, tB, cfl, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(matmul_int8_blocked(tA, tB, cbk, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(memcmp(cfl->data, cbk->data, (size_t)m * (size_t)n * 4) == 0);
    CHECK(close_buf((const float *)cfl->data, ref, m * n));

    /* INT8 output: both kernels requant identically, matching the ref */
    CHECK(matmul_int8_scalar(tA, tB, cil, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(matmul_int8_blocked(tA, tB, cbk8, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(memcmp(cil->data, cbk8->data, (size_t)m * (size_t)n) == 0);
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            idx[0] = i;
            idx[1] = j;
            if (tensor_get_i8(cil, idx) !=
                expect_requant((double)acc[i * n + j] * scaleA * scaleB,
                               scaleOut)) {
                printf("    mismatch @[%d][%d]: %d vs %d\n", i, j,
                       (int)tensor_get_i8(cil, idx),
                       (int)expect_requant((double)acc[i * n + j] *
                                           scaleA * scaleB, scaleOut));
                nfail++;
            }
        }
    }

    tensor_free(tA); tensor_free(tB);
    tensor_free(cfl); tensor_free(cbk);
    tensor_free(cil); tensor_free(cbk8);
    free(acc);
    free(ref);
}

/* ------------------------------------------------------------------ */
/* cases                                                               */
/* ------------------------------------------------------------------ */

static void test_known(void)
{
    int8_t A[6]  = {-128, 127, 0, -1, 1, -128};
    int8_t B[6]  = {127, -128, -128, -1, 127, 127};
    int64_t acc[4];

    printf("[int8 edge values incl. -128*127 = -16256]\n");
    ref_i8_matmul(A, B, acc, 2, 2, 3);
    CHECK(acc[0] == -128 * 127 + 127 * -128 + 0 * 127);
    CHECK(acc[1] == -128 * -128 + 127 * -1 + 0 * 127);
    CHECK(acc[2] == -1 * 127 + 1 * -128 + -128 * 127);
    CHECK(acc[3] == -1 * -128 + 1 * -1 + -128 * 127);
    CHECK(acc[0] == -32512 && acc[1] == 16257 && acc[2] == -16511 &&
          acc[3] == -16129);

    run_blocked_case(A, B, 2, 2, 3, 0.5f, 0.25f,
                     "2x3 @ 3x2 edge values");
}

static void test_small(void)
{
    int8_t A[1] = {-5};
    int8_t B[1] = {4};
    int8_t A7[3][5];
    int8_t B7[5][7];
    int i, j;

    printf("[small tiles below MC/KC/NC]\n");
    run_blocked_case(A, B, 1, 1, 1, 0.5f, 0.5f, "1x1 @ 1x1");

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 5; j++) {
            A7[i][j] = rand_i8(i, j, 11);
        }
    }
    for (i = 0; i < 5; i++) {
        for (j = 0; j < 7; j++) {
            B7[i][j] = rand_i8(i, j, 12);
        }
    }
    run_blocked_case((const int8_t *)A7, (const int8_t *)B7, 3, 7, 5,
                     0.2f, 0.3f, "3x5 @ 5x7");
    run_cross_kernel((const int8_t *)A7, (const int8_t *)B7, 3, 7, 5,
                     0.2f, 0.3f, 0.5f, "cross-kernel 3x7k5");
}

static void test_remainders(void)
{
    /* m/n NOT multiples of MC/NC (64): 132 = 2*64 + 4; k NOT a multiple of
     * KC (512): 520 = 512 + 8. Exercises every remainder path. */
    int m = 132, n = 132, k = 520;
    int8_t *A, *B;

    printf("[remainder tiles m=132 n=132 k=520]\n");
    A = (int8_t *)malloc((size_t)m * k);
    B = (int8_t *)malloc((size_t)k * n);
    if (A == NULL || B == NULL) {
        printf("  FAIL: malloc\n");
        nfail++;
        free(A);
        free(B);
        return;
    }
    fill_rand_A(A, m, k, 1);
    fill_rand_B(B, k, n, 2);
    run_blocked_case(A, B, m, n, k, 0.003f, 0.007f,
                     "blocked 132x132 k=520");
    run_cross_kernel(A, B, m, n, k, 0.003f, 0.007f, 2.0f,
                     "cross-kernel 132x132 k=520");
    free(A);
    free(B);
}

static void test_exact_tiles(void)
{
    /* multiples of MC/KC/NC: 128 = 2*64, 1024 = 2*512 (no remainders) */
    int m = 128, n = 128, k = 1024;
    int8_t *A, *B;

    printf("[exact tile multiples m=128 n=128 k=1024]\n");
    A = (int8_t *)malloc((size_t)m * k);
    B = (int8_t *)malloc((size_t)k * n);
    if (A == NULL || B == NULL) {
        printf("  FAIL: malloc\n");
        nfail++;
        free(A);
        free(B);
        return;
    }
    fill_rand_A(A, m, k, 3);
    fill_rand_B(B, k, n, 4);
    run_cross_kernel(A, B, m, n, k, 0.002f, 0.002f, 1.0f,
                     "cross-kernel 128x128 k=1024");
    free(A);
    free(B);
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

    make_params(0.1f, 0.1f, 1.0f, &qa, &qb, &qout);
    make_cfg(4, 4, 4, &cfg);

    CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, cfg) == 0);

    /* blocked-only: transposes are rejected in v1 */
    {
        gemm_config_t bad = cfg;
        bad.transposeA = 1;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.transposeB = 1;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
    }

    /* tensor errors -> -1 */
    CHECK(matmul_int8_blocked(NULL, tB, tC, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_blocked(tA, NULL, tC, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_blocked(tA, tB, NULL, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_blocked(tAf, tB, tC, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_blocked(tA, tB, tCi32, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_blocked(tA, tB, tCbad, &qa, &qb, NULL, &qout, cfg) == -1);
    {
        gemm_config_t bad = cfg;
        bad.k = 5;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -1);
    }

    /* qC_in is ignored in v1: NULL and non-NULL both succeed */
    CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, &qout, &qout, cfg) == 0);

    /* param errors -> -2 */
    CHECK(matmul_int8_blocked(tA, tB, tC, NULL, &qb, NULL, &qout, cfg) == -2);
    CHECK(matmul_int8_blocked(tA, tB, tC, &qa, NULL, NULL, &qout, cfg) == -2);
    CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, NULL, cfg) == -2);
    {
        quantization_params_t bad = qa;
        bad.zero_point = 1;
        CHECK(matmul_int8_blocked(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad = qa;
        bad.scale = 0.0f;
        CHECK(matmul_int8_blocked(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad.scale = -0.5f;
        CHECK(matmul_int8_blocked(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad.scale = inf;
        CHECK(matmul_int8_blocked(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad.scale = nanf;
        CHECK(matmul_int8_blocked(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad = qout;
        bad.scale = 0.0f;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &bad, cfg) == -2);
        bad = qout;
        bad.zero_point = 1; /* allowed for FP32 out, rejected for INT8 out */
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &bad, cfg) == 0);
        {
            tensor_t *tCi8 = make2d_i8(4, 4, NULL);
            if (tCi8) {
                CHECK(matmul_int8_blocked(tA, tB, tCi8, &qa, &qb, NULL,
                                          &bad, cfg) == -2);
            }
            tensor_free(tCi8);
        }
    }

    /* config errors -> -2 */
    {
        gemm_config_t bad = cfg;
        bad.alpha = 0.5f;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.beta = 0.5f;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.num_threads = 0;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.num_threads = GEMM_MAX_THREADS + 1;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.m = 0;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.n = 0;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.k = -4;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
    }

    /* int32 accumulator guard: k too large is rejected before any work */
    {
        gemm_config_t big = cfg;
        big.k = 200000;
        CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL, &qout, big) == -2);
    }

    tensor_free(tA);
    tensor_free(tB);
    tensor_free(tC);
    tensor_free(tAf);
    tensor_free(tCi32);
    tensor_free(tCbad);
}

static void test_sizes(void)
{
    /* Phase 5: all four benchmark sizes must stay bit-identical to scalar */
    static const int sizes[4] = {64, 128, 256, 512};
    int s;

    printf("[cross-kernel at benchmark sizes 64/128/256/512]\n");
    for (s = 0; s < 4; s++) {
        int m = sizes[s], n = sizes[s], k = sizes[s];
        int8_t *A, *B;
        char label[64];

        A = (int8_t *)malloc((size_t)m * k);
        B = (int8_t *)malloc((size_t)k * n);
        if (A == NULL || B == NULL) {
            printf("  FAIL: malloc at size %d\n", sizes[s]);
            nfail++;
            free(A);
            free(B);
            return;
        }
        fill_rand_A(A, m, k, 100 + s);
        fill_rand_B(B, k, n, 200 + s);
        snprintf(label, sizeof(label), "cross-kernel %dx%dx%d", m, n, k);
        run_cross_kernel(A, B, m, n, k, 0.002f, 0.002f, 1.0f, label);
        free(A);
        free(B);
    }
}

/*
 * Phase 5 overflow verification: the guard allows any k <=
 * INT32_MAX/(128*127) = 132104, rejects k >= 132105, and the largest legal
 * accumulation (-128*127*132104 = -2147482624) must still land inside int32
 * and match the int64 reference exactly.
 */
static void test_accumulator_boundary(void)
{
    enum { K_OK = 132104, K_BAD = 132105 };
    const int m = 2, n = 2;
    int64_t acc[4];
    int8_t *AI, *BI;
    int i, j, p;

    printf("[int32 accumulator boundary k=%d accepted / %d rejected]\n",
           K_OK, K_BAD);

    AI = (int8_t *)malloc((size_t)m * K_OK);
    BI = (int8_t *)malloc((size_t)K_OK * n);
    if (AI == NULL || BI == NULL) {
        printf("  FAIL: malloc\n");
        nfail++;
        free(AI);
        free(BI);
        return;
    }
    for (i = 0; i < m; i++) {
        for (p = 0; p < K_OK; p++) {
            AI[i * K_OK + p] = -128;
        }
    }
    for (p = 0; p < K_OK; p++) {
        for (j = 0; j < n; j++) {
            BI[p * n + j] = 127;
        }
    }

    /* the exact maximum legal |sum| = K_OK * 128 * 127 = 2147482624, which
     * is still inside int32 (INT32_MAX = 2147483647): no overflow here */
    ref_i8_matmul(AI, BI, acc, m, n, K_OK);
    for (i = 0; i < m * n; i++) {
        CHECK(acc[i] == (int64_t)-128 * 127 * K_OK);
        CHECK(acc[i] >= (int64_t)INT32_MIN && acc[i] <= (int64_t)INT32_MAX);
    }

    run_cross_kernel(AI, BI, m, n, K_OK, 1.0f, 1.0f, 0.0005f,
                     "cross-kernel boundary k=132104");

    /* one more K and the guard must reject (-2) before any integer work */
    {
        int8_t *AB = (int8_t *)malloc((size_t)m * K_BAD);
        int8_t *BB = (int8_t *)malloc((size_t)K_BAD * n);
        tensor_t *tA, *tB, *tC;
        quantization_params_t qa, qb, qout;
        gemm_config_t cfg;

        if (AB == NULL || BB == NULL) {
            printf("  FAIL: malloc\n");
            nfail++;
            free(AB);
            free(BB);
            free(AI);
            free(BI);
            return;
        }
        memset(AB, 0, (size_t)m * K_BAD);
        memset(BB, 0, (size_t)K_BAD * n);
        tA = make2d_i8(m, K_BAD, AB);
        tB = make2d_i8(K_BAD, n, BB);
        tC = make2d_f32(m, n, 0.0f);
        make_params(1.0f, 1.0f, 1.0f, &qa, &qb, &qout);
        make_cfg(m, n, K_BAD, &cfg);
        if (tA == NULL || tB == NULL || tC == NULL) {
            printf("  FAIL: tensor allocation\n");
            nfail++;
        } else {
            CHECK(matmul_int8_scalar(tA, tB, tC, &qa, &qb, NULL,
                                      &qout, cfg) == -2);
            CHECK(matmul_int8_blocked(tA, tB, tC, &qa, &qb, NULL,
                                      &qout, cfg) == -2);
        }
        tensor_free(tA);
        tensor_free(tB);
        tensor_free(tC);
        free(AB);
        free(BB);
    }

    free(AI);
    free(BI);
}

int main(void)
{
    test_known();
    test_small();
    test_remainders();
    test_exact_tiles();
    test_sizes();
    test_accumulator_boundary();
    test_validation();

    if (nfail == 0) {
        puts("matmul blocked tests OK");
        return 0;
    }
    printf("matmul blocked tests FAILED (%d)\n", nfail);
    return 1;
}