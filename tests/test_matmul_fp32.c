/*
 * test_matmul_fp32.c - scalar FP32 GEMM tests.
 *
 * Validates matmul_fp32_scalar() against an independent raw-pointer
 * reference that reproduces NumPy's matmul() to within the documented
 * 1e-5 relative tolerance. Covers:
 *   - known small values (identity + non-trivial 4x4)
 *   - alpha/beta scaling and alpha==0 shortcuts
 *   - all four transposeA/transposeB combinations
 *   - random 64x64 vs reference
 *   - non-square shapes
 *   - compute_gops() and config/shape error returns
 */

#include "matmul.h"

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

#define CHECK_Q(cond)                                                        \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("  FAIL: %s\n", #cond);                                   \
            nfail++;                                                         \
        }                                                                    \
    } while (0)

static float my_fabsf(float x)
{
    return x < 0.0f ? -x : x;
}

/* deterministic value in ~[-5, 5], reproducible per (i, j, seed) */
static float rand_val(int i, int j, int seed)
{
    unsigned int v = (unsigned int)(i * 1000 + j + seed) * 2654435761u;
    return ((float)(int)(v % 1001) - 500.0f) / 100.0f;
}

/* create a 2-D FP32 tensor, optionally seeding its buffer */
static tensor_t *make2d(int rows, int cols, const float *data)
{
    int shape[2];
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t && data) {
        memcpy(t->data, data, (size_t)rows * (size_t)cols * sizeof(float));
    }
    return t;
}

/*
 * reference matmul on raw pointers. Equivalent to numpy.matmul():
 *   C = alpha * (A @ B) + beta * C      (all transposes included)
 * `cols_A`/`cols_B` are the storage widths of A and B
 * (cols_A == k when transposeA == 0, == m when transposeA == 1; likewise B).
 */
static void ref_matmul(const float *A, const float *B, float *C,
                       int m, int n, int k,
                       int cols_A, int cols_B,
                       int tA, int tB,
                       float alpha, float beta)
{
    int i, j, p;
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            double sum = 0.0;
            for (p = 0; p < k; p++) {
                int ai, aj, bi, bj;
                if (tA) {
                    ai = p;
                    aj = i;
                } else {
                    ai = i;
                    aj = p;
                }
                if (tB) {
                    bi = j;
                    bj = p;
                } else {
                    bi = p;
                    bj = j;
                }
                sum += (double)A[ai * cols_A + aj] *
                       (double)B[bi * cols_B + bj];
            }
            C[i * n + j] = (float)((double)alpha * sum +
                                   (double)beta * C[i * n + j]);
        }
    }
}

/* numpy.allclose-style: |a - b| <= 1e-5 + 1e-5 * |b| */
static int close_ref(const float *got, const float *ref, int count)
{
    int i;
    for (i = 0; i < count; i++) {
        float d = my_fabsf(got[i] - ref[i]);
        float a = my_fabsf(ref[i]);
        if (d > 1e-5f + 1e-5f * a) {
            return 0;
        }
    }
    return 1;
}

/* create tensors, run the kernel and compare with the reference */
static void run_and_check(const float *A, int rows_A, int cols_A,
                          const float *B, int rows_B, int cols_B,
                          const float *C_init, int m, int n, int k,
                          int transA, int transB, float alpha, float beta)
{
    tensor_t *tensA, *tensB, *tensC;
    float *C_ref;
    gemm_config_t cfg;
    int col_cols_A = transA ? m : k; /* effective storage width of A */
    int col_cols_B = transB ? k : n; /* effective storage width of B */

    tensA = make2d(rows_A, cols_A, A);
    tensB = make2d(rows_B, cols_B, B);
    tensC = make2d(m, n, C_init);

    if (tensA == NULL || tensB == NULL || tensC == NULL) {
        printf("  FAIL: tensor allocation\n");
        nfail++;
        tensor_free(tensA);
        tensor_free(tensB);
        tensor_free(tensC);
        return;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = m;
    cfg.n = n;
    cfg.k = k;
    cfg.transposeA = transA;
    cfg.transposeB = transB;
    cfg.alpha = alpha;
    cfg.beta = beta;
    cfg.num_threads = 1;

    C_ref = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    if (C_ref == NULL) {
        printf("  FAIL: malloc\n");
        nfail++;
        tensor_free(tensA);
        tensor_free(tensB);
        tensor_free(tensC);
        return;
    }
    memcpy(C_ref, C_init, (size_t)m * (size_t)n * sizeof(float));

    CHECK(matmul_fp32_scalar(tensA, tensB, tensC, cfg) == 0);
    ref_matmul(A, B, C_ref, m, n, k, col_cols_A, col_cols_B,
               transA, transB, alpha, beta);
    CHECK(close_ref((const float *)tensC->data, C_ref, m * n));

    free(C_ref);
    tensor_free(tensA);
    tensor_free(tensB);
    tensor_free(tensC);
}

/* ------------------------------------------------------------------ */
/* cases                                                               */
/* ------------------------------------------------------------------ */

static void test_basic(void)
{
    float A[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float B[16] = {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
    float Z[16] = {0};

    printf("[basic 4x4, alpha=1 beta=0]\n");
    run_and_check(A, 4, 4, B, 4, 4, Z, 4, 4, 4, 0, 0, 1.0f, 0.0f);
}

static void test_identity(void)
{
    float A[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float I[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float Z[16] = {0};

    printf("[identity B: C == A]\n");
    run_and_check(A, 4, 4, I, 4, 4, Z, 4, 4, 4, 0, 0, 1.0f, 0.0f);
}

static void test_alpha_beta(void)
{
    float A[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float B[16] = {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
    float C1[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

    printf("[alpha=0.5 beta=0.3, nonzero C]\n");
    run_and_check(A, 4, 4, B, 4, 4, C1, 4, 4, 4, 0, 0, 0.5f, 0.3f);
}

static void test_alpha_zero(void)
{
    float A[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float B[16] = {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
    float C1[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

    printf("[alpha=0 shortcuts]\n");
    run_and_check(A, 4, 4, B, 4, 4, C1, 4, 4, 4, 0, 0, 0.0f, 0.0f);
    run_and_check(A, 4, 4, B, 4, 4, C1, 4, 4, 4, 0, 0, 0.0f, 1.0f);
}

static void test_transpose_case(int tA, int tB)
{
    /* effective matmul: m=4, n=3, k=5 */
    int m = 4, n = 3, k = 5;
    int rows_A = tA ? k : m, cols_A = tA ? m : k;
    int rows_B = tB ? n : k, cols_B = tB ? k : n;
    float *A, *B, *C_init;
    int i, j;
    char label[64];

    A = (float *)malloc((size_t)rows_A * (size_t)cols_A * sizeof(float));
    B = (float *)malloc((size_t)rows_B * (size_t)cols_B * sizeof(float));
    C_init = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    if (A == NULL || B == NULL || C_init == NULL) {
        printf("  FAIL: malloc in transpose test\n");
        nfail++;
        free(A);
        free(B);
        free(C_init);
        return;
    }

    /* stored layouts differ per transpose, values stay deterministic */
    for (i = 0; i < rows_A; i++) {
        for (j = 0; j < cols_A; j++) {
            A[i * cols_A + j] = tA ? rand_val(j, i, 1) : rand_val(i, j, 1);
        }
    }
    for (i = 0; i < rows_B; i++) {
        for (j = 0; j < cols_B; j++) {
            B[i * cols_B + j] = tB ? rand_val(j, i, 2) : rand_val(i, j, 2);
        }
    }
    for (i = 0; i < m * n; i++) {
        C_init[i] = (float)((i % 3) + 1); /* 1..3, deterministic nonzero */
    }

    sprintf(label, "[transpose A=%d B=%d (m=%d n=%d k=%d)]",
            tA, tB, m, n, k);
    printf("%s\n", label);
    run_and_check(A, rows_A, cols_A, B, rows_B, cols_B, C_init,
                  m, n, k, tA, tB, 1.0f, 0.0f);
    run_and_check(A, rows_A, cols_A, B, rows_B, cols_B, C_init,
                  m, n, k, tA, tB, 0.5f, 0.2f);

    free(A);
    free(B);
    free(C_init);
}

static void test_transposes(void)
{
    test_transpose_case(0, 0);
    test_transpose_case(1, 0);
    test_transpose_case(0, 1);
    test_transpose_case(1, 1);
}

static void test_random_64x64(void)
{
    int m = 64, n = 64, k = 64;
    float *A, *B, *C_ref, *C_init;
    tensor_t *tA, *tB, *tC;
    gemm_config_t cfg;
    int shape[2];
    int idx[2];
    int i, j;

    printf("[random 64x64 vs reference]\n");

    A = (float *)malloc((size_t)m * (size_t)k * sizeof(float));
    B = (float *)malloc((size_t)k * (size_t)n * sizeof(float));
    C_init = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    C_ref = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    if (A == NULL || B == NULL || C_init == NULL || C_ref == NULL) {
        printf("  FAIL: malloc in 64x64 test\n");
        nfail++;
        free(A);
        free(B);
        free(C_init);
        free(C_ref);
        return;
    }

    for (i = 0; i < m; i++)
        for (j = 0; j < k; j++)
            A[i * k + j] = rand_val(i, j, 1);
    for (i = 0; i < k; i++)
        for (j = 0; j < n; j++)
            B[i * n + j] = rand_val(i, j, 2);
    for (i = 0; i < m * n; i++)
        C_init[i] = 0.25f * (float)(i % 7); /* small nonzero */

    shape[0] = m; shape[1] = k;
    tA = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = k; shape[1] = n;
    tB = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = m; shape[1] = n;
    tC = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (tA == NULL || tB == NULL || tC == NULL) {
        printf("  FAIL: tensor allocation\n");
        nfail++;
        free(A); free(B); free(C_init); free(C_ref);
        tensor_free(tA); tensor_free(tB); tensor_free(tC);
        return;
    }

    for (i = 0; i < m; i++) {
        for (j = 0; j < k; j++) {
            idx[0] = i;
            idx[1] = j;
            tensor_set_f32(tA, idx, A[i * k + j]);
        }
    }
    for (i = 0; i < k; i++) {
        for (j = 0; j < n; j++) {
            idx[0] = i;
            idx[1] = j;
            tensor_set_f32(tB, idx, B[i * n + j]);
        }
    }
    memcpy(tC->data, C_init, (size_t)m * (size_t)n * sizeof(float));

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = m; cfg.n = n; cfg.k = k;
    cfg.alpha = 1.0f; cfg.beta = 0.0f;
    cfg.num_threads = 1;
    CHECK(matmul_fp32_scalar(tA, tB, tC, cfg) == 0);

    memcpy(C_ref, C_init, (size_t)m * (size_t)n * sizeof(float));
    ref_matmul(A, B, C_ref, m, n, k, k, n, 0, 0, 1.0f, 0.0f);
    CHECK(close_ref((const float *)tC->data, C_ref, m * n));

    free(A); free(B); free(C_init); free(C_ref);
    tensor_free(tA); tensor_free(tB); tensor_free(tC);
}

static void test_non_square(void)
{
    float *A, *B, *C_ref, *C_init;
    tensor_t *tA, *tB, *tC;
    gemm_config_t cfg;
    int shape[2];
    int cases[3] = {1, 2, 3}; /* case 1: 32x64 k=48; 2: 64x32 k=48; 3: 3x5x7 */
    int m, n, k;
    int i, j, c;

    printf("[non-square shapes]\n");

    for (c = 0; c < 3; c++) {
        switch (cases[c]) {
        case 1: m = 32; n = 64; k = 48; break;
        case 2: m = 64; n = 32; k = 48; break;
        default:
            m = 3; n = 5; k = 7; break;
        }

        A = (float *)malloc((size_t)m * (size_t)k * sizeof(float));
        B = (float *)malloc((size_t)k * (size_t)n * sizeof(float));
        C_init = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
        C_ref = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
        if (!A || !B || !C_init || !C_ref) {
            printf("  FAIL: malloc\n");
            nfail++;
            free(A); free(B); free(C_init); free(C_ref);
            continue;
        }
        for (i = 0; i < m; i++)
            for (j = 0; j < k; j++)
                A[i * k + j] = rand_val(i, j, c + 1);
        for (i = 0; i < k; i++)
            for (j = 0; j < n; j++)
                B[i * n + j] = rand_val(i, j, c + 5);
        for (i = 0; i < m * n; i++)
            C_init[i] = 0.0f;

        shape[0] = m; shape[1] = k;
        tA = tensor_create(DTYPE_FLOAT32, 2, shape);
        shape[0] = k; shape[1] = n;
        tB = tensor_create(DTYPE_FLOAT32, 2, shape);
        shape[0] = m; shape[1] = n;
        tC = tensor_create(DTYPE_FLOAT32, 2, shape);
        if (!tA || !tB || !tC) {
            printf("  FAIL: tensor allocation\n");
            nfail++;
            free(A); free(B); free(C_init); free(C_ref);
            tensor_free(tA); tensor_free(tB); tensor_free(tC);
            continue;
        }
        memcpy(tA->data, A, (size_t)m * (size_t)k * sizeof(float));
        memcpy(tB->data, B, (size_t)k * (size_t)n * sizeof(float));
        memcpy(tC->data, C_init, (size_t)m * (size_t)n * sizeof(float));

        memset(&cfg, 0, sizeof(cfg));
        cfg.m = m; cfg.n = n; cfg.k = k;
        cfg.alpha = 1.0f; cfg.beta = 0.0f;
        cfg.num_threads = 1;
        CHECK(matmul_fp32_scalar(tA, tB, tC, cfg) == 0);

        memcpy(C_ref, C_init, (size_t)m * (size_t)n * sizeof(float));
        ref_matmul(A, B, C_ref, m, n, k, k, n, 0, 0, 1.0f, 0.0f);
        CHECK(close_ref((const float *)tC->data, C_ref, m * n));

        printf("  (%dx%d @ %dx%d ok)\n", m, k, k, n);
        free(A); free(B); free(C_init); free(C_ref);
        tensor_free(tA); tensor_free(tB); tensor_free(tC);
    }
}

static void test_compute_gops(void)
{
    float gops;

    printf("[compute_gops]\n");
    /* 2 * 64 * 64 * 64 = 524288 flops; at 1s -> 5.24288e-4 gops */
    gops = compute_gops(64, 64, 64, 1.0f);
    CHECK(gops > 5.2e-4f && gops < 5.3e-4f);

    CHECK(compute_gops(0, 64, 64, 1.0f) == 0.0f);
    CHECK(compute_gops(64, 64, 64, 0.0f) == 0.0f);
    CHECK(compute_gops(64, 64, 64, -1.0f) == 0.0f);
}

static void test_validation(void)
{
    float A[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    float B[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float Z[16] = {0};
    tensor_t *tA, *tB, *tC, *tBad;
    gemm_config_t cfg;

    printf("[config/shape validation]\n");

    tA = make2d(4, 4, A);
    tB = make2d(4, 4, B);
    tC = make2d(4, 4, Z);
    tBad = make2d(3, 4, A); /* shape mismatch on purpose */

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = 4; cfg.n = 4; cfg.k = 4;
    cfg.alpha = 1.0f; cfg.beta = 0.0f;
    cfg.num_threads = 1;

    CHECK(matmul_fp32_scalar(tA, tB, tC, cfg) == 0);   /* baseline */

    /* shape errors -> -1 */
    CHECK(matmul_fp32_scalar(NULL, tB, tC, cfg) == -1);
    CHECK(matmul_fp32_scalar(tA, NULL, tC, cfg) == -1);
    CHECK(matmul_fp32_scalar(tA, tB, NULL, cfg) == -1);
    CHECK(matmul_fp32_scalar(tBad, tB, tC, cfg) == -1);

    /* config errors -> -2 */
    {
        gemm_config_t bad = cfg;
        bad.num_threads = 0;
        CHECK(matmul_fp32_scalar(tA, tB, tC, bad) == -2);
        bad.num_threads = GEMM_MAX_THREADS + 1;
        CHECK(matmul_fp32_scalar(tA, tB, tC, bad) == -2);
        bad = cfg;
        bad.transposeA = 2;
        CHECK(matmul_fp32_scalar(tA, tB, tC, bad) == -2);
        bad = cfg;
        bad.transposeB = 2;
        CHECK(matmul_fp32_scalar(tA, tB, tC, bad) == -2);
        bad = cfg;
        bad.m = 0;
        CHECK(matmul_fp32_scalar(tA, tB, tC, bad) == -2);
        bad = cfg;
        bad.k = -4;
        CHECK(matmul_fp32_scalar(tA, tB, tC, bad) == -2);
    }

    /* standalone shape validator */
    CHECK(validate_gemm_shapes(tA, tB, tC, 0, 0) == 0);
    CHECK(validate_gemm_shapes(tBad, tB, tC, 0, 0) == -1);
    CHECK(validate_gemm_shapes(NULL, tB, tC, 0, 0) == -1);

    tensor_free(tA);
    tensor_free(tB);
    tensor_free(tC);
    tensor_free(tBad);
}

int main(void)
{
    test_basic();
    test_identity();
    test_alpha_beta();
    test_alpha_zero();
    test_transposes();
    test_random_64x64();
    test_non_square();
    test_compute_gops();
    test_validation();

    if (nfail == 0) {
        puts("matmul fp32 tests OK");
        return 0;
    }
    printf("matmul fp32 tests FAILED (%d)\n", nfail);
    return 1;
}