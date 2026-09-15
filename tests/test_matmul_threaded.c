/*
 * test_matmul_threaded.c - multi-threaded INT8 blocked GEMM tests.
 *
 * Validates matmul_int8_blocked_threaded() in three ways:
 *   - bit-for-bit identical output to the single-threaded blocked kernel
 *     for every thread count in {1, 2, 4, 8}. Row partitioning must not
 *     change a single result: each thread runs the identical dot-product
 *     order on its own rows, so FP32 dequant / INT8 requant are exact.
 *   - edge shapes where some threads get zero rows (m < num_threads), and
 *     shapes with tile remainders in m, n and k (the partitioning is
 *     independent of the MC/KC/NC tiling).
 *   - the shared validation matrix (num_threads 0 / > GEMM_MAX_THREADS).
 *
 * Finally, on tidier sizes we print a
 *     ThreadCount | Time_ms | Speedup | Expected_Speedup
 * table so the documented 4C/8T scaling (1->2 ~1.8x, 1->4 ~3.6x,
 * 1->8 ~3.8-4.0x, SMT saturation with shared L3 bandwidth) can be
 * eyeballed against reality.
 */

#include "ie_timer.h"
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

static tensor_t *make2d_f32(int rows, int cols)
{
    int shape[2];
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t) {
        memset(t->data, 0, (size_t)rows * (size_t)cols * sizeof(float));
    }
    return t;
}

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

static void make_cfg(int m, int n, int k, int num_threads, gemm_config_t *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->m = m;
    cfg->n = n;
    cfg->k = k;
    cfg->alpha = 1.0f;
    cfg->beta = 0.0f;
    cfg->num_threads = num_threads;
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

/*
 * Reference (single-threaded blocked) vs the threaded entry at each thread
 * count in {1,2,4,8}: outputs must be bit-identical for both FP32 and
 * INT8 destination storage.
 */
static void run_threads_match(const int8_t *A, const int8_t *B,
                              int m, int n, int k,
                              float scaleA, float scaleB, float scaleOut,
                              const char *label)
{
    static const int thread_counts[4] = {1, 2, 4, 8};
    tensor_t *tA, *tB;
    tensor_t *cref, *cthr, *cref8, *cthr8;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int t;

    printf("[%s]\n", label);

    tA = make2d_i8(m, k, A);
    tB = make2d_i8(k, n, B);
    cref = make2d_f32(m, n);
    cthr = make2d_f32(m, n);
    cref8 = make2d_i8(m, n, NULL);
    cthr8 = make2d_i8(m, n, NULL);
    if (!tA || !tB || !cref || !cthr || !cref8 || !cthr8) {
        printf("  FAIL: allocation in %s\n", label);
        nfail++;
        tensor_free(tA); tensor_free(tB);
        tensor_free(cref); tensor_free(cthr);
        tensor_free(cref8); tensor_free(cthr8);
        return;
    }

    make_params(scaleA, scaleB, scaleOut, &qa, &qb, &qout);

    /* reference is the single-threaded blocked kernel (threads == 1) */
    make_cfg(m, n, k, 1, &cfg);
    CHECK(matmul_int8_blocked_threaded(tA, tB, cref, &qa, &qb, NULL, &qout,
                                        cfg) == 0);
    CHECK(matmul_int8_blocked_threaded(tA, tB, cref8, &qa, &qb, NULL, &qout,
                                        cfg) == 0);

    for (t = 0; t < 4; t++) {
        int tc = thread_counts[t];
        make_cfg(m, n, k, tc, &cfg);
        CHECK(matmul_int8_blocked_threaded(tA, tB, cthr, &qa, &qb, NULL,
                                            &qout, cfg) == 0);
        CHECK(memcmp(cref->data, cthr->data,
                     (size_t)m * (size_t)n * 4) == 0);
        CHECK(matmul_int8_blocked_threaded(tA, tB, cthr8, &qa, &qb, NULL,
                                            &qout, cfg) == 0);
        CHECK(memcmp(cref8->data, cthr8->data, (size_t)m * (size_t)n) == 0);
    }

    tensor_free(tA); tensor_free(tB);
    tensor_free(cref); tensor_free(cthr);
    tensor_free(cref8); tensor_free(cthr8);
}

/* m smaller than the thread count: trailing threads get zero rows */
static void test_zero_row_threads(void)
{
    const int m = 2, n = 4, k = 4;
    int8_t A[8]  = {-3, 1, 0, 4, 2, -2, 5, -1};
    int8_t B[16] = {1, -1, 2, 0, -4, 3, 0, 1, 2, -2, 1, 3, 0, 1, -1, 2};
    tensor_t *tA, *tB, *cref, *cthr;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;

    printf("[zero-row threads m=2 num_threads=4]\n");

    tA = make2d_i8(m, k, A);
    tB = make2d_i8(k, n, B);
    cref = make2d_f32(m, n);
    cthr = make2d_f32(m, n);
    if (!tA || !tB || !cref || !cthr) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(tA); tensor_free(tB);
        tensor_free(cref); tensor_free(cthr);
        return;
    }

    make_params(0.25f, 0.5f, 1.0f, &qa, &qb, &qout);

    make_cfg(m, n, k, 1, &cfg);
    CHECK(matmul_int8_blocked_threaded(tA, tB, cref, &qa, &qb, NULL, &qout,
                                        cfg) == 0);
    make_cfg(m, n, k, 4, &cfg);
    CHECK(matmul_int8_blocked_threaded(tA, tB, cthr, &qa, &qb, NULL, &qout,
                                        cfg) == 0);
    CHECK(memcmp(cref->data, cthr->data,
                 (size_t)m * (size_t)n * 4) == 0);

    tensor_free(tA); tensor_free(tB);
    tensor_free(cref); tensor_free(cthr);
}

static void test_validation(void)
{
    int8_t A[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    int8_t B[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    tensor_t *tA, *tB, *tC;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;

    printf("[threaded validation: num_threads range]\n");

    tA = make2d_i8(4, 4, A);
    tB = make2d_i8(4, 4, B);
    tC = make2d_f32(4, 4);
    if (!tA || !tB || !tC) {
        printf("  FAIL: allocation in validation test\n");
        nfail++;
        tensor_free(tA); tensor_free(tB); tensor_free(tC);
        return;
    }

    make_params(0.1f, 0.1f, 1.0f, &qa, &qb, &qout);
    make_cfg(4, 4, 4, 2, &cfg);

    CHECK(matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL, &qout,
                                        cfg) == 0);

    /* shared validation must reject the same inputs as the blocked entry */
    {
        gemm_config_t bad = cfg;
        bad.num_threads = 0;
        CHECK(matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL,
                                            &qout, bad) == -2);
        bad = cfg;
        bad.num_threads = GEMM_MAX_THREADS + 1;
        CHECK(matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL,
                                            &qout, bad) == -2);
        bad = cfg;
        bad.alpha = 0.5f;
        CHECK(matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL,
                                            &qout, bad) == -2);
        bad = cfg;
        bad.transposeA = 1;
        CHECK(matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL,
                                            &qout, bad) == -2);
        bad = cfg;
        bad.k = 200000;
        CHECK(matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL,
                                            &qout, bad) == -2);
    }

    /* tensor errors propagate -> -1 */
    CHECK(matmul_int8_blocked_threaded(NULL, tB, tC, &qa, &qb, NULL,
                                        &qout, cfg) == -1);

    tensor_free(tA); tensor_free(tB); tensor_free(tC);
}

/*
 * Time the threaded entry at each thread count and print the speedup
 * table for the documented 4C/8T scaling expectations.
 */
static void test_speedup(void)
{
    static const int thread_counts[4] = {1, 2, 4, 8};
    enum { M = 512, N = 512, K = 512, WARM = 3, ITERS = 5 };
    static const double expected[4] = {1.0, 1.8, 3.6, 3.9};
    int8_t *A, *B;
    tensor_t *tA, *tB, *tC;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    double time_ms[4];
    int i, t;

    printf("[speedup table 512x512x512, %d warmup + %d timed]\n",
           WARM, ITERS);

    A = (int8_t *)malloc((size_t)M * K);
    B = (int8_t *)malloc((size_t)K * N);
    if (A == NULL || B == NULL) {
        printf("  FAIL: malloc\n");
        nfail++;
        free(A);
        free(B);
        return;
    }
    fill_rand_A(A, M, K, 55);
    fill_rand_B(B, K, N, 66);
    tA = make2d_i8(M, K, A);
    tB = make2d_i8(K, N, B);
    tC = make2d_f32(M, N);
    if (!tA || !tB || !tC) {
        printf("  FAIL: tensor allocation\n");
        nfail++;
        tensor_free(tA); tensor_free(tB); tensor_free(tC);
        free(A); free(B);
        return;
    }

    make_params(0.002f, 0.002f, 1.0f, &qa, &qb, &qout);

    for (t = 0; t < 4; t++) {
        uint64_t t0, t1;
        make_cfg(M, N, K, thread_counts[t], &cfg);
        for (i = 0; i < WARM; i++) {
            CHECK(matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL,
                                                &qout, cfg) == 0);
        }
        t0 = ie_now_ns();
        for (i = 0; i < ITERS; i++) {
            if (matmul_int8_blocked_threaded(tA, tB, tC, &qa, &qb, NULL,
                                             &qout, cfg) != 0) {
                printf("  FAIL: run failed at %d thread(s)\n",
                       thread_counts[t]);
                nfail++;
            }
        }
        t1 = ie_now_ns();
        time_ms[t] = (double)(t1 - t0) / 1e6;
    }

    printf("  %-12s %-10s %-9s %-s\n", "ThreadCount", "Time_ms",
           "Speedup", "Expected_Speedup");
    for (t = 0; t < 4; t++) {
        double speed = t == 0 ? 1.0 : time_ms[0] / time_ms[t];
        printf("  %-12d %-10.2f %-9.2f x%.2f\n", thread_counts[t],
               time_ms[t], speed, expected[t]);
    }

    tensor_free(tA); tensor_free(tB); tensor_free(tC);
    free(A); free(B);
}

int main(void)
{
    /* correctness: tile remainders in m (412 = 6*64+28), n (100) and
     * k (576 = 512+64) plus the 8-thread partition remainder (412 = 8*51+4) */
    {
        enum { M = 412, N = 100, K = 576 };
        int8_t *A = (int8_t *)malloc((size_t)M * K);
        int8_t *B = (int8_t *)malloc((size_t)K * N);
        if (A == NULL || B == NULL) {
            printf("  FAIL: malloc\n");
            nfail++;
            free(A); free(B);
        } else {
            fill_rand_A(A, M, K, 21);
            fill_rand_B(B, K, N, 33);
            run_threads_match(A, B, M, N, K, 0.003f, 0.007f, 2.0f,
                              "remainders 412x100 k=576");
            free(A);
            free(B);
        }
    }

    /* exact tile multiples for a clean sweep */
    {
        enum { M = 256, N = 128, K = 1024 };
        int8_t *A = (int8_t *)malloc((size_t)M * K);
        int8_t *B = (int8_t *)malloc((size_t)K * N);
        if (A == NULL || B == NULL) {
            printf("  FAIL: malloc\n");
            nfail++;
            free(A); free(B);
        } else {
            fill_rand_A(A, M, K, 41);
            fill_rand_B(B, K, N, 42);
            run_threads_match(A, B, M, N, K, 0.002f, 0.002f, 1.0f,
                              "exact tiles 256x128 k=1024");
            free(A);
            free(B);
        }
    }

    test_zero_row_threads();
    test_validation();
    test_speedup();

    if (nfail == 0) {
        puts("matmul threaded tests OK");
        return 0;
    }
    printf("matmul threaded tests FAILED (%d)\n", nfail);
    return 1;
}