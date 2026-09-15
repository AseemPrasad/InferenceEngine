/*
 * test_matmul_avx2.c - AVX2 SIMD INT8 GEMM tests.
 *
 * The SIMD kernel promises BIT-IDENTICAL output to matmul_int8_blocked()
 * (both are exact-int32 accumulations in the same v1 contract), so every
 * case here runs both kernels into FP32 and INT8 tensors and memcmp's
 * them. A cross-check against the int64 exact reference guards against the
 * hypothetical where both kernels share a bug.
 *
 * Coverage:
 *   - edge values (-128 * 127 etc.) and sub-tile shapes
 *   - j-tail paths: j_span < 32 (fully scalar tail), 32 <= j_span < 64
 *     (n_vec == 1 + scalar tail), j_span == 64 (two SIMD units, no tail)
 *   - tile remainders in m/n/k (132x132 k=520), exact tile multiples
 *     (128x128 k=1024) and the benchmark sizes 64/128/256/512
 *   - the shared validation matrix (identical to the blocked entry, since
 *     both go through ie_validate_blocked_gemm)
 *
 * On machines without AVX2 (or a build without -mavx2) the entry falls
 * back to matmul_int8_blocked(), so every memcmp below still holds -- the
 * test doubles as a fallback-path smoke test.
 *
 * Timing sections:
 *   - benchmark: GOPS table for Scalar | Blocked | AVX2 at 64/128/256/512
 *     plus the AVX2-vs-scalar speedup (monotonic ns timer; see ie_timer.h).
 *   - fallback: verifies the two runtime AVX2 gates agree
 *     (ie_has_avx2() vs detect_cpu_features().has_avx2) and reports which
 *     path the suite exercised on this host.
 */

/* clock_gettime needs this defined before any libc header on Linux. */
#define _POSIX_C_SOURCE 200809L

#include "cpu_features.h"
#include "ie_timer.h"
#include "inference.h"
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
    size_t i, count;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t) {
        count = (size_t)rows * (size_t)cols;
        for (i = 0; i < count; i++) {
            ((float *)t->data)[i] = 0.0f;
        }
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

static float my_fabsf(float x)
{
    return x < 0.0f ? -x : x;
}

/* int32 dot is exact, only the final float multiply rounds */
static int close_buf(const float *got, const float *ref, int count,
                     float scaleA, float scaleB)
{
    int i;
    for (i = 0; i < count; i++) {
        float d = my_fabsf(got[i] - ref[i]);
        float a = my_fabsf((float)ref[i] * scaleA * scaleB);
        if (d > 1e-4f + 1e-4f * a) {
            printf("    mismatch @%d: got %.9g ref %.9g\n", i, got[i],
                   (float)ref[i] * scaleA * scaleB);
            return 0;
        }
    }
    return 1;
}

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

/* avx2 vs blocked must be BIT-IDENTICAL (FP32 and INT8 out), and the FP32
 * result must sit on the exact int64 reference. Highlight the SIMD shape so
 * the tail paths are visible in the log. */
static void run_avx2_case(const int8_t *A, const int8_t *B,
                          int m, int n, int k,
                          float scaleA, float scaleB, float scaleOut,
                          const char *label)
{
    tensor_t *tA, *tB;
    tensor_t *cbk, *cavx, *cbk8, *cavx8;
    int64_t *acc;
    float *ref;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int i;

    printf("[%s]\n", label);

    tA = make2d_i8(m, k, A);
    tB = make2d_i8(k, n, B);
    cbk = make2d_f32(m, n);
    cavx = make2d_f32(m, n);
    cbk8 = make2d_i8(m, n, NULL);
    cavx8 = make2d_i8(m, n, NULL);
    acc = (int64_t *)malloc((size_t)m * (size_t)n * sizeof(int64_t));
    ref = (float *)malloc((size_t)m * (size_t)n * sizeof(float));
    if (!tA || !tB || !cbk || !cavx || !cbk8 || !cavx8 || !acc || !ref) {
        printf("  FAIL: allocation in %s\n", label);
        nfail++;
        tensor_free(tA); tensor_free(tB);
        tensor_free(cbk); tensor_free(cavx);
        tensor_free(cbk8); tensor_free(cavx8);
        free(acc);
        free(ref);
        return;
    }

    ref_i8_matmul(A, B, acc, m, n, k);

    make_params(scaleA, scaleB, scaleOut, &qa, &qb, &qout);
    make_cfg(m, n, k, &cfg);

    CHECK(matmul_int8_blocked(tA, tB, cbk, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(matmul_int8_avx2(tA, tB, cavx, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(memcmp(cbk->data, cavx->data, (size_t)m * (size_t)n * 4) == 0);

    for (i = 0; i < m * n; i++) {
        ref[i] = (float)acc[i] * scaleA * scaleB;
    }
    CHECK(close_buf((const float *)cavx->data, ref, m * n, 1.0f, 1.0f));

    CHECK(matmul_int8_blocked(tA, tB, cbk8, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(matmul_int8_avx2(tA, tB, cavx8, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(memcmp(cbk8->data, cavx8->data, (size_t)m * (size_t)n) == 0);

    tensor_free(tA); tensor_free(tB);
    tensor_free(cbk); tensor_free(cavx);
    tensor_free(cbk8); tensor_free(cavx8);
    free(acc);
    free(ref);
}

/* ------------------------------------------------------------------ */
/* cases                                                               */
/* ------------------------------------------------------------------ */

static void test_known(void)
{
    int8_t A[6] = {-128, 127, 0, -1, 1, -128};
    int8_t B[6] = {127, -128, -128, -1, 127, 127};

    printf("[int8 edge values incl. -128*127 = -16256]\n");
    run_avx2_case(A, B, 2, 2, 3, 0.5f, 0.25f, 1.0f,
                  "avx2 2x3 @ 3x2 edge values");
}

static void test_j_tail_paths(void)
{
    /* j_span values that select every SIMD geometry:
     *   n= 4:  j_span= 4  -> n_vec=0, all-scalar tail (j_span < VWIDTH)
     *   n=20:  j_span=20  -> n_vec=0, all-scalar tail
     *   n=36:  j_span=36  -> n_vec=1 (cols 0..31) + 4-column scalar tail
     *   n=48:  j_span=48  -> n_vec=1 + 16-column scalar tail
     *   n=64:  j_span=64  -> n_vec=2, no tail */
    static const int ns[5] = {4, 20, 36, 48, 64};
    enum { M = 37, K = 40 };
    int8_t *A, *B;
    int s;
    char label[64];

    printf("[j-tail path coverage n=4/20/36/48/64]\n");
    A = (int8_t *)malloc((size_t)M * K);
    B = (int8_t *)malloc((size_t)K * 64);
    if (A == NULL || B == NULL) {
        printf("  FAIL: malloc\n");
        nfail++;
        free(A);
        free(B);
        return;
    }
    fill_rand_A(A, M, K, 7);
    fill_rand_B(B, K, 64, 8);
    for (s = 0; s < 5; s++) {
        snprintf(label, sizeof(label), "avx2 tail n=%d (j_span=%d)",
                 ns[s], ns[s]);
        run_avx2_case(A, B, M, ns[s], K, 0.006f, 0.011f, 1.5f, label);
    }
    free(A);
    free(B);
}

static void test_remainders(void)
{
    /* m/n NOT multiples of MC/NC (64): 132 = 2*64 + 4; k NOT a multiple
     * of KC (512): 520 = 512 + 8. Exercises every remainder path. */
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
    run_avx2_case(A, B, m, n, k, 0.003f, 0.007f, 2.0f,
                  "avx2 132x132 k=520");
    free(A);
    free(B);
}

static void test_sizes(void)
{
    /* all benchmark sizes must stay bit-identical to blocked */
    static const int sizes[4] = {64, 128, 256, 512};
    int s;

    printf("[bit-identical at benchmark sizes 64/128/256/512]\n");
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
        snprintf(label, sizeof(label), "avx2 %dx%dx%d", m, n, k);
        run_avx2_case(A, B, m, n, k, 0.002f, 0.002f, 1.0f, label);
        free(A);
        free(B);
    }
}

static void test_exact_tiles(void)
{
    /* perfect tile fill: 128 = 2*64, 1024 = 2*512 (no remainders at all) */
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
    run_avx2_case(A, B, m, n, k, 0.002f, 0.002f, 1.0f,
                  "avx2 128x128 k=1024");
    free(A);
    free(B);
}

static void test_validation(void)
{
    int8_t A[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    int8_t B[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    tensor_t *tA, *tB, *tC;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;

    printf("[shared config/shape/param validation]\n");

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
    make_cfg(4, 4, 4, &cfg);

    CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, &qout, &qout, cfg) == 0);

    /* config errors -> -2 (shared ie_validate_blocked_gemm path) */
    {
        gemm_config_t bad = cfg;
        bad.transposeA = 1;
        CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.transposeB = 1;
        CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.num_threads = 0;
        CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.num_threads = GEMM_MAX_THREADS + 1;
        CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.alpha = 0.5f;
        CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
        bad = cfg;
        bad.k = 200000;
        CHECK(matmul_int8_avx2(tA, tB, tC, &qa, &qb, NULL, &qout, bad) == -2);
    }

    /* tensor / param errors -> -1 / -2 */
    CHECK(matmul_int8_avx2(NULL, tB, tC, &qa, &qb, NULL, &qout, cfg) == -1);
    CHECK(matmul_int8_avx2(tA, tB, tC, NULL, &qb, NULL, &qout, cfg) == -2);
    {
        quantization_params_t bad = qa;
        bad.scale = 0.0f;
        CHECK(matmul_int8_avx2(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
        bad = qa;
        bad.zero_point = 1;
        CHECK(matmul_int8_avx2(tA, tB, tC, &bad, &qb, NULL, &qout, cfg) == -2);
    }

    tensor_free(tA); tensor_free(tB); tensor_free(tC);
}

typedef int (*int8_gemm_fn)(tensor_t *, tensor_t *, tensor_t *,
                            quantization_params_t *, quantization_params_t *,
                            quantization_params_t *, quantization_params_t *,
                            gemm_config_t);

/* time one kernel call on a ready-to-run triple; ms-resolution ns timer */
static float timed_gemm(int8_gemm_fn fn, tensor_t *tA, tensor_t *tB,
                        tensor_t *tC, quantization_params_t *qa,
                        quantization_params_t *qb, quantization_params_t *qout,
                        gemm_config_t cfg)
{
    uint64_t t0 = ie_now_ns();
    if (fn(tA, tB, tC, qa, qb, NULL, qout, cfg) != 0) {
        printf("  FAIL: kernel returned an error under timing\n");
        nfail++;
    }
    return (float)((double)(ie_now_ns() - t0) * 1e-9);
}

/*
 * GOPS table: Scalar | Blocked | AVX2 at the benchmark sizes, plus the
 * AVX2-vs-scalar speedup. Nothing is asserted for the ratios (they depend
 * on the host); correctness is guaranteed by a bit-identity sanity check
 * per size before the timed reps run.
 */
static void test_benchmark(void)
{
    static const int sizes[4] = {64, 128, 256, 512};
    const int warmup = 2;
    const int reps = 3;
    int s, r;

    printf("[benchmark: Scalar | Blocked | AVX2 GOPS, AVX2 vs scalar]\n");
    printf("  size       Scalar_GOPS  Blocked_GOPS   AVX2_GOPS  vs_scalar\n");

    for (s = 0; s < 4; s++) {
        int m = sizes[s], n = sizes[s], k = sizes[s];
        int8_t *Ab, *Bb;
        tensor_t *tA, *tB, *cS, *cB, *cV;
        quantization_params_t qa, qb, qout;
        gemm_config_t cfg;
        float secS = 0.0f, secB = 0.0f, secV = 0.0f;

        Ab = (int8_t *)malloc((size_t)m * k);
        Bb = (int8_t *)malloc((size_t)k * n);
        if (Ab == NULL || Bb == NULL) {
            printf("  FAIL: malloc at benchmark size %d\n", sizes[s]);
            nfail++;
            free(Ab);
            free(Bb);
            continue;
        }
        fill_rand_A(Ab, m, k, 50 + s);
        fill_rand_B(Bb, k, n, 60 + s);
        tA = make2d_i8(m, k, Ab);
        tB = make2d_i8(k, n, Bb);
        cS = make2d_f32(m, n);
        cB = make2d_f32(m, n);
        cV = make2d_f32(m, n);
        if (!tA || !tB || !cS || !cB || !cV) {
            printf("  FAIL: allocation at benchmark size %d\n", sizes[s]);
            nfail++;
            tensor_free(tA); tensor_free(tB);
            tensor_free(cS); tensor_free(cB); tensor_free(cV);
            free(Ab);
            free(Bb);
            continue;
        }

        make_params(0.005f, 0.005f, 1.0f, &qa, &qb, &qout);
        make_cfg(m, n, k, &cfg);

        /* warmup (fills the three outputs) then bit-identity sanity */
        for (r = 0; r < warmup; r++) {
            timed_gemm(matmul_int8_scalar, tA, tB, cS, &qa, &qb, &qout, cfg);
            timed_gemm(matmul_int8_blocked, tA, tB, cB, &qa, &qb, &qout, cfg);
            timed_gemm(matmul_int8_avx2, tA, tB, cV, &qa, &qb, &qout, cfg);
        }
        CHECK(memcmp(cS->data, cB->data, (size_t)m * n * 4) == 0);
        CHECK(memcmp(cB->data, cV->data, (size_t)m * n * 4) == 0);

        for (r = 0; r < reps; r++) {
            secS += timed_gemm(matmul_int8_scalar, tA, tB, cS,
                               &qa, &qb, &qout, cfg);
            secB += timed_gemm(matmul_int8_blocked, tA, tB, cB,
                               &qa, &qb, &qout, cfg);
            secV += timed_gemm(matmul_int8_avx2, tA, tB, cV,
                               &qa, &qb, &qout, cfg);
        }

        printf("  %3d x %-3d  %9.2f  %9.2f  %9.2f  x%.2f\n",
               m, n,
               compute_gops(m, n, k, secS / (float)reps),
               compute_gops(m, n, k, secB / (float)reps),
               compute_gops(m, n, k, secV / (float)reps),
               secS / secV);

        tensor_free(tA); tensor_free(tB);
        tensor_free(cS); tensor_free(cB); tensor_free(cV);
        free(Ab);
        free(Bb);
    }
}

/*
 * Fallback-path test. The kernel's SIMD branch requires, in order, a
 * translation unit built with __AVX2__, ie_has_avx2() (CPUID + XCR0) and a
 * one-time hsum self-check; on any failure it degrades to the blocked
 * kernel. We cannot force that degradation portably, so we (1) verify the
 * two public AVX2 gates agree and (2) report which path this suite ran.
 * Both gates derive from the same ie_detect_cpu_features() CPUID/XCR0
 * query wrapped in ie_cpu.c, so disagreement here would be a real bug.
 */
static void test_fallback_path(void)
{
    cpu_features_t cf = detect_cpu_features();
    int gate = ie_has_avx2();

    printf("[AVX2 runtime gate + fallback path]\n");
    CHECK(gate == cf.has_avx2);
    if (cf.has_avx2) {
        printf("  AVX2 usable on this host: the fast path ran throughout;\n"
               "  the blocked fallback is bit-identical by construction,\n"
               "  so a portable build (no __AVX2__) cannot diverge.\n");
    } else {
        printf("  AVX2 NOT usable on this host: every case above exercised\n"
               "  the blocked fallback and still passed.\n");
    }
}

int main(void)
{
    test_known();
    test_j_tail_paths();
    test_remainders();
    test_exact_tiles();
    test_sizes();
    test_validation();
    test_benchmark();
    test_fallback_path();

    if (nfail == 0) {
        puts("matmul avx2 tests OK");
        return 0;
    }
    printf("matmul avx2 tests FAILED (%d)\n", nfail);
    return 1;
}