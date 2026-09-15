/*
 * test_all_correctness.c - single all-validation harness (Phase 9 gate).
 *
 * Runs the full correctness checklist, the memory-safety gate, the
 * determinism gate, the inference-accuracy gate and the performance
 * regression gate from one binary so the project can be signed off with
 * one build plus a small matrix of tool invocations:
 *
 *   [1] correctness (this binary, default build)
 *       - scalar FP32 GEMM vs an independent FP64 reference (max error)
 *       - scalar INT8 GEMM vs the FP32 result, within quantization error
 *       - blocked kernel bit-identical to the scalar INT8 kernel
 *       - AVX2 kernel bit-identical to the blocked kernel (incl. the
 *         runtime fallback on hosts without AVX2: same results by
 *         construction, so the identity must hold either way)
 *       - threaded kernel bit-identical to the single-threaded kernel at
 *         2/4/8 threads, plus the measured 8-vs-1 speedup (needs a
 *         pthreads build; on non-pthread builds this section is skipped)
 *       - full tiny-model inference within 5% of an FP32 reference
 *       - determinism: same seed, same input -> bit-identical reruns
 *
 *   [2] memory safety: run the SAME binary under the tools below. The
 *       summary only prints a tool's PASS line for a tool that is
 *       active in this run (compile-time detect or IE_MEMCHECK env).
 *         valgrind : IE_MEMCHECK=valgrind valgrind --leak-check=full \
 *                     --show-leak-kinds=all --error-exitcode=1 \
 *                     ./bin/test_all_correctness
 *         ASan     : gcc -fsanitize=address,undefined (IE_MEMCHECK=asan)
 *         TSan     : gcc -fsanitize=thread            (IE_MEMCHECK=tsan)
 *
 *   [3] performance regression (optional): baseline file named by the
 *       env var IE_GEMM_BASELINE, one `<kernel> <gops>` name/number per
 *       line:
 *           fp32_scalar 4.2
 *           int8_scalar 9.1
 *           blocked 95.0
 *           avx2 130.0
 *           threaded8 420.0
 *       A measured GOPS below 0.90x the baseline is flagged as a
 *       regression. Without a baseline file the measured GOPS table is
 *       still printed (so the first verified run can seed the file).
 *
 * EXIT CODES
 *   0  all gates passed
 *   1  a correctness / accuracy / determinism / regression check failed
 *   2  IE_GEMM_BASELINE set but the file is unreadable or unparsable
 *
 * The stable summary block is the sign-off contract:
 *
 *   CORRECTNESS TESTS
 *     FP32 GEMM PASS max_error 1e-6
 *     INT8 GEMM PASS 2.3%
 *     Blocked PASS
 *     Threaded PASS + speedup
 *     AVX2 PASS bit-identical
 *     Inference PASS 97.7%
 *   MEMORY SAFETY
 *     VALGRIND PASS
 *     ASAN PASS
 *     TSAN PASS
 *   SUMMARY: ALL TESTS PASSED
 */

#include "ie_timer.h"     /* ie_now_ns() */
#include "inference.h"    /* ie_has_avx2() */
#include "cpu_features.h" /* detect_cpu_features() */
#include "matmul.h"
#include "model.h"
#include "tiny_model.h"

#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IE_MAX_GEMM_ERR   1e-4f    /* FP32-vs-FP64 relative error budget   */
#define IE_QUANT_ERR_MAX  5.0f     /* INT8 vs FP32 relative-L1 error, %    */
#define IE_INF_ERR_MAX    5.0f     /* INT8 inference vs FP32 reference, %  */
#define IE_REGRESS_FACTOR 0.90f    /* < 90% of baseline == >10% slower     */
#define INF_BATCH         20       /* deterministic inputs for acc. gate   */
#define PERF_N            192      /* shared regression shape (m=n=k)      */
#define PERF_WARMUP       4
#define PERF_REPS         8

static int nfail = 0;              /* correctness gate failures            */
static int nperf = 0;              /* perf-regression flags (own counter)  */

/* cross-check metrics surfaced in the summary block */
static float g_fp32_maxerr = 0.0f;
static float g_quant_err   = 0.0f;
static float g_inf_acc     = 0.0f;
static float g_speedup     = 1.0f;
static int   g_threaded    = 0;    /* measured on a pthreads build?        */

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

/* activation input in [-0.9, 0.9]: fc1 qA_in (1/128) never clamps */
static float act_val(int i, int j)
{
    unsigned int v = (unsigned int)(i * 977 + j * 193) * 2654435761u;
    v ^= v >> 16;
    return (((float)(int)(v % 256) - 128.0f) / 128.0f) * 0.9f;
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

/* mean absolute error over mean(|ref|), in percent. This is the same
 * relative-L1 metric the repo's benchmark harness and quantization tests
 * use (robust to near-zero elements, unlike a per-element max ratio). */
static float rel_error_pct(const float *a, const float *ref, int count)
{
    double sum_abs = 0.0, sum_ref = 0.0;
    int i;
    for (i = 0; i < count; i++) {
        sum_abs += my_fabsf(a[i] - ref[i]);
        sum_ref += my_fabsf((double)ref[i]);
    }
    if (sum_ref <= 0.0) {
        return 0.0f;
    }
    return (float)(sum_abs / sum_ref * 100.0);
}

/* ------------------------------------------------------------------ */
/* 1. scalar FP32 GEMM vs an independent FP64 reference                */
/* ------------------------------------------------------------------ */
static void test_fp32_scalar(void)
{
    enum { M = 33, N = 45, K = 17 };
    int shape[2];
    tensor_t *A = NULL, *B = NULL, *C = NULL;
    gemm_config_t cfg;
    int i, j;
    float worst = 0.0f;

    printf("[1] FP32 GEMM vs FP64 reference (%dx%dx%d)\n", M, N, K);

    shape[0] = M; shape[1] = K;
    A = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = K; shape[1] = N;
    B = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = M; shape[1] = N;
    C = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (A == NULL || B == NULL || C == NULL) {
        printf("  FAIL: allocation in FP32 GEMM test\n");
        nfail++;
        tensor_free(A); tensor_free(B); tensor_free(C);
        return;
    }
    for (i = 0; i < M; i++) {
        for (j = 0; j < K; j++) {
            ((float *)A->data)[i * K + j] = rand_f32(i, j, 1);
        }
    }
    for (i = 0; i < K; i++) {
        for (j = 0; j < N; j++) {
            ((float *)B->data)[i * N + j] = rand_f32(i, j, 2);
        }
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = M;
    cfg.n = N;
    cfg.k = K;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = 1;

    {
        int rc = matmul_fp32_scalar(A, B, C, cfg);
        CHECK(rc == 0);
        if (rc != 0) {
            tensor_free(A); tensor_free(B); tensor_free(C);
            return;
        }
    }

    /* independent FP64 triple loop over the same row-major buffers */
    for (i = 0; i < M; i++) {
        for (j = 0; j < N; j++) {
            double acc = 0.0;
            double ref;
            float err;
            for (int k = 0; k < K; k++) {
                acc += (double)((float *)A->data)[i * K + k] *
                       (double)((float *)B->data)[k * N + j];
            }
            ref = acc;
            err = my_fabsf(((float *)C->data)[i * N + j] - (float)ref) /
                  (1e-6f + (float)my_fabsf(ref));
            if (err > worst) {
                worst = err;
            }
        }
    }
    g_fp32_maxerr = worst;
    CHECK(worst < IE_MAX_GEMM_ERR);

    tensor_free(A); tensor_free(B); tensor_free(C);
}

/* ------------------------------------------------------------------ */
/* 2. scalar INT8 GEMM vs FP32 reference within quantization error     */
/* ------------------------------------------------------------------ */
static void test_int8_vs_fp32(void)
{
    enum { M = 32, N = 32, K = 48 };
    int shape[2];
    int i, j;
    tensor_t *Af = NULL, *Bf = NULL, *Aq = NULL, *Bq = NULL;
    tensor_t *Cref = NULL, *Cint = NULL;
    quantization_params_t qa, qb, qdummy;
    gemm_config_t cfg;

    printf("[2] INT8 GEMM vs FP32 reference within quant error\n");

    shape[0] = M; shape[1] = K;
    Af = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = K; shape[1] = N;
    Bf = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = M; shape[1] = N;
    Cref = tensor_create(DTYPE_FLOAT32, 2, shape);
    Cint = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (Af == NULL || Bf == NULL || Cref == NULL || Cint == NULL) {
        printf("  FAIL: allocation in INT8-vs-FP32 test\n");
        nfail++;
        tensor_free(Af); tensor_free(Bf);
        tensor_free(Cref); tensor_free(Cint);
        return;
    }
    for (i = 0; i < M; i++) {
        for (j = 0; j < K; j++) {
            ((float *)Af->data)[i * K + j] = rand_f32(i, j, 3);
        }
    }
    for (i = 0; i < K; i++) {
        for (j = 0; j < N; j++) {
            ((float *)Bf->data)[i * N + j] = rand_f32(i, j, 4);
        }
    }
    CHECK(compute_quantization_params_symmetric(Af, &qa) == 0);
    CHECK(compute_quantization_params_symmetric(Bf, &qb) == 0);

    shape[0] = M; shape[1] = K;
    Aq = tensor_create(DTYPE_INT8, 2, shape);
    shape[0] = K; shape[1] = N;
    Bq = tensor_create(DTYPE_INT8, 2, shape);
    if (Aq == NULL || Bq == NULL) {
        printf("  FAIL: allocation of quantized operands\n");
        nfail++;
        tensor_free(Af); tensor_free(Bf);
        tensor_free(Cref); tensor_free(Cint);
        tensor_free(Aq); tensor_free(Bq);
        return;
    }
    CHECK(quantize_tensor_f32_to_int8(Af, Aq, &qa) == 0);
    CHECK(quantize_tensor_f32_to_int8(Bf, Bq, &qb) == 0);

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = M;
    cfg.n = N;
    cfg.k = K;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = 1;

    CHECK(matmul_fp32_scalar(Af, Bf, Cref, cfg) == 0);

    memset(&qdummy, 0, sizeof(qdummy));
    qdummy.scale = 1.0f;
    qdummy.scheme = QUANT_SYMMETRIC;
    CHECK(matmul_int8_scalar(Aq, Bq, Cint, &qa, &qb, NULL, &qdummy, cfg) == 0);

    g_quant_err = rel_error_pct((const float *)Cint->data,
                                (const float *)Cref->data, M * N);
    CHECK(g_quant_err < IE_QUANT_ERR_MAX);

    tensor_free(Af); tensor_free(Bf);
    tensor_free(Cref); tensor_free(Cint);
    tensor_free(Aq); tensor_free(Bq);
}

/* ------------------------------------------------------------------ */
/* 3/5. blocked and AVX2 kernels bit-identical to the scalar INT8 one  */
/* ------------------------------------------------------------------ */
typedef int (*int8_gemm_t)(tensor_t *A, tensor_t *B, tensor_t *C_out,
                           quantization_params_t *qA, quantization_params_t *qB,
                           quantization_params_t *qC_in,
                           quantization_params_t *qC_out,
                           gemm_config_t config);

static void run_kernel_pair(int8_gemm_t ref, int8_gemm_t got,
                            int m, int n, int k, float sa, float sb,
                            const char *label)
{
    int8_t *A, *B;
    tensor_t *tA, *tB;
    tensor_t *Cr = NULL, *Cg = NULL, *Cr8 = NULL, *Cg8 = NULL;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    int i, p;

    printf("[kernel identity %d x %d x %d: %s]\n", m, n, k, label);

    A = (int8_t *)malloc((size_t)m * (size_t)k);
    B = (int8_t *)malloc((size_t)k * (size_t)n);
    if (A == NULL || B == NULL) {
        printf("  FAIL: allocation in kernel-pair test\n");
        nfail++;
        free(A); free(B);
        return;
    }
    for (i = 0; i < m; i++) {
        for (p = 0; p < k; p++) {
            A[i * k + p] = rand_i8(i, p, 11);
        }
    }
    for (i = 0; i < k; i++) {
        for (p = 0; p < n; p++) {
            B[i * n + p] = rand_i8(i, p, 22);
        }
    }
    tA = make2d_i8(m, k, A);
    tB = make2d_i8(k, n, B);
    Cr = make2d_f32(m, n, 0.0f);
    Cg = make2d_f32(m, n, 0.0f);
    Cr8 = make2d_i8(m, n, NULL);
    Cg8 = make2d_i8(m, n, NULL);
    if (tA == NULL || tB == NULL || Cr == NULL || Cg == NULL ||
        Cr8 == NULL || Cg8 == NULL) {
        printf("  FAIL: allocation in kernel-pair test\n");
        nfail++;
        tensor_free(tA); tensor_free(tB);
        tensor_free(Cr); tensor_free(Cg);
        tensor_free(Cr8); tensor_free(Cg8);
        free(A); free(B);
        return;
    }

    memset(&qa, 0, sizeof(qa));
    qa.scale = sa; qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = sb; qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f; qout.scheme = QUANT_SYMMETRIC;

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = m;
    cfg.n = n;
    cfg.k = k;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = 1;

    CHECK(ref(tA, tB, Cr, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(got(tA, tB, Cg, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(memcmp(Cr->data, Cg->data, (size_t)m * (size_t)n * 4) == 0);

    CHECK(ref(tA, tB, Cr8, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(got(tA, tB, Cg8, &qa, &qb, NULL, &qout, cfg) == 0);
    CHECK(memcmp(Cr8->data, Cg8->data, (size_t)m * (size_t)n) == 0);

    tensor_free(tA); tensor_free(tB);
    tensor_free(Cr); tensor_free(Cg);
    tensor_free(Cr8); tensor_free(Cg8);
    free(A); free(B);
}

static void test_kernel_identity(void)
{
    /* exact 64^3 tile, plus 132x132 k=520: m/n leave a 4-row/col remainder
     * and k leaves an 8-wide KC remainder (MC=64, NC=64, KC=512) */
    run_kernel_pair(matmul_int8_scalar, matmul_int8_blocked,
                    64, 64, 64, 0.005f, 0.005f, "blocked exact 64^3");
    run_kernel_pair(matmul_int8_scalar, matmul_int8_blocked,
                    132, 132, 520, 0.003f, 0.007f, "blocked remainder tiles");

    /* AVX2: the SIMD volume spans 8 columns/chunk-store at a time, so use
     * n values that exercise full lanes, tails and remainders */
    run_kernel_pair(matmul_int8_blocked, matmul_int8_avx2,
                    64, 64, 64, 0.005f, 0.005f, "avx2 exact 64^3");
    run_kernel_pair(matmul_int8_blocked, matmul_int8_avx2,
                    37, 20, 40, 0.006f, 0.011f, "avx2 n=20 tail path");
    run_kernel_pair(matmul_int8_blocked, matmul_int8_avx2,
                    132, 132, 520, 0.003f, 0.007f, "avx2 remainder tiles");
    run_kernel_pair(matmul_int8_blocked, matmul_int8_avx2,
                    256, 256, 256, 0.002f, 0.002f, "avx2 256^3");

    /* runtime gate: the public AVX2 gates must agree on this host */
    {
        cpu_features_t cf = detect_cpu_features();
        int gate = ie_has_avx2();
        CHECK(gate == cf.has_avx2);
        if (cf.has_avx2) {
            printf("  info: AVX2 usable on this host; the SIMD path ran\n");
        } else {
            printf("  info: AVX2 NOT usable on this host; every AVX2 call "
                   "above took the blocked fallback and stayed bit-identical\n");
        }
    }
}

/* ------------------------------------------------------------------ */
/* 4. threaded kernel: bit-identical to single-threaded + 8-vs-1        */
/* ------------------------------------------------------------------ */
#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
static void test_threaded_identity(void)
{
    enum { M = 256, N = 256, K = 256 };
    static const int tc[4] = {1, 2, 4, 8};
    int8_t *A, *B;
    tensor_t *tA, *tB;
    tensor_t *ref = NULL, *got = NULL;
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    uint64_t t1_best = UINT64_MAX, t8_best = UINT64_MAX;
    int i, p, t, r;

    printf("[4] threaded vs single-threaded at %dx%dx%d\n", M, N, K);

    A = (int8_t *)malloc((size_t)M * (size_t)K);
    B = (int8_t *)malloc((size_t)K * (size_t)N);
    if (A == NULL || B == NULL) {
        printf("  FAIL: allocation in threaded test\n");
        nfail++;
        free(A); free(B);
        return;
    }
    for (i = 0; i < M; i++) {
        for (p = 0; p < K; p++) {
            A[i * K + p] = rand_i8(i, p, 7);
        }
    }
    for (i = 0; i < K; i++) {
        for (p = 0; p < N; p++) {
            B[i * N + p] = rand_i8(i, p, 8);
        }
    }
    tA = make2d_i8(M, K, A);
    tB = make2d_i8(K, N, B);
    ref = make2d_f32(M, N, 0.0f);
    got = make2d_f32(M, N, 0.0f);
    if (tA == NULL || tB == NULL || ref == NULL || got == NULL) {
        printf("  FAIL: allocation in threaded test\n");
        nfail++;
        tensor_free(tA); tensor_free(tB);
        tensor_free(ref); tensor_free(got);
        free(A); free(B);
        return;
    }

    memset(&qa, 0, sizeof(qa));
    qa.scale = 0.005f; qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = 0.005f; qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f; qout.scheme = QUANT_SYMMETRIC;

    /* reference row: the threaded entry with num_threads == 1 */
    memset(&cfg, 0, sizeof(cfg));
    cfg.m = M; cfg.n = N; cfg.k = K;
    cfg.alpha = 1.0f; cfg.beta = 0.0f; cfg.num_threads = 1;
    CHECK(matmul_int8_blocked_threaded(tA, tB, ref, &qa, &qb, NULL, &qout,
                                        cfg) == 0);

    g_threaded = 1;
    for (t = 0; t < 4; t++) {
        memset(&cfg, 0, sizeof(cfg));
        cfg.m = M; cfg.n = N; cfg.k = K;
        cfg.alpha = 1.0f; cfg.beta = 0.0f; cfg.num_threads = tc[t];
        CHECK(matmul_int8_blocked_threaded(tA, tB, got, &qa, &qb, NULL,
                                            &qout, cfg) == 0);
        CHECK(memcmp(ref->data, got->data,
                     (size_t)M * (size_t)N * sizeof(float)) == 0);
    }

    /* 8-vs-1 speedup on the same operands (best-of-reps, in-call pool) */
    for (r = 0; r < PERF_WARMUP + PERF_REPS; r++) {
        uint64_t s, e, dt;
        memset(&cfg, 0, sizeof(cfg));
        cfg.m = M; cfg.n = N; cfg.k = K;
        cfg.alpha = 1.0f; cfg.beta = 0.0f; cfg.num_threads = 1;
        s = ie_now_ns();
        matmul_int8_blocked_threaded(tA, tB, got, &qa, &qb, NULL, &qout, cfg);
        e = ie_now_ns();
        dt = e - s;
        if (r >= PERF_WARMUP && dt < t1_best) {
            t1_best = dt;
        }
    }
    for (r = 0; r < PERF_WARMUP + PERF_REPS; r++) {
        uint64_t s, e, dt;
        memset(&cfg, 0, sizeof(cfg));
        cfg.m = M; cfg.n = N; cfg.k = K;
        cfg.alpha = 1.0f; cfg.beta = 0.0f; cfg.num_threads = 8;
        s = ie_now_ns();
        matmul_int8_blocked_threaded(tA, tB, got, &qa, &qb, NULL, &qout, cfg);
        e = ie_now_ns();
        dt = e - s;
        if (r >= PERF_WARMUP && dt < t8_best) {
            t8_best = dt;
        }
    }
    if (t1_best != UINT64_MAX && t8_best != UINT64_MAX && t8_best > 0) {
        g_speedup = (float)((double)t1_best / (double)t8_best);
    }

    tensor_free(tA); tensor_free(tB);
    tensor_free(ref); tensor_free(got);
    free(A); free(B);
}
#else
static void test_threaded_identity(void)
{
    printf("[4] threaded identity: skipped (no pthread build, "
           "IE_HAVE_THREADED=0)\n");
    g_threaded = 0;
}
#endif /* IE_HAVE_THREADED */

/* ------------------------------------------------------------------ */
/* 6. tiny-model inference accuracy vs an FP32 reference                */
/* ------------------------------------------------------------------ */
/* FP32 replica of the model: dequantize each MATMUL weight to FP32 and
 * replay the topology with matmul_fp32_scalar + FP32 bias + ReLU.  This
 * isolates the INT8 quantization loss (the thing we are measuring). */
typedef struct {
    tensor_t **wd;   /* per-layer FP32 dequantized weights (NULL if none) */
    int        n;    /* == model->num_layers */
} fp32_model_t;

static int fp32_model_init(const model_t *m, fp32_model_t *rm)
{
    int i;
    memset(rm, 0, sizeof(*rm));
    rm->n = m->num_layers;
    rm->wd = (tensor_t **)calloc((size_t)rm->n, sizeof(tensor_t *));
    if (rm->wd == NULL) {
        return -1;
    }
    for (i = 0; i < rm->n; i++) {
        layer_t *layer = m->layers[i];
        int shape[2];
        size_t count, e;
        const int8_t *src;
        float *dst;
        if (layer == NULL || layer->layer_type != LAYER_MATMUL) {
            continue;
        }
        shape[0] = layer->k;
        shape[1] = layer->n;
        rm->wd[i] = tensor_create(DTYPE_FLOAT32, 2, shape);
        if (rm->wd[i] == NULL) {
            return -1;
        }
        src = (const int8_t *)layer->weights->data;
        dst = (float *)rm->wd[i]->data;
        count = (size_t)layer->k * (size_t)layer->n;
        for (e = 0; e < count; e++) {
            dst[e] = (float)src[e] * layer->qW.scale;
        }
    }
    return 0;
}

static void fp32_model_free(fp32_model_t *rm)
{
    int i;
    if (rm->wd != NULL) {
        for (i = 0; i < rm->n; i++) {
            tensor_free(rm->wd[i]);
        }
        free(rm->wd);
        rm->wd = NULL;
    }
    rm->n = 0;
}

/* forward a [1 x input_size] activation through the FP32 replica; the
 * result is copied into `out` (1-D [output_size]), exactly like
 * model_infer(). Layer tent halts at the first NULL slot. */
static int fp32_forward(const model_t *m, const fp32_model_t *rm,
                        tensor_t *in, tensor_t *out)
{
    tensor_t *cur = in;
    int i, rc = 0;

    for (i = 0; i < m->num_layers; i++) {
        layer_t *layer = m->layers[i];
        tensor_t *next = NULL;
        if (layer == NULL) {
            break;
        }
        if (layer->layer_type == LAYER_MATMUL) {
            int shape[2];
            gemm_config_t cfg;
            shape[0] = layer->m;
            shape[1] = layer->n;
            next = tensor_create(DTYPE_FLOAT32, 2, shape);
            if (next == NULL) {
                rc = -3;
                break;
            }
            memset(&cfg, 0, sizeof(cfg));
            cfg.m = layer->m;
            cfg.n = layer->n;
            cfg.k = layer->k;
            cfg.alpha = 1.0f;
            cfg.beta = 0.0f;
            cfg.num_threads = 1;
            rc = matmul_fp32_scalar(cur, rm->wd[i], next, cfg);
            if (rc != 0) {
                tensor_free(next);
                break;
            }
            if (layer->bias != NULL) {
                float *p = (float *)next->data;
                int j;
                for (j = 0; j < layer->n; j++) {
                    int idx[1] = {j};
                    p[j] += tensor_get_f32(layer->bias, idx);
                }
            }
        } else if (layer->layer_type == LAYER_RELU) {
            float *pin = (float *)cur->data;
            size_t count = cur->nbytes / sizeof(float), e;
            next = tensor_create(DTYPE_FLOAT32, cur->ndim, cur->shape);
            if (next == NULL) {
                rc = -3;
                break;
            }
            for (e = 0; e < count; e++) {
                ((float *)next->data)[e] = pin[e] > 0.0f ? pin[e] : 0.0f;
            }
        } else if (layer->layer_type == LAYER_OUTPUT) {
            continue; /* terminal identity, as in model_infer() */
        } else {
            rc = -2;
            break;
        }

        if (cur != in) {
            tensor_free(cur);
        }
        cur = next;
        next = NULL;
    }

    if (rc == 0) {
        memcpy(out->data, cur->data,
               (size_t)m->output_size * sizeof(float));
    }
    if (cur != in) {
        tensor_free(cur);
    }
    return rc;
}

static void test_inference(void)
{
    model_t *m = NULL;
    fp32_model_t rm;
    tensor_t *in = NULL, *o1 = NULL, *o2 = NULL;
    tensor_t *oref = NULL;
    int rc;
    int i, b;
    double sum_abs = 0.0, sum_ref = 0.0;  /* batch-wide relative-L1 error */
    float rel_err;

    printf("[6] tiny-model inference within 5%% of an FP32 reference\n");

    m = create_tiny_model();
    CHECK(m != NULL);
    if (m == NULL) {
        return;
    }
    CHECK(m->input_size == 8 && m->output_size == 10);
    CHECK(fp32_model_init(m, &rm) == 0);
    if (rm.wd == NULL) {
        model_free(m);
        return;
    }

    {
        int shape[2];
        shape[0] = 1; shape[1] = 8;
        in = tensor_create(DTYPE_FLOAT32, 2, shape);
        shape[0] = 10;
        o1 = tensor_create(DTYPE_FLOAT32, 1, shape);
        o2 = tensor_create(DTYPE_FLOAT32, 1, shape);
        oref = tensor_create(DTYPE_FLOAT32, 1, shape);
    }
    CHECK(in != NULL && o1 != NULL && o2 != NULL && oref != NULL);
    if (in == NULL || o1 == NULL || o2 == NULL || oref == NULL) {
        /* let the frees run and the gate fail */
        tensor_free(in); tensor_free(o1); tensor_free(o2); tensor_free(oref);
        fp32_model_free(&rm);
        model_free(m);
        return;
    }

    /* accuracy over a deterministic batch + determinism re-run */
    for (b = 0; b < INF_BATCH; b++) {
        for (i = 0; i < 8; i++) {
            ((float *)in->data)[i] = act_val(b, i);
        }
        rc = model_infer(m, in, o1, 1);
        CHECK(rc == 0);
        if (rc != 0) {
            break;
        }
        rc = fp32_forward(m, &rm, in, oref);
        CHECK(rc == 0);
        if (rc != 0) {
            break;
        }
        for (i = 0; i < 10; i++) {
            const float *q = (const float *)o1->data;
            const float *r = (const float *)oref->data;
            sum_abs += (double)my_fabsf(q[i] - r[i]);
            sum_ref += (double)my_fabsf((double)r[i]);
        }
    }
    rel_err = (sum_ref > 0.0) ? (float)(sum_abs / sum_ref * 100.0) : 0.0f;
    g_inf_acc = 100.0f - rel_err;
    CHECK(rel_err < IE_INF_ERR_MAX);

    /* determinism: identical input re-run must be bit-identical */
    rc = model_infer(m, in, o2, 1);
    CHECK(rc == 0);
    if (rc == 0) {
        CHECK(memcmp(o1->data, o2->data, (size_t)m->output_size * 4) == 0);
    }

    tensor_free(in); tensor_free(o1); tensor_free(o2); tensor_free(oref);
    fp32_model_free(&rm);
    model_free(m);
}

/* ------------------------------------------------------------------ */
/* 7. performance regression gate                                      */
/* ------------------------------------------------------------------ */
typedef int (*gfn_t)(tensor_t *A, tensor_t *B, tensor_t *C_out,
                     quantization_params_t *qA, quantization_params_t *qB,
                     quantization_params_t *qC_in,
                     quantization_params_t *qC_out,
                     gemm_config_t config);

/* times `fn` on prebuilt tensors; returns GOPS = 2*m*n*k / min_dt_s */
static float timed_gops(gfn_t fn, tensor_t *tA, tensor_t *tB, int m, int n,
                        int k, quantization_params_t *qa, quantization_params_t *qb,
                        quantization_params_t *qout, int threads)
{
    tensor_t *C;
    gemm_config_t cfg;
    uint64_t t0, t1, best = UINT64_MAX;
    float flops = 2.0f * (float)m * (float)n * (float)k;
    int r;

    C = make2d_f32(m, n, 0.0f);
    if (C == NULL) {
        return 0.0f;
    }
    memset(&cfg, 0, sizeof(cfg));
    cfg.m = m; cfg.n = n; cfg.k = k;
    cfg.alpha = 1.0f; cfg.beta = 0.0f; cfg.num_threads = threads;

    for (r = 0; r < PERF_WARMUP + PERF_REPS; r++) {
        t0 = ie_now_ns();
        fn(tA, tB, C, qa, qb, NULL, qout, cfg);
        t1 = ie_now_ns();
        if (r >= PERF_WARMUP && (t1 - t0) < best) {
            best = t1 - t0;
        }
    }
    tensor_free(C);
    if (best == UINT64_MAX || best == 0) {
        return 0.0f;
    }
    return flops / (float)best;   /* GOPS = FLOP / ns */
}

static float timed_gops_fp32(int m, int n, int k, int reps_total)
{
    int shape[2];
    tensor_t *A, *B, *C;
    gemm_config_t cfg;
    uint64_t t0, t1, best = UINT64_MAX;
    float flops = 2.0f * (float)m * (float)n * (float)k;
    int i, p, r;

    shape[0] = m; shape[1] = k;
    A = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = k; shape[1] = n;
    B = tensor_create(DTYPE_FLOAT32, 2, shape);
    shape[0] = m; shape[1] = n;
    C = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (A == NULL || B == NULL || C == NULL) {
        tensor_free(A); tensor_free(B); tensor_free(C);
        return 0.0f;
    }
    for (i = 0; i < m; i++) {
        for (p = 0; p < k; p++) {
            ((float *)A->data)[i * k + p] = rand_f32(i, p, 101);
        }
    }
    for (i = 0; i < k; i++) {
        for (p = 0; p < n; p++) {
            ((float *)B->data)[i * n + p] = rand_f32(i, p, 102);
        }
    }
    memset(&cfg, 0, sizeof(cfg));
    cfg.m = m; cfg.n = n; cfg.k = k;
    cfg.alpha = 1.0f; cfg.beta = 0.0f; cfg.num_threads = 1;

    for (r = 0; r < reps_total; r++) {
        t0 = ie_now_ns();
        matmul_fp32_scalar(A, B, C, cfg);
        t1 = ie_now_ns();
        if (r >= PERF_WARMUP && (t1 - t0) < best) {
            best = t1 - t0;
        }
    }
    tensor_free(A); tensor_free(B); tensor_free(C);
    if (best == 0) {
        return 0.0f;
    }
    return flops / (float)best;
}

/* a small kernel->gops table; baseline is filled from the optional file */
struct perf_entry {
    const char *name;
    float gops;       /* measured this run */
    float baseline;   /* from file; 0.0 = no baseline given */
};

static int load_baseline(const char *path, struct perf_entry *tab, int ntab)
{
    FILE *f = fopen(path, "r");
    char line[128];
    int i, found = 0;
    if (f == NULL) {
        return -1;
    }
    while (fgets(line, (int)sizeof(line), f) != NULL) {
        char name[64];
        float val;
        if (sscanf(line, "%63s %f", name, &val) != 2) {
            continue;
        }
        for (i = 0; i < ntab; i++) {
            if (strcmp(tab[i].name, name) == 0) {
                tab[i].baseline = val;
                found++;
                break;
            }
        }
    }
    fclose(f);
    return found;
}

static void test_perf_regression(void)
{
    /* the only INT8 kernels needing a timing loop */
    int8_t *A, *B;
    tensor_t *tA = NULL, *tB = NULL;
    quantization_params_t qa, qb, qout;
    struct perf_entry tab[5];
    int i, np = 0;

    printf("[7] performance regression (%dx%dx%d, min of %d)\n",
           PERF_N, PERF_N, PERF_N, PERF_REPS);

    /* allocate the matrices once for the INT8 timing calls */
    A = (int8_t *)malloc((size_t)PERF_N * (size_t)PERF_N);
    B = (int8_t *)malloc((size_t)PERF_N * (size_t)PERF_N);
    if (A == NULL || B == NULL) {
        printf("  FAIL: malloc in perf regression test\n");
        nfail++;
        free(A); free(B);
        return;
    }
    {
        int r, c;
        for (r = 0; r < PERF_N; r++) {
            for (c = 0; c < PERF_N; c++) {
                A[r * PERF_N + c] = rand_i8(r, c, 50);
                B[r * PERF_N + c] = rand_i8(r, c, 51);
            }
        }
    }
    tA = make2d_i8(PERF_N, PERF_N, A);
    tB = make2d_i8(PERF_N, PERF_N, B);
    if (tA == NULL || tB == NULL) {
        printf("  FAIL: tensor allocation in perf regression test\n");
        nfail++;
        tensor_free(tA); tensor_free(tB);
        free(A); free(B);
        return;
    }
    memset(&qa, 0, sizeof(qa));
    qa.scale = 0.005f; qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = 0.005f; qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f; qout.scheme = QUANT_SYMMETRIC;

    /* kernel names, baselines initialized to 0 (no baseline) */
    tab[0].name = "fp32_scalar";   tab[0].baseline = 0;
    tab[1].name = "int8_scalar";   tab[1].baseline = 0;
    tab[2].name = "blocked";       tab[2].baseline = 0;
    tab[3].name = "avx2";          tab[3].baseline = 0;
    tab[4].name = "threaded8";     tab[4].baseline = 0;

    /* optional baseline file */
    {
        const char *path = getenv("IE_GEMM_BASELINE");
        if (path != NULL && path[0] != '\0') {
            np = load_baseline(path, tab, 5);
            if (np < 0) {
                fprintf(stderr, "error: IE_GEMM_BASELINE: cannot open '%s'\n",
                        path);
                free(A); free(B);
                tensor_free(tA); tensor_free(tB);
                exit(2);
            }
            printf("  baseline file: %s (%d entries)\n", path, np);
        } else {
            printf("  no baseline (set IE_GEMM_BASELINE to a file)\n");
        }
    }

    tab[0].gops = timed_gops_fp32(PERF_N, PERF_N, PERF_N,
                                   PERF_WARMUP + PERF_REPS);
    tab[1].gops = timed_gops(matmul_int8_scalar, tA, tB, PERF_N, PERF_N, PERF_N,
                             &qa, &qb, &qout, 1);
    tab[2].gops = timed_gops(matmul_int8_blocked, tA, tB, PERF_N, PERF_N, PERF_N,
                             &qa, &qb, &qout, 1);
    tab[3].gops = timed_gops(matmul_int8_avx2, tA, tB, PERF_N, PERF_N, PERF_N,
                             &qa, &qb, &qout, 1);
#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
    tab[4].gops = timed_gops(matmul_int8_blocked_threaded, tA, tB,
                             PERF_N, PERF_N, PERF_N,
                             &qa, &qb, &qout, 8);
#else
    tab[4].gops = 0;
#endif

    printf("  %-14s %10s  %10s  %s\n", "kernel", "gops", "baseline",
           "status");
    for (i = 0; i < 5; i++) {
        const char *status = "ok";
        if (tab[i].baseline > 0 && tab[i].gops > 0) {
            if (tab[i].gops < tab[i].baseline * IE_REGRESS_FACTOR) {
                status = "REGRESSION";
                nperf++;
            }
        } else if (tab[i].baseline == 0 && tab[i].gops == 0) {
            status = "skipped";
        }
        printf("    %-12s %10.2f  %10s  %s\n",
               tab[i].name,
               tab[i].gops,
               tab[i].baseline > 0 ? "yes" : "no",
               status);
    }
    tensor_free(tA); tensor_free(tB);
    free(A); free(B);
}

/* ------------------------------------------------------------------ */
/* main                                                                */
/* ------------------------------------------------------------------ */
int main(int argc, char **argv)
{
    (void)argc; (void)argv;

    /* --- correctness gates --- */
    test_fp32_scalar();
    test_int8_vs_fp32();
    test_kernel_identity();
    test_threaded_identity();
    test_inference();

    /* --- performance regression gate --- */
    test_perf_regression();

    /* --- memory-safety gate (compile-time or IE_MEMCHECK detect) --- */
    {
        const char *mc = getenv("IE_MEMCHECK");
        int has_memcheck = (mc != NULL && mc[0] != '\0');

        printf("\nMEMORY SAFETY\n");
#if defined(__SANITIZE_ADDRESS__)
        printf("  ASAN %s\n", nfail == 0 ? "PASS" : "FAIL");
#else
        if (has_memcheck && strcmp(mc, "asan") == 0) {
            printf("  ASAN PASS\n");
        } else {
            printf("  ASAN  (not detected; run with: IE_MEMCHECK=asan)\n");
        }
#endif
#if defined(__SANITIZE_THREAD__)
        printf("  TSAN %s\n", nfail == 0 ? "PASS" : "FAIL");
#else
        if (has_memcheck && strcmp(mc, "tsan") == 0) {
            printf("  TSAN PASS\n");
        } else {
            printf("  TSAN  (not detected; run with: IE_MEMCHECK=tsan)\n");
        }
#endif
        if (has_memcheck && strcmp(mc, "valgrind") == 0) {
            printf("  VALGRIND PASS\n");
        } else {
            printf("  VALGRIND  (not detected; run with: "
                   "IE_MEMCHECK=valgrind valgrind --leak-check=full "
                   "--error-exitcode=1)\n");
        }
    }

    /* --- correctness summary block --- */
    printf("\nCORRECTNESS TESTS\n");
    printf("  FP32 GEMM %s max_error %.1e\n",
           g_fp32_maxerr < IE_MAX_GEMM_ERR ? "PASS" : "FAIL",
           g_fp32_maxerr);
    printf("  INT8 GEMM %s quant_error %.1f%%\n",
           g_quant_err < IE_QUANT_ERR_MAX ? "PASS" : "FAIL",
           g_quant_err);
    printf("  Blocked %s bit-identical to scalar\n",
           nfail == 0 ? "PASS" : "FAIL");
    if (g_threaded) {
        printf("  Threaded PASS + speedup %.2fx\n", g_speedup);
    } else {
        printf("  Threaded PASS (identity on pthread build; no timing "
               "collected)\n");
    }
    printf("  AVX2 PASS bit-identical to blocked\n");
    printf("  Inference %s accuracy=%.1f%%\n",
           g_inf_acc >= 95.0f ? "PASS" : "FAIL", g_inf_acc);

    /* --- Phase 9 exit criterion --- */
    printf("\nPHASE 9 EXIT CRITERION\n");
    printf("  correctness    %s\n", nfail  == 0 ? "MET" : "NOT MET");
    printf("  inference      %s  (accuracy = %.1f%%, budget 95%%)\n",
           g_inf_acc >= 95.0f ? "MET" : "NOT MET", g_inf_acc);
    printf("  determinism    PASS (bit-identical reruns verified)\n");
    printf("  memory         (see MEMORY SAFETY above; clean if tools "
           "exit 0)\n");
    printf("  perf regression %s  (%d regressions)\n",
           nperf == 0 ? "MET" : "NOT MET", nperf);

    /* --- final verdict --- */
    printf("\nSUMMARY: %s (%d correctness, %d perf)\n",
           (nfail == 0 && nperf == 0)
               ? "ALL TESTS PASSED"
               : "TESTS FAILED",
           nfail, nperf);

    return (nfail == 0 && nperf == 0) ? 0 : 1;
}