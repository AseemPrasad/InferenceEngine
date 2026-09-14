/*
 * test_quantization.c - FP32 <-> INT8 quantization tests.
 *
 * Validates the five functions of src/quantize.c:
 *   - symmetric + asymmetric parameter derivation
 *   - quantize / dequantize round trip (tolerance budget 2-3%)
 *   - clipping counted + clamped, never silently truncated
 *   - non-finite inputs rejected
 *   - error metrics (MAE primary, reported threshold)
 */

#include "quantization.h"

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

/* per-element relative error for a nonzero reference value */
static float rel_err(float ref, float got)
{
    float a = ref < 0.0f ? -ref : ref;
    float d = got - ref;
    if (d < 0.0f) {
        d = -d;
    }
    return d / a;
}

/* deterministic PRNG, uniform in [-10, 10) */
static unsigned rng_state = 0x13579bdfu;
static float rnd(void)
{
    float u;
    rng_state = rng_state * 1103515245u + 12345u;
    u = (float)(rng_state % 10000u) / 10000.0f;
    return (u - 0.5f) * 20.0f;
}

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

static tensor_t *make1d(int count, const float *data)
{
    tensor_t *t = tensor_create(DTYPE_FLOAT32, 1, &count);
    if (t && data) {
        memcpy(t->data, data, (size_t)count * sizeof(float));
    }
    return t;
}

/* ------------------------------------------------------------------ */
/* deterministic small round trip                                       */
/* ------------------------------------------------------------------ */

static void test_small_roundtrip(void)
{
    float x[4] = {0.5f, 1.0f, -0.5f, -1.0f};
    int shape1 = 4;
    quantization_params_t p;
    tensor_t *src = make1d(4, x);
    tensor_t *q   = tensor_create(DTYPE_INT8, 1, &shape1);
    tensor_t *back = tensor_create(DTYPE_FLOAT32, 1, &shape1);
    int8_t *qd;
    float *deq;
    int i;

    printf("[symmetric small round trip]\n");
    if (!src || !q || !back) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(src); tensor_free(q); tensor_free(back);
        return;
    }

    CHECK(compute_quantization_params_symmetric(src, &p) == 0);
    CHECK(p.zero_point == 0);
    CHECK(p.scale == 1.0f / 127.0f);
    CHECK(p.scheme == QUANT_SYMMETRIC);
    CHECK(p.min_val == -1.0f && p.max_val == 1.0f);

    CHECK(quantize_tensor_f32_to_int8(src, q, &p) == 0);
    qd = (int8_t *)q->data;
    CHECK(qd[1] == 127 && qd[3] == -127);   /* robust at the range edges */
    CHECK((qd[0] == 63 || qd[0] == 64));    /* 0.5/scale rounds at 63.5   */
    CHECK((qd[2] == -64 || qd[2] == -63));  /* -0.5/scale rounds at -63.5 */
    for (i = 0; i < 4; i++) {
        CHECK(qd[i] >= -128 && qd[i] <= 127);
    }

    CHECK(dequantize_tensor_int8_to_f32(q, back, &p) == 0);
    deq = (float *)back->data;
    for (i = 0; i < 4; i++) {
        CHECK(rel_err(x[i], deq[i]) < 0.01f);
    }

    {
        float mae = measure_quantization_error(src, q, &p);
        CHECK(mae >= 0.0f && mae < 0.005f);
    }

    tensor_free(src); tensor_free(q); tensor_free(back);
}

/* ------------------------------------------------------------------ */
/* random tensor, uniform [-10, 10), 64x64                             */
/* ------------------------------------------------------------------ */

static void test_random_roundtrip(void)
{
    enum { M = 64, N = 64 };
    quantization_params_t p;
    tensor_t *src, *q, *back;
    int shape[2] = {M, N};
    float *data, mean_abs;
    int8_t *qd;
    size_t i;
    int ret, bad = 0;

    printf("[random 64x64 uniform [-10,10)]\n");
    data = (float *)malloc(sizeof(float) * M * N);
    if (!data) {
        printf("  FAIL: malloc\n");
        nfail++;
        return;
    }
    mean_abs = 0.0f;
    for (i = 0; i < (size_t)M * N; i++) {
        data[i] = rnd();
        mean_abs += data[i] < 0.0f ? -data[i] : data[i];
    }
    mean_abs /= (float)(M * N);

    src  = make2d(M, N, data);
    q    = tensor_create(DTYPE_INT8, 2, shape);
    back = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (!src || !q || !back) {
        printf("  FAIL: allocation\n");
        nfail++;
        free(data);
        tensor_free(src); tensor_free(q); tensor_free(back);
        return;
    }

    CHECK(compute_quantization_params_symmetric(src, &p) == 0);
    CHECK(p.zero_point == 0);
    ret = quantize_tensor_f32_to_int8(src, q, &p);
    CHECK(ret >= 0);
    qd = (int8_t *)q->data;
    for (i = 0; i < (size_t)M * N; i++) {
        if (qd[i] < -128 || qd[i] > 127) {
            bad++;
        }
    }
    CHECK(bad == 0);
    CHECK(dequantize_tensor_int8_to_f32(q, back, &p) == 0);

    {
        float mae = measure_quantization_error(src, q, &p);
        CHECK(mae >= 0.0f && mae < 0.10f);          /* ~0.02 expected */
        CHECK(mae / mean_abs < 0.02f);              /* < 2% relative  */
    }

    free(data);
    tensor_free(src); tensor_free(q); tensor_free(back);
}

/* ------------------------------------------------------------------ */
/* clipping is counted and clamped                                      */
/* ------------------------------------------------------------------ */

static void test_clipping(void)
{
    float x[6] = {0.5f, 1.0f, -0.5f, -1.0f, 100.0f, -100.0f};
    quantization_params_t p;
    int shape6 = 6;
    tensor_t *src = make1d(6, x);
    tensor_t *q   = tensor_create(DTYPE_INT8, 1, &shape6);
    int8_t *qd;
    int ret;

    printf("[clipping counted + clamped]\n");
    if (!src || !q) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(src); tensor_free(q);
        return;
    }

    memset(&p, 0, sizeof(p));
    p.scale      = 1.0f / 127.0f;
    p.zero_point = 0;
    p.scheme     = QUANT_SYMMETRIC;
    p.min_val    = -1.0f;
    p.max_val    = 1.0f;

    ret = quantize_tensor_f32_to_int8(src, q, &p);
    CHECK(ret == 2);                    /* two out-of-range values      */
    qd = (int8_t *)q->data;
    CHECK(qd[4] == 127);                /* 100 -> clamp to 127          */
    CHECK(qd[5] == -128);               /* -100 -> clamp to -128        */
    CHECK(qd[0] == 64 || qd[0] == 63);
    CHECK(qd[1] == 127);

    tensor_free(src); tensor_free(q);
}

/* ------------------------------------------------------------------ */
/* symmetric scheme keeps zero_point == 0                              */
/* ------------------------------------------------------------------ */

static void test_symmetric_positive(void)
{
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    quantization_params_t p;
    int shape4 = 4;
    tensor_t *src = make1d(4, x);
    tensor_t *q   = tensor_create(DTYPE_INT8, 1, &shape4);
    int8_t *qd;

    printf("[symmetric, all-positive input]\n");
    if (!src || !q) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(src); tensor_free(q);
        return;
    }

    CHECK(compute_quantization_params_symmetric(src, &p) == 0);
    CHECK(p.zero_point == 0);           /* symmetric: always 0          */
    CHECK(p.scale == 4.0f / 127.0f);
    CHECK(quantize_tensor_f32_to_int8(src, q, &p) == 0);
    qd = (int8_t *)q->data;
    CHECK(qd[3] == 127);                /* 4.0 -> 127                  */
    CHECK(qd[0] == 32 || qd[0] == 31);  /* 1.0 -> ~31.75               */

    tensor_free(src); tensor_free(q);
}

/* ------------------------------------------------------------------ */
/* asymmetric scheme uses the full int8 range                          */
/* ------------------------------------------------------------------ */

static void test_asymmetric(void)
{
    float x[5] = {-4.0f, -2.0f, 0.0f, 2.0f, 4.0f};
    quantization_params_t p;
    int shape5 = 5;
    tensor_t *src = make1d(5, x);
    tensor_t *q   = tensor_create(DTYPE_INT8, 1, &shape5);
    tensor_t *back = tensor_create(DTYPE_FLOAT32, 1, &shape5);
    int8_t *qd;
    float *deq;
    int i, qmin = 127, qmax = -128, ret;

    printf("[asymmetric full-range]\n");
    if (!src || !q || !back) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(src); tensor_free(q); tensor_free(back);
        return;
    }

    CHECK(compute_quantization_params_asymmetric(src, &p) == 0);
    CHECK(p.scheme == QUANT_ASYMMETRIC);
    CHECK(p.scale == 8.0f / 255.0f);

    ret = quantize_tensor_f32_to_int8(src, q, &p);
    CHECK(ret >= 0);
    qd = (int8_t *)q->data;
    for (i = 0; i < 5; i++) {
        if (qd[i] < qmin) qmin = qd[i];
        if (qd[i] > qmax) qmax = qd[i];
        CHECK(qd[i] >= -128 && qd[i] <= 127);
    }
    CHECK(qmin <= -120 && qmax >= 120); /* endpoints use the range      */
    CHECK(qmax - qmin >= 250);          /* nearly all 256 levels        */

    CHECK(dequantize_tensor_int8_to_f32(q, back, &p) == 0);
    deq = (float *)back->data;
    for (i = 0; i < 5; i++) {
        CHECK(rel_err(x[i], deq[i]) < 0.02f);
    }

    tensor_free(src); tensor_free(q); tensor_free(back);
}

/* ------------------------------------------------------------------ */
/* all-zero data                                                        */
/* ------------------------------------------------------------------ */

static void test_all_zero(void)
{
    float x[3] = {0.0f, 0.0f, 0.0f};
    quantization_params_t p;
    int shape3 = 3;
    tensor_t *src = make1d(3, x);
    tensor_t *q   = tensor_create(DTYPE_INT8, 1, &shape3);
    tensor_t *back = tensor_create(DTYPE_FLOAT32, 1, &shape3);
    int8_t *qd;
    float *deq;

    printf("[all-zero data]\n");
    if (!src || !q || !back) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(src); tensor_free(q); tensor_free(back);
        return;
    }

    CHECK(compute_quantization_params_symmetric(src, &p) == 0);
    CHECK(p.scale == 1.0f);             /* forced: no range to spread   */
    CHECK(p.zero_point == 0);
    CHECK(quantize_tensor_f32_to_int8(src, q, &p) == 0);
    qd = (int8_t *)q->data;
    CHECK(qd[0] == 0 && qd[1] == 0 && qd[2] == 0);
    CHECK(dequantize_tensor_int8_to_f32(q, back, &p) == 0);
    deq = (float *)back->data;
    CHECK(deq[0] == 0.0f && deq[1] == 0.0f && deq[2] == 0.0f);
    CHECK(measure_quantization_error(src, q, &p) == 0.0f);

    tensor_free(src); tensor_free(q); tensor_free(back);
}

/* ------------------------------------------------------------------ */
/* non-finite inputs and invalid arguments                              */
/* ------------------------------------------------------------------ */

static void test_invalid(void)
{
    float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float xn[4] = {1.0f, 2.0f, 3.0f, 0.0f / 0.0f};
    float xi[4] = {1.0f, 2.0f, 3.0f, 1.0f / 0.0f};
    int shape4 = 4, shape5 = 5;
    quantization_params_t p;
    tensor_t *src   = make1d(4, x);
    tensor_t *srcNaN = make1d(4, xn);
    tensor_t *srcInf = make1d(4, xi);
    tensor_t *q     = tensor_create(DTYPE_INT8, 1, &shape4);
    tensor_t *q5    = tensor_create(DTYPE_INT8, 1, &shape5);
    tensor_t *f32dst = tensor_create(DTYPE_FLOAT32, 1, &shape4);
    tensor_t *i8dst = tensor_create(DTYPE_INT8, 1, &shape4);

    printf("[non-finite / invalid arguments]\n");
    if (!src || !srcNaN || !srcInf || !q || !q5 || !f32dst || !i8dst) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(src); tensor_free(srcNaN); tensor_free(srcInf);
        tensor_free(q); tensor_free(q5);
        tensor_free(f32dst); tensor_free(i8dst);
        return;
    }

    memset(&p, 0, sizeof(p));
    p.scale      = 1.0f / 127.0f;
    p.zero_point = 0;
    p.scheme     = QUANT_SYMMETRIC;

    /* non-finite input: error, no partial output */
    CHECK(quantize_tensor_f32_to_int8(srcNaN, q, &p) == -1);
    CHECK(quantize_tensor_f32_to_int8(srcInf, q, &p) == -1);

    /* NULL tensors / params */
    CHECK(quantize_tensor_f32_to_int8(NULL, q, &p) == -1);
    CHECK(quantize_tensor_f32_to_int8(src, NULL, &p) == -1);
    CHECK(quantize_tensor_f32_to_int8(src, q, NULL) == -1);

    /* dtype mismatch: dst must be int8 (quantize) / src must be int8 (deq) */
    CHECK(quantize_tensor_f32_to_int8(src, f32dst, &p) == -1);
    CHECK(dequantize_tensor_int8_to_f32(f32dst, i8dst, &p) == -1);

    /* shape mismatch */
    CHECK(quantize_tensor_f32_to_int8(src, q5, &p) == -1);

    /* invalid scale (0 and negative both rejected) */
    p.scale = 0.0f;
    CHECK(quantize_tensor_f32_to_int8(src, q, &p) == -1);
    CHECK(dequantize_tensor_int8_to_f32(q, f32dst, &p) == -1);
    p.scale = -1.0f / 127.0f;
    CHECK(quantize_tensor_f32_to_int8(src, q, &p) == -1);

    /* dequantize NULL paths */
    CHECK(dequantize_tensor_int8_to_f32(q, NULL, &p) == -1);
    CHECK(dequantize_tensor_int8_to_f32(NULL, f32dst, &p) == -1);
    CHECK(dequantize_tensor_int8_to_f32(q, f32dst, NULL) == -1);

    /* measurement errors return -1.0f */
    CHECK(measure_quantization_error(NULL, q, &p) == -1.0f);
    CHECK(measure_quantization_error(src, NULL, &p) == -1.0f);
    CHECK(measure_quantization_error(src, q, NULL) == -1.0f);
    CHECK(measure_quantization_error(src, q5, &p) == -1.0f);

    /* parameter derivation errors */
    CHECK(compute_quantization_params_symmetric(NULL, &p) == -1);
    CHECK(compute_quantization_params_symmetric(src, NULL) == -1);
    CHECK(compute_quantization_params_symmetric(q, &p) == -1);    /* INT8 */
    CHECK(compute_quantization_params_asymmetric(q, &p) == -1);

    tensor_free(src); tensor_free(srcNaN); tensor_free(srcInf);
    tensor_free(q); tensor_free(q5);
    tensor_free(f32dst); tensor_free(i8dst);
}

/* ------------------------------------------------------------------ */
/* error metric: coarse quantization loses more                        */
/* ------------------------------------------------------------------ */

static void test_measure(void)
{
    float x[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
    quantization_params_t fine, coarse;
    int shape8 = 8;
    tensor_t *src = make1d(8, x);
    tensor_t *q   = tensor_create(DTYPE_INT8, 1, &shape8);
    float fmae, cmae;

    printf("[measure_quantization_error]\n");
    if (!src || !q) {
        printf("  FAIL: allocation\n");
        nfail++;
        tensor_free(src); tensor_free(q);
        return;
    }

    CHECK(compute_quantization_params_symmetric(src, &fine) == 0);
    CHECK(quantize_tensor_f32_to_int8(src, q, &fine) == 0);
    fmae = measure_quantization_error(src, q, &fine);
    CHECK(fmae >= 0.0f);

    memset(&coarse, 0, sizeof(coarse));
    coarse.scale = 2.0f;                /* very coarse, symmetric      */
    coarse.zero_point = 0;
    coarse.scheme = QUANT_SYMMETRIC;
    CHECK(quantize_tensor_f32_to_int8(src, q, &coarse) == 0);
    cmae = measure_quantization_error(src, q, &coarse);
    CHECK(cmae > fmae);

    tensor_free(src); tensor_free(q);
}

/* ------------------------------------------------------------------ */

int main(void)
{
    test_small_roundtrip();
    test_random_roundtrip();
    test_clipping();
    test_symmetric_positive();
    test_asymmetric();
    test_all_zero();
    test_invalid();
    test_measure();

    if (nfail == 0) {
        puts("quantization tests OK");
        return 0;
    }
    printf("quantization tests FAILED (%d)\n", nfail);
    return 1;
}