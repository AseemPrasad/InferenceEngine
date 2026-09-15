/*
 * test_inference.c - end-to-end tiny-model inference tests.
 *
 * Builds the deterministic 8-16-16-10 MLP from models/tiny_model.c and runs
 * it through model_infer() as a real user would:
 *
 *   - shape bookkeeping: input_size == 8, output_size == 10
 *   - one forwarded pass (single-threaded) into a 1-D [10] output tensor
 *   - every output is finite and every matmul/relu activation got cached
 *     in model->layer_outputs (all six slots used)
 *   - multi-threaded runs (2 and GEMM_MAX_THREADS threads) are BIT-IDENTICAL
 *     to the single-threaded run (the exact-int32 GEMM contract)
 *   - a 1-D [8] input is promoted to [1 x 8] and gives identical results
 *   - the ReLU invariant holds: no output element is below zero, and the
 *     deterministic net does not degenerate to a constant
 *   - error paths: NULL tensors -> -1, wrong input/output sizes -> -1,
 *     non-FP32 input dtype -> -2, num_threads out of [1, GEMM_MAX_THREADS]
 *     -> -2
 *
 * Quantization design (see models/tiny_model.c): input in ~[-1, 1) with
 * qA_in = 1/128 means input quantization never clamps; weights are bounded
 * to [-8, 7] with qW.scale = 8/127, the activation scales widen with depth,
 * so the quantizer logs no clamp and the int32 accumulators cannot
 * overflow (k <= 16).
 */

#include "matmul.h"      /* GEMM_MAX_THREADS */
#include "model.h"
#include "tiny_model.h"

#include <float.h>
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

/* deterministic FP32 activation in (-0.98, +0.98); scale 1/128 keeps the
 * int8 quantization strictly inside [-128, 127] (no clamp, no -128 edge) */
static float rand_f32(int i, int seed)
{
    unsigned int v = (unsigned int)(i * 31 + seed) * 2654435761u;
    v ^= v >> 13;
    return ((float)(v % 4096) - 2048.0f) / 2090.0f;
}

static tensor_t *make_f32_2d(int rows, int cols)
{
    int shape[2];
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t) {
        memset(t->data, 0, t->nbytes);
    }
    return t;
}

static tensor_t *make_f32_1d(int n)
{
    int shape[1];
    tensor_t *t;
    shape[0] = n;
    t = tensor_create(DTYPE_FLOAT32, 1, shape);
    if (t) {
        memset(t->data, 0, t->nbytes);
    }
    return t;
}

/* portable finite check (rejects NaN: NaN fails every comparison) */
static int finite_buf(const float *p, int n)
{
    int i;
    for (i = 0; i < n; i++) {
        if (!(p[i] >= -FLT_MAX && p[i] <= FLT_MAX)) {
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    model_t *m = NULL;
    tensor_t *input2 = NULL, *input1 = NULL;
    tensor_t *out1d = NULL, *out2d = NULL;
    const float *p;
    int i, rc;

    printf("[tiny model inference: 8 -> 16 -> 16 -> 10 via model_infer]\n");

    m = create_tiny_model();
    CHECK(m != NULL);
    if (m == NULL) {
        puts("inference tests FAILED");
        return 1;
    }

    CHECK(model_print_summary(m) == 0);
    CHECK(m->input_size == 8);
    CHECK(m->output_size == 10);
    if (m->input_size != 8 || m->output_size != 10) {
        nfail++;
        goto done;
    }

    input2 = make_f32_2d(1, 8);
    input1 = make_f32_1d(8);
    out1d = make_f32_1d(10);
    out2d = make_f32_2d(1, 10);
    CHECK(input2 != NULL && input1 != NULL && out1d != NULL && out2d != NULL);
    if (!input2 || !input1 || !out1d || !out2d) {
        nfail++;
        goto done;
    }
    for (i = 0; i < 8; i++) {
        ((float *)input2->data)[i] = rand_f32(i, 5);
    }
    memcpy(input1->data, input2->data, 8 * sizeof(float));

    /* ---- baseline: single thread, 2-D [1 x 8] input, 1-D [10] output ---- */
    rc = model_infer(m, input2, out1d, 1);
    CHECK(rc == 0);
    if (rc != 0) {
        nfail++;
        goto done;
    }

    p = (const float *)out1d->data;
    CHECK(finite_buf(p, 10));
    for (i = 0; i < 10; i++) {
        if (p[i] < 0.0f) {
            printf("  FAIL: output[%d] = %.6f < 0 (relu invariant)\n", i,
                   p[i]);
            nfail++;
        }
    }
    {
        int anydiff = 0;
        for (i = 1; i < 10; i++) {
            if (p[i] != p[0]) {
                anydiff = 1;
                break;
            }
        }
        CHECK(anydiff); /* the random net must not degenerate to a constant */
    }

    /* ---- every matmul/relu node cached its FP32 activation ---- */
    {
        int cached = 1;
        for (i = 0; i < m->num_layers; i++) {
            if (m->layer_outputs[i] == NULL) {
                cached = 0;
                break;
            }
        }
        CHECK(cached);
    }

    /* ---- multi-threaded runs must be bit-identical to the single one ---- */
    rc = model_infer(m, input2, out2d, 2);
    CHECK(rc == 0);
    if (rc == 0) {
        CHECK(memcmp(out1d->data, out2d->data, 10 * sizeof(float)) == 0);
    }
    rc = model_infer(m, input2, out2d, GEMM_MAX_THREADS);
    CHECK(rc == 0);
    if (rc == 0) {
        CHECK(memcmp(out1d->data, out2d->data, 10 * sizeof(float)) == 0);
    }

    /* ---- a 1-D input is promoted to [1 x 8]; results are identical ---- */
    rc = model_infer(m, input1, out1d, 1);
    CHECK(rc == 0);
    if (rc == 0) {
        CHECK(memcmp(out1d->data, out2d->data, 10 * sizeof(float)) == 0);
    }

    /* ---- error paths ---- */
    CHECK(model_infer(NULL, input2, out1d, 1) == -1);
    CHECK(model_infer(m, NULL, out1d, 1) == -1);
    CHECK(model_infer(m, input2, NULL, 1) == -1);
    CHECK(model_infer(m, input2, out1d, 0) == -2);
    CHECK(model_infer(m, input2, out1d, GEMM_MAX_THREADS + 1) == -2);
    {
        int shape[2];
        tensor_t *i8in;
        tensor_t *bad_in;
        tensor_t *bad_out;

        shape[0] = 1;
        shape[1] = 8;
        i8in = tensor_create(DTYPE_INT8, 2, shape);
        CHECK(i8in != NULL);
        if (i8in) {
            CHECK(model_infer(m, i8in, out1d, 1) == -2); /* non-FP32 input */
        }
        tensor_free(i8in);

        bad_in = make_f32_2d(1, 4); /* 4 != input_size(8) */
        CHECK(bad_in != NULL);
        if (bad_in) {
            CHECK(model_infer(m, bad_in, out1d, 1) == -1);
        }
        tensor_free(bad_in);

        bad_out = make_f32_1d(5); /* 5 != output_size(10) */
        CHECK(bad_out != NULL);
        if (bad_out) {
            CHECK(model_infer(m, input2, bad_out, 1) == -1);
        }
        tensor_free(bad_out);
    }

done:
    tensor_free(input2);
    tensor_free(input1);
    tensor_free(out1d);
    tensor_free(out2d);
    model_free(m);

    if (nfail == 0) {
        puts("inference tests OK");
        return 0;
    }
    printf("inference tests FAILED (%d)\n", nfail);
    return 1;
}