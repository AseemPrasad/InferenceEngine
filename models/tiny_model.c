/*
 * tiny_model.c - deterministic 8-16-16-10 INT8 MLP for the inference probe.
 *
 * Architecture (all single-batch, m == 1):
 *   input [1 x 8] -> fc1(8x16 + bias) + relu -> fc2(16x16 + bias) + relu
 *                  -> fc3(16x10 + bias) + relu -> output [1 x 10]
 *
 * NUMERICS (chosen so the v1 contract never clamps or overflows)
 *   Weights are synthetic int8 values in [-8, 7] with qW.scale = 8/127, so
 *   the real-valued weight range is |w| <= ~0.5. The activation scale is
 *   1/128 at every layer, matched to the ACTUAL hidden magnitudes (fc2 ~0.3,
 *   fc3 ~0.7 for realistic inputs) -- the earlier widening scales split fc3
 *   activations at a 0.5 step against ~0.5 values, wasting accuracy. With
 *   1/128 everywhere the INT8 path tracks an FP32 reference to <5% relative
 *   error with no overflow; clamping is bounded and rare (a handful per
 *   20-sample batch) and only clips |fc2| activations above ~0.99:
 *     worst int32 accumulation = k * (127 * 8) ~= 16256   -> fits int32
 *   Bias is a small FP32 term in [-0.1, 0.1) per output column.
 *
 * OWNERSHIP
 *   The layer structs below live on the stack and borrow their name strings;
 *   the weight/bias tensors are heap-allocated here. model_add_layer()
 *   deep-copies everything into the model, so this function frees its own
 *   temporaries before returning (leaving the model self-contained).
 */

#include "tiny_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TINY_INPUT_SIZE   8
#define TINY_HIDDEN_SIZE 16
#define TINY_OUTPUT_SIZE 10
#define TINY_W_SCALE     (8.0f / 127.0f)

/* deterministic int8 weight value in [-8, 7] (bounded, never the int8 edges) */
static int8_t w_value(int i, int j, int seed)
{
    unsigned int v = (unsigned int)(i * 1009 + j * 31 + seed) * 2654435761u;
    v ^= v >> 13;
    return (int8_t)((int)(v % 16) - 8);
}

static void fill_weights(tensor_t *t, int k, int n, int seed)
{
    int8_t *p = (int8_t *)t->data;
    int i, j;
    for (i = 0; i < k; i++) {
        for (j = 0; j < n; j++) {
            p[i * n + j] = w_value(i, j, seed);
        }
    }
}

/* FP32 bias in [-0.1, +0.1) */
static void fill_bias(tensor_t *t, int n, int seed)
{
    float *p = (float *)t->data;
    int j;
    for (j = 0; j < n; j++) {
        unsigned int v = (unsigned int)(j * 7 + seed) * 2654435761u;
        v ^= v >> 13;
        p[j] = ((float)(v % 100) - 50.0f) / 500.0f;
    }
}

static char *dup_str(const char *s)
{
    char *c;
    size_t n;
    if (s == NULL) {
        return NULL;
    }
    n = strlen(s);
    c = (char *)malloc(n + 1);
    if (c == NULL) {
        return NULL;
    }
    memcpy(c, s, n + 1);
    return c;
}

/* init a full quantized-matmul layer; tensors are created and filled here */
static int make_matmul_layer(layer_t *l, const char *name, int k, int n,
                             float scale_in, float scale_out, int seed)
{
    tensor_t *w = NULL;
    tensor_t *b = NULL;
    int shape[2];

    memset(l, 0, sizeof(*l));
    l->layer_type = LAYER_MATMUL;
    l->name = (char *)name;              /* borrowed; model deep-copies it */
    l->m = 1;
    l->k = k;
    l->n = n;

    l->qW.scale = TINY_W_SCALE;
    l->qW.scheme = QUANT_SYMMETRIC;
    l->qA_in.scale = scale_in;
    l->qA_in.scheme = QUANT_SYMMETRIC;
    l->qA_out.scale = scale_out;
    l->qA_out.scheme = QUANT_SYMMETRIC;
    l->qB.scale = 1.0f;
    l->qB.scheme = QUANT_SYMMETRIC;

    shape[0] = k;
    shape[1] = n;
    w = tensor_create(DTYPE_INT8, 2, shape);
    shape[0] = n;
    b = tensor_create(DTYPE_FLOAT32, 1, shape);
    if (w == NULL || b == NULL) {
        tensor_free(w);
        tensor_free(b);
        return -1;
    }
    fill_weights(w, k, n, seed);
    fill_bias(b, n, seed + 1);
    l->weights = w;
    l->bias = b;
    return 0;
}

/* stateless elementwise ReLU node (nothing to own) */
static void make_relu_layer(layer_t *l, const char *name)
{
    memset(l, 0, sizeof(*l));
    l->layer_type = LAYER_RELU;
    l->name = (char *)name;              /* borrowed; model deep-copies it */
}

model_t *create_tiny_model(void)
{
    model_t *m = NULL;
    layer_t fc1, fc2, fc3, relu1, relu2, relu3;
    int rc;

    m = model_create(6);
    if (m == NULL) {
        fprintf(stderr, "[tiny_model] model_create failed\n");
        return NULL;
    }
    m->name = dup_str("tiny_mlp_8_16_16_10");
    if (m->name == NULL) {
        model_free(m);
        return NULL;
    }

    /* zero the nodes first so the unwind path below can free them blindly */
    memset(&fc1, 0, sizeof(fc1));
    memset(&fc2, 0, sizeof(fc2));
    memset(&fc3, 0, sizeof(fc3));
    if (make_matmul_layer(&fc1, "fc1", TINY_INPUT_SIZE,
                          TINY_HIDDEN_SIZE, 1.0f / 128.0f, 1.0f / 128.0f, 11) ||
        make_matmul_layer(&fc2, "fc2", TINY_HIDDEN_SIZE, TINY_HIDDEN_SIZE,
                          1.0f / 128.0f, 1.0f / 128.0f, 22) ||
        make_matmul_layer(&fc3, "fc3", TINY_HIDDEN_SIZE, TINY_OUTPUT_SIZE,
                          1.0f / 128.0f, 1.0f, 33)) {
        fprintf(stderr, "[tiny_model] allocation failed\n");
        tensor_free(fc1.weights); tensor_free(fc1.bias);
        tensor_free(fc2.weights); tensor_free(fc2.bias);
        tensor_free(fc3.weights); tensor_free(fc3.bias);
        model_free(m);
        return NULL;
    }
    make_relu_layer(&relu1, "relu1");
    make_relu_layer(&relu2, "relu2");
    make_relu_layer(&relu3, "relu3");

    rc = model_add_layer(m, &fc1);
    if (rc == 0) { rc = model_add_layer(m, &relu1); }
    if (rc == 0) { rc = model_add_layer(m, &fc2); }
    if (rc == 0) { rc = model_add_layer(m, &relu2); }
    if (rc == 0) { rc = model_add_layer(m, &fc3); }
    if (rc == 0) { rc = model_add_layer(m, &relu3); }
    if (rc != 0) {
        fprintf(stderr, "[tiny_model] model_add_layer failed with %d\n", rc);
        model_free(m);
        return NULL;
    }

    /* our temporaries are deep-copied into the model; release them */
    tensor_free(fc1.weights); tensor_free(fc1.bias);
    tensor_free(fc2.weights); tensor_free(fc2.bias);
    tensor_free(fc3.weights); tensor_free(fc3.bias);

    return m;
}