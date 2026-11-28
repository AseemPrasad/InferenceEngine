/*
 * inference.c - sequential model execution (model_infer).
 *
 * v1 execution model: FP32 tensors flow between layers and are cached in
 * model_t.layer_outputs. Each quantized operation chooses its OWN
 * quantization parameters:
 *
 *   MATMUL node:
 *     1. quantize the incoming FP32 activation A -> INT8 with layer->qA_in
 *        (symmetric: scale > 0, zero_point == 0; out-of-range values are
 *        clamped and logged by quantize_tensor_f32_to_int8).
 *     2. C = A_i8 @ W_i8 in exact int32. The chosen kernel dequantizes once
 *        to FP32 using qA_in->scale * qW->scale, so there is no separate
 *        dequantize step -- the raw int32 accumulators never leave the
 *        kernel (the v1 API has no INT32 C_out path).
 *     3. bias (FP32 or INT32, 1-D [n]) is added per output column in FP32.
 *   RELU node  : FP32 max(0, x); shape is preserved.
 *   OUTPUT node: terminal identity; the final FP32 activation is copied into
 *                the caller's output tensor.
 *
 *   layer->qA_out records the quantization expected of this layer's output
 *   when a downstream layer consumes it; requantization itself is driven by
 *   the CONSUMING layer's qA_in, so qA_out is informative. It must still
 *   have scale > 0 because the FP32-output kernel path validates qC_out.
 *
 * THREADING
 *   num_threads == 1 -> matmul_int8_avx2() (runtime AVX2 with a bit-identical
 *   blocked fallback). num_threads > 1 -> matmul_int8_blocked_threaded()
 *   when the build has pthreads (IE_HAVE_THREADED, defined by CMake for
 *   consumers of the threaded library), otherwise it degrades silently to
 *   the single-threaded AVX2 path -- output is identical either way, only
 *   the speed differs.
 *
 * MEMORY
 *   A 1-D input is promoted once to a 2-D [1 x input_size] activation (the
 *   quantizer requires an exact shape match and the kernels need 2-D
 *   operands). The transient INT8 matmul input is freed right after each
 *   GEMM. Every FP32 layer activation stays cached in m->layer_outputs
 *   (a previous run's cache is released at the start of each call) until
 *   model_free(). The caller's `output` bytes are written raw from the final
 *   activation. A failed run leaves the partial cache behind for inspection.
 *
 * RETURN CODES
 *   0  success
 *  -1  invalid arguments / inconsistent shapes (NULL pointers, input/output
 *      size mismatches, layer m/k/n vs tensor geometry, bias length)
 *  -2  invalid configuration (non-FP32 input/output dtype, bad layer type,
 *      invalid layer dtypes or quantization parameters, num_threads range)
 *  -3  allocation failure
 * Kernel error codes from matmul_int8_* are propagated unchanged.
 */

#include "matmul.h"
#include "model.h"
#include "thread_pool.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_WARN(...) fprintf(stderr, "[inference] " __VA_ARGS__)

/* treat a 1-D tensor as a single [1 x elements] row; 2-D passes through */
static int act_rows_cols(const tensor_t *t, int *rows, int *cols)
{
    if (t == NULL) {
        return 0;
    }
    if (t->ndim == 1) {
        *rows = 1;
        *cols = t->shape[0];
        return 1;
    }
    if (t->ndim == 2) {
        *rows = t->shape[0];
        *cols = t->shape[1];
        return 1;
    }
    return 0;
}

/* symmetric v1 matmul operand params: finite scale > 0, zero-point == 0 */
static int sym_params_ok(const quantization_params_t *q)
{
    return q != NULL &&
           q->scale > 0.0f && q->scale <= FLT_MAX &&
           q->zero_point == 0;
}

/* FP32-output params need only a finite, positive scale in the v1 contract */
static int scale_params_ok(const quantization_params_t *q)
{
    return q != NULL && q->scale > 0.0f && q->scale <= FLT_MAX;
}

/* one LAYER_MATMUL node; stores the FP32 result in *out (caller owns it) */
static int run_matmul_node(layer_t *layer, tensor_t *current, int num_threads,
                           tensor_t **out)
{
    tensor_t *A_i8 = NULL;
    tensor_t *Cf = NULL;
    gemm_config_t cfg;
    int rows, cols;
    int rc;

    if (layer->weights == NULL || layer->weights->ndim != 2 ||
        layer->weights->dtype != DTYPE_INT8) {
        return -1;
    }
    if (!act_rows_cols(current, &rows, &cols)) {
        return -1;
    }
    if (layer->m != rows || layer->k != cols) {
        return -1;
    }
    if (layer->m < 1 || layer->n < 1 || layer->k < 1 ||
        layer->weights->shape[0] != layer->k ||
        layer->weights->shape[1] != layer->n) {
        return -1;
    }
    if (!sym_params_ok(&layer->qA_in) || !sym_params_ok(&layer->qW) ||
        !scale_params_ok(&layer->qA_out)) {
        return -2;
    }
    if (layer->bias != NULL &&
        layer->bias->dtype != DTYPE_FLOAT32 &&
        layer->bias->dtype != DTYPE_INT32) {
        return -2;
    }
    if (layer->bias != NULL &&
        (layer->bias->ndim != 1 || layer->bias->shape[0] != layer->n)) {
        return -1;
    }

    {
        int shape2[2];
        shape2[0] = layer->m;
        shape2[1] = layer->k;
        A_i8 = tensor_create(DTYPE_INT8, 2, shape2);
        shape2[1] = layer->n;
        Cf = tensor_create(DTYPE_FLOAT32, 2, shape2);
    }
    if (A_i8 == NULL || Cf == NULL) {
        MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        tensor_free(A_i8);
        tensor_free(Cf);
        return -3;
    }

    rc = quantize_tensor_f32_to_int8(current, A_i8, &layer->qA_in);
    if (rc < 0) {
        tensor_free(A_i8);
        tensor_free(Cf);
        return -1;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = layer->m;
    cfg.n = layer->n;
    cfg.k = layer->k;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = num_threads;

#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
    if (num_threads > 1) {
        rc = matmul_int8_blocked_threaded(A_i8, layer->weights, Cf,
                                          &layer->qA_in, &layer->qW,
                                          NULL, &layer->qA_out, cfg);
    } else
#endif
    {
        rc = matmul_int8_avx2(A_i8, layer->weights, Cf,
                              &layer->qA_in, &layer->qW,
                              NULL, &layer->qA_out, cfg);
    }
    tensor_free(A_i8);
    A_i8 = NULL;
    if (rc != 0) {
        tensor_free(Cf);
        return rc;
    }

    /* bias: FP32 or INT32 coefficients added to every row of each column */
    if (layer->bias != NULL) {
        float *pf = (float *)Cf->data;
        int j, i;
        for (j = 0; j < layer->n; j++) {
            int idx[1] = {j};
            float b = tensor_get_f32(layer->bias, idx);
            for (i = 0; i < layer->m; i++) {
                pf[i * layer->n + j] += b;
            }
        }
    }

    *out = Cf;
    return 0;
}

/* one LAYER_RELU node; FP32 max(0, x), shape preserved */
static int run_relu_node(layer_t *layer, tensor_t *current, tensor_t **out)
{
    float *pin;
    float *pout;
    size_t n, i;

    if (layer == NULL || current == NULL) {
        return -1;
    }
    if (current->dtype != DTYPE_FLOAT32) {
        return -2;
    }

    *out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
    if (*out == NULL) {
        MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        return -3;
    }

    n = current->nbytes / sizeof(float);
    pin = (float *)current->data;
    pout = (float *)(*out)->data;
    for (i = 0; i < n; i++) {
        pout[i] = pin[i] > 0.0f ? pin[i] : 0.0f;
    }
    return 0;
}

/* one LAYER_TANH node; FP32 tanh(x), shape preserved */
static int run_tanh_node(layer_t *layer, tensor_t *current, tensor_t **out)
{
    float *pin, *pout;
    size_t n, i;

    if (layer == NULL || current == NULL) {
        return -1;
    }
    if (current->dtype != DTYPE_FLOAT32) {
        return -2;
    }

    *out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
    if (*out == NULL) {
        MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        return -3;
    }

    n = current->nbytes / sizeof(float);
    pin = (float *)current->data;
    pout = (float *)(*out)->data;
    for (i = 0; i < n; i++) {
        /* High-speed rational polynomial approximation of tanh for real-time DSP */
        float x = pin[i];
        if (x < -3.0f) {
            pout[i] = -1.0f;
        } else if (x > 3.0f) {
            pout[i] = 1.0f;
        } else {
            float x2 = x * x;
            pout[i] = x * (27.0f + x2) / (27.0f + 9.0f * x2);
        }
    }
    return 0;
}

/* one LAYER_SIGMOID node; FP32 1 / (1 + exp(-x)), shape preserved */
static int run_sigmoid_node(layer_t *layer, tensor_t *current, tensor_t **out)
{
    float *pin, *pout;
    size_t n, i;

    if (layer == NULL || current == NULL) {
        return -1;
    }
    if (current->dtype != DTYPE_FLOAT32) {
        return -2;
    }

    *out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
    if (*out == NULL) {
        MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        return -3;
    }

    n = current->nbytes / sizeof(float);
    pin = (float *)current->data;
    pout = (float *)(*out)->data;
    for (i = 0; i < n; i++) {
        /* Fast sigmoid using tanh relationship: sigmoid(x) = 0.5 * (tanh(x/2) + 1) */
        float hx = pin[i] * 0.5f;
        float th;
        if (hx < -3.0f) {
            th = -1.0f;
        } else if (hx > 3.0f) {
            th = 1.0f;
        } else {
            float x2 = hx * hx;
            th = hx * (27.0f + x2) / (27.0f + 9.0f * x2);
        }
        pout[i] = 0.5f * (th + 1.0f);
    }
    return 0;
}

int model_infer(model_t *m, tensor_t *input, tensor_t *output, int num_threads)
{
    tensor_t *current = NULL;
    tensor_t *promoted = NULL;
    int i, rc;

    if (m == NULL || input == NULL || output == NULL) {
        return -1;
    }
    if (m->layers == NULL || m->layer_outputs == NULL || m->num_layers < 1) {
        return -1;
    }
    if (num_threads < 1 || num_threads > GEMM_MAX_THREADS) {
        return -2;
    }
    if (input->dtype != DTYPE_FLOAT32 || output->dtype != DTYPE_FLOAT32) {
        return -2;
    }
    {
        int rows, cols;
        if (!act_rows_cols(input, &rows, &cols)) {
            return -1; /* only 1-D / 2-D inputs in v1 */
        }
        if (cols != m->input_size) {
            return -1;
        }
    }
    {
        int rows, cols;
        size_t count;
        if (!act_rows_cols(output, &rows, &cols)) {
            return -1;
        }
        count = (size_t)rows * (size_t)cols;
        if (count != (size_t)m->output_size) {
            return -1;
        }
    }

    /* drop the previous run's activation cache */
    for (i = 0; i < m->num_layers; i++) {
        tensor_free(m->layer_outputs[i]);
        m->layer_outputs[i] = NULL;
    }

    /* normalize the activation to 2-D row-major (1-D input -> one row) */
    if (input->ndim == 1) {
        int shape2[2];
        shape2[0] = 1;
        shape2[1] = m->input_size;
        promoted = tensor_create(DTYPE_FLOAT32, 2, shape2);
        if (promoted == NULL) {
            MODEL_WARN("out of memory promoting a 1-D input\n");
            return -3;
        }
        memcpy(promoted->data, input->data,
               (size_t)m->input_size * sizeof(float));
        current = promoted;
    } else {
        current = input;
    }

    for (i = 0; i < m->num_layers; i++) {
        layer_t *layer = m->layers[i];
        if (layer == NULL) {
            break; /* unfilled slot: the layer list has ended */
        }
        switch (layer->layer_type) {
        case LAYER_MATMUL:
            rc = run_matmul_node(layer, current, num_threads,
                                 &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_RELU:
            rc = run_relu_node(layer, current, &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_TANH:
            rc = run_tanh_node(layer, current, &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_SIGMOID:
            rc = run_sigmoid_node(layer, current, &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_RESIDUAL_ADD:
            {
                int src_idx = layer->source_layer_idx;
                tensor_t *res_out = NULL;
                tensor_t *src_t = (src_idx >= 0 && src_idx < i) ? m->layer_outputs[src_idx] : promoted;
                float *dst_p, *src_p;
                size_t j, count;

                if (src_t == NULL || src_t->nbytes != current->nbytes) {
                    rc = -1;
                    goto fail;
                }
                res_out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
                if (res_out == NULL) {
                    rc = -3;
                    goto fail;
                }
                memcpy(res_out->data, current->data, current->nbytes);
                dst_p = (float *)res_out->data;
                src_p = (float *)src_t->data;
                count = current->nbytes / sizeof(float);
                for (j = 0; j < count; j++) {
                    dst_p[j] += src_p[j];
                }
                m->layer_outputs[i] = res_out;
                current = res_out;
            }
            break;
        case LAYER_OUTPUT:
            m->layer_outputs[i] = NULL; /* terminal marker: identity */
            break;
        default:
            rc = -2;
            goto fail;
        }
    }

    /* final result: raw FP32 copy into the caller's output tensor */
    {
        int rows, cols;
        size_t count;
        if (!act_rows_cols(current, &rows, &cols)) {
            rc = -1;
            goto fail;
        }
        count = (size_t)rows * (size_t)cols;
        if (count != (size_t)m->output_size) {
            rc = -1;
            goto fail;
        }
    }
    if (current->nbytes > output->nbytes) {
        rc = -1;
        goto fail;
    }
    memcpy(output->data, current->data, current->nbytes);

    tensor_free(promoted);
    return 0;

fail:
    tensor_free(promoted);
    return rc;
}

size_t model_get_workspace_size(const model_t *m, int batch_size)
{
    int max_dim = 0;
    int max_i8 = 0;
    int i;
    size_t total = 0;

    if (m == NULL || batch_size < 1) {
        return 0;
    }

    max_dim = m->input_size > m->output_size ? m->input_size : m->output_size;

    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        if (l == NULL) {
            continue;
        }
        if (l->layer_type == LAYER_MATMUL) {
            if (l->k > max_dim) {
                max_dim = l->k;
            }
            if (l->n > max_dim) {
                max_dim = l->n;
            }
            if (l->k > max_i8) {
                max_i8 = l->k;
            }
        }
    }

    /* Double buffering for FP32 ping-pong activations + 1 transient INT8 buffer */
    total = (size_t)batch_size * (size_t)max_dim * sizeof(float) * 2; /* 2 FP32 buffers */
    total += (size_t)batch_size * (size_t)max_i8 * sizeof(int8_t);     /* INT8 input buffer */
    total += 512; /* alignment padding */

    return total;
}

int model_infer_workspace(model_t *m, tensor_t *input, tensor_t *output,
                          void *workspace, size_t workspace_size, int num_threads)
{
    uint8_t *wptr = (uint8_t *)workspace;
    size_t needed;
    int in_rows, in_cols;
    int max_dim = 0;
    int max_i8 = 0;
    int i;
    tensor_t t_buf[2];
    tensor_t t_i8;
    tensor_t *current_act;
    int cur_idx = 0;
    size_t buf_slot_bytes;
    uint8_t *buf0_ptr;
    uint8_t *buf1_ptr;
    uint8_t *int8_ptr;

    if (m == NULL || input == NULL || output == NULL || workspace == NULL) {
        return -1;
    }
    if (!act_rows_cols(input, &in_rows, &in_cols)) {
        return -1;
    }
    if (in_cols != m->input_size) {
        return -1;
    }

    needed = model_get_workspace_size(m, in_rows);
    if (workspace_size < needed) {
        MODEL_WARN("workspace too small: got %zu, need %zu\n", workspace_size, needed);
        return -2;
    }

    max_dim = m->input_size > m->output_size ? m->input_size : m->output_size;
    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        if (l != NULL && l->layer_type == LAYER_MATMUL) {
            if (l->k > max_dim) max_dim = l->k;
            if (l->n > max_dim) max_dim = l->n;
            if (l->k > max_i8) max_i8 = l->k;
        }
    }

    /* Align wptr to 64 bytes */
    {
        uintptr_t addr = (uintptr_t)wptr;
        uintptr_t aligned_addr = (addr + 63) & ~(uintptr_t)63;
        wptr = (uint8_t *)aligned_addr;
    }

    buf_slot_bytes = ((size_t)in_rows * (size_t)max_dim * sizeof(float) + 63) & ~(size_t)63;
    buf0_ptr = wptr;
    buf1_ptr = buf0_ptr + buf_slot_bytes;
    int8_ptr = buf1_ptr + buf_slot_bytes;

    /* Initialize static buffer views */
    memset(t_buf, 0, sizeof(t_buf));
    memset(&t_i8, 0, sizeof(t_i8));

    t_buf[0].dtype = DTYPE_FLOAT32;
    t_buf[0].ndim = 2;
    t_buf[0].shape[0] = in_rows;
    t_buf[0].shape[1] = in_cols;
    t_buf[0].strides[1] = sizeof(float);
    t_buf[0].strides[0] = (int64_t)in_cols * sizeof(float);
    t_buf[0].nbytes = (size_t)in_rows * (size_t)in_cols * sizeof(float);
    t_buf[0].owner = 0;
    t_buf[0].data = buf0_ptr;

    t_buf[1].dtype = DTYPE_FLOAT32;
    t_buf[1].ndim = 2;
    t_buf[1].owner = 0;
    t_buf[1].data = buf1_ptr;

    /* Copy initial input into buffer 0 */
    memcpy(t_buf[0].data, input->data, (size_t)in_rows * (size_t)in_cols * sizeof(float));
    current_act = &t_buf[0];
    cur_idx = 0;

    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        tensor_t *next_act;
        int next_idx;
        int rc;

        if (l == NULL) {
            break;
        }

        next_idx = 1 - cur_idx;
        next_act = &t_buf[next_idx];

        if (l->layer_type == LAYER_MATMUL) {
            gemm_config_t cfg;

            /* Setup next FP32 activation buffer */
            next_act->shape[0] = in_rows;
            next_act->shape[1] = l->n;
            next_act->strides[1] = sizeof(float);
            next_act->strides[0] = (int64_t)l->n * sizeof(float);
            next_act->nbytes = (size_t)in_rows * (size_t)l->n * sizeof(float);

            /* Setup INT8 input memory arena */
            t_i8.dtype = DTYPE_INT8;
            t_i8.ndim = 2;
            t_i8.shape[0] = in_rows;
            t_i8.shape[1] = l->k;
            t_i8.strides[1] = sizeof(int8_t);
            t_i8.strides[0] = (int64_t)l->k * sizeof(int8_t);
            t_i8.nbytes = (size_t)in_rows * (size_t)l->k * sizeof(int8_t);
            t_i8.owner = 0;
            t_i8.data = int8_ptr;

            rc = quantize_tensor_f32_to_int8(current_act, &t_i8, &l->qA_in);
            if (rc < 0) {
                return -2;
            }

            memset(&cfg, 0, sizeof(cfg));
            cfg.m = in_rows;
            cfg.n = l->n;
            cfg.k = l->k;
            cfg.alpha = 1.0f;
            cfg.beta = 0.0f;
            cfg.num_threads = num_threads;

            if (num_threads > 1) {
                rc = matmul_int8_blocked_threaded(&t_i8, l->weights, next_act,
                                                  &l->qA_in, &l->qW, NULL,
                                                  &l->qA_out, cfg);
            } else {
                rc = matmul_int8_avx2(&t_i8, l->weights, next_act,
                                     &l->qA_in, &l->qW, NULL,
                                     &l->qA_out, cfg);
            }
            if (rc != 0) {
                return rc;
            }

            /* Add bias if present */
            if (l->bias != NULL) {
                float *pf = (float *)next_act->data;
                int j, r;
                for (j = 0; j < l->n; j++) {
                    int idx[1] = {j};
                    float b = tensor_get_f32(l->bias, idx);
                    for (r = 0; r < in_rows; r++) {
                        pf[r * l->n + j] += b;
                    }
                }
            }

            current_act = next_act;
            cur_idx = next_idx;
        } else if (l->layer_type == LAYER_RELU) {
            float *p = (float *)current_act->data;
            size_t count = (size_t)in_rows * (size_t)current_act->shape[1];
            size_t j;
            for (j = 0; j < count; j++) {
                if (p[j] < 0.0f) {
                    p[j] = 0.0f;
                }
            }
        } else if (l->layer_type == LAYER_TANH) {
            float *p = (float *)current_act->data;
            size_t count = (size_t)in_rows * (size_t)current_act->shape[1];
            size_t j;
            for (j = 0; j < count; j++) {
                float x = p[j];
                if (x < -3.0f) {
                    p[j] = -1.0f;
                } else if (x > 3.0f) {
                    p[j] = 1.0f;
                } else {
                    float x2 = x * x;
                    p[j] = x * (27.0f + x2) / (27.0f + 9.0f * x2);
                }
            }
        } else if (l->layer_type == LAYER_SIGMOID) {
            float *p = (float *)current_act->data;
            size_t count = (size_t)in_rows * (size_t)current_act->shape[1];
            size_t j;
            for (j = 0; j < count; j++) {
                float hx = p[j] * 0.5f;
                float th;
                if (hx < -3.0f) {
                    th = -1.0f;
                } else if (hx > 3.0f) {
                    th = 1.0f;
                } else {
                    float x2 = hx * hx;
                    th = hx * (27.0f + x2) / (27.0f + 9.0f * x2);
                }
                p[j] = 0.5f * (th + 1.0f);
            }
        } else if (l->layer_type == LAYER_OUTPUT) {
            break;
        }
    }

    /* Copy final result to output */
    memcpy(output->data, current_act->data,
           (size_t)in_rows * (size_t)m->output_size * sizeof(float));

    return 0;
}

ie_context_t *ie_context_create(model_t *m, int batch_size, int num_threads)
{
    ie_context_t *ctx;
    size_t ws_size;

    if (m == NULL || batch_size < 1 || num_threads < 1) {
        return NULL;
    }

    ctx = (ie_context_t *)calloc(1, sizeof(*ctx));
    if (ctx == NULL) {
        return NULL;
    }

    ws_size = model_get_workspace_size(m, batch_size);
    ctx->workspace = malloc(ws_size);
    if (ctx->workspace == NULL) {
        free(ctx);
        return NULL;
    }
    ctx->workspace_size = ws_size;
    ctx->model = m;
    ctx->num_threads = num_threads;

#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
    if (num_threads > 1) {
        ctx->pool = thread_pool_create(num_threads);
    }
#endif

    return ctx;
}

int ie_context_infer(ie_context_t *ctx, tensor_t *input, tensor_t *output)
{
    if (ctx == NULL || ctx->model == NULL || input == NULL || output == NULL) {
        return -1;
    }
    return model_infer_workspace(ctx->model, input, output, ctx->workspace,
                                ctx->workspace_size, ctx->num_threads);
}

void ie_context_free(ie_context_t *ctx)
{
    if (ctx == NULL) {
        return;
    }
    if (ctx->pool != NULL) {
        thread_pool_free(ctx->pool);
    }
    free(ctx->workspace);
    free(ctx);
}