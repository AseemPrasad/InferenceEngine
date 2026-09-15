/*
 * model.c - model lifecycle: model_create / model_add_layer / model_free /
 * model_print_summary.
 *
 * OWNERSHIP
 *   model_add_layer() deep-copies the layer struct, the name string, and the
 *   pointed-to weights/bias tensor storage into the next free slot; the
 *   caller may free its originals immediately afterwards. model_free()
 *   releases every copied layer, the activation cache (layer_outputs), the
 *   model name, and the model struct itself.
 *
 *   For non-MATMUL layers (RELU/OUTPUT) only the struct + name are copied;
 *   any weights/bias carried on them are ignored.
 *
 * input_size / output_size BOOKKEEPING
 *   The first LAYER_MATMUL added fixes model->input_size to its k (input
 *   elements per row). Every LAYER_MATMUL added sets model->output_size to
 *   its n, so the final matmul wins. RELU/OUTPUT layers leave both alone.
 *
 * RETURN CODES: 0 success; -1 invalid arguments/shapes; -2 invalid
 * configuration (unknown layer type, bad layer dtypes/quant params/model
 * full); -3 allocation failure. model_save_to_binary /
 * model_load_from_binary are declared in model.h and land in the model IO
 * step.
 */

#include "model.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* strdup is not portable to strict C11 / MSVC, so roll our own. */
static char *dup_str(const char *s)
{
    size_t n;
    char *c;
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

/* deep copy of a tensor's element storage (strides recomputed by create) */
static tensor_t *clone_tensor(const tensor_t *src)
{
    tensor_t *t;
    if (src == NULL || src->data == NULL) {
        return NULL;
    }
    t = tensor_create(src->dtype, src->ndim, src->shape);
    if (t == NULL) {
        return NULL;
    }
    memcpy(t->data, src->data, src->nbytes);
    return t;
}

/* 0 if the matmul layer is consistent, else the add_layer return code */
static int matmul_layer_check(const layer_t *l)
{
    if (l->m < 1 || l->n < 1 || l->k < 1) {
        return -1;
    }
    if (l->weights == NULL || l->weights->ndim != 2 ||
        l->weights->dtype != DTYPE_INT8) {
        return -1;
    }
    if (l->weights->shape[0] != l->k || l->weights->shape[1] != l->n) {
        return -1;
    }
    if (l->bias != NULL) {
        if (l->bias->ndim != 1 || l->bias->shape[0] != l->n) {
            return -1;
        }
        if (l->bias->dtype != DTYPE_FLOAT32 &&
            l->bias->dtype != DTYPE_INT32) {
            return -2;
        }
    }
    /* symmetric v1 matmul operand params; qA_out needs only a positive scale */
    if (!(l->qA_in.scale > 0.0f && l->qA_in.scale <= FLT_MAX) ||
        l->qA_in.zero_point != 0) {
        return -2;
    }
    if (!(l->qW.scale > 0.0f && l->qW.scale <= FLT_MAX) ||
        l->qW.zero_point != 0) {
        return -2;
    }
    if (!(l->qA_out.scale > 0.0f && l->qA_out.scale <= FLT_MAX)) {
        return -2;
    }
    return 0;
}

model_t *model_create(int num_layers)
{
    model_t *m;
    if (num_layers < 1) {
        return NULL;
    }
    m = (model_t *)calloc(1, sizeof(model_t));
    if (m == NULL) {
        return NULL;
    }
    m->layers = (layer_t **)calloc((size_t)num_layers, sizeof(layer_t *));
    m->layer_outputs = (tensor_t **)calloc((size_t)num_layers,
                                           sizeof(tensor_t *));
    if (m->layers == NULL || m->layer_outputs == NULL) {
        free(m->layers);
        free(m->layer_outputs);
        free(m);
        return NULL;
    }
    m->num_layers = num_layers;
    return m;
}

void model_free(model_t *m)
{
    int i;
    if (m == NULL) {
        return;
    }
    for (i = 0; i < m->num_layers; i++) {
        if (m->layers[i] != NULL) {
            tensor_free(m->layers[i]->weights);
            tensor_free(m->layers[i]->bias);
            free(m->layers[i]->name);
            free(m->layers[i]);
        }
        tensor_free(m->layer_outputs[i]);
    }
    free(m->layers);
    free(m->layer_outputs);
    free(m->name);
    free(m);
}

int model_add_layer(model_t *m, layer_t *layer)
{
    layer_t *copy;
    int first_matmul = 1;
    int idx = -1;
    int i, rc;

    if (m == NULL || layer == NULL || m->layers == NULL) {
        return -1;
    }
    if (layer->layer_type != LAYER_MATMUL &&
        layer->layer_type != LAYER_RELU &&
        layer->layer_type != LAYER_OUTPUT) {
        return -2;
    }

    /* next free slot, in fill order; note whether a matmul already exists */
    for (i = 0; i < m->num_layers; i++) {
        if (m->layers[i] != NULL) {
            if (m->layers[i]->layer_type == LAYER_MATMUL) {
                first_matmul = 0;
            }
        } else {
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        return -2; /* capacity full */
    }

    if (layer->layer_type == LAYER_MATMUL) {
        rc = matmul_layer_check(layer);
        if (rc != 0) {
            return rc;
        }
    }

    copy = (layer_t *)calloc(1, sizeof(layer_t));
    if (copy == NULL) {
        return -3;
    }
    *copy = *layer;
    copy->name = dup_str(layer->name);
    if (layer->name != NULL && copy->name == NULL) {
        free(copy);
        return -3;
    }

    if (layer->layer_type == LAYER_MATMUL) {
        copy->weights = clone_tensor(layer->weights);
        if (copy->weights == NULL) {
            free(copy->name);
            free(copy);
            return -3;
        }
        if (layer->bias != NULL) {
            copy->bias = clone_tensor(layer->bias);
            if (copy->bias == NULL) {
                tensor_free(copy->weights);
                free(copy->name);
                free(copy);
                return -3;
            }
        }
        if (first_matmul) {
            m->input_size = layer->k;
        }
        m->output_size = layer->n;
    }

    m->layers[idx] = copy;
    return 0;
}

int model_print_summary(model_t *m)
{
    int i;
    if (m == NULL) {
        return -1;
    }
    printf("model '%s': %d layer slots, input %d, output %d\n",
           m->name != NULL ? m->name : "(unnamed)", m->num_layers,
           m->input_size, m->output_size);
    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        if (l == NULL) {
            printf("  [%2d] (empty)\n", i);
            continue;
        }
        switch (l->layer_type) {
        case LAYER_MATMUL:
            printf("  [%2d] matmul %-10s %d x %d -> %d  qW=%.7f "
                   "qAin=%.7f qAout=%.7f%s\n",
                   i, l->name != NULL ? l->name : "?", l->m, l->k, l->n,
                   l->qW.scale, l->qA_in.scale, l->qA_out.scale,
                   l->bias != NULL ? " +bias" : "");
            break;
        case LAYER_RELU:
            printf("  [%2d] relu %-11s\n", i,
                   l->name != NULL ? l->name : "?");
            break;
        case LAYER_OUTPUT:
            printf("  [%2d] output %-10s\n", i,
                   l->name != NULL ? l->name : "?");
            break;
        default:
            printf("  [%2d] unknown layer type %d\n", i, l->layer_type);
            break;
        }
    }
    return 0;
}