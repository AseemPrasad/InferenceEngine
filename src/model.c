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
        layer->layer_type != LAYER_OUTPUT &&
        layer->layer_type != LAYER_RESIDUAL_ADD &&
        layer->layer_type != LAYER_TANH &&
        layer->layer_type != LAYER_SIGMOID) {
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

/* FNV-1a 32-bit hash */
static uint32_t fnv1a_update(uint32_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t i;
    for (i = 0; i < len; i++) {
        hash ^= (uint32_t)p[i];
        hash *= 16777619u;
    }
    return hash;
}

static inline uint32_t ie_to_le32(uint32_t x)
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return ((x & 0xFFu) << 24) | ((x & 0xFF00u) << 8) |
           ((x & 0xFF0000u) >> 8) | ((x >> 24) & 0xFFu);
#else
    return x;
#endif
}

static int write_bytes(FILE *f, const void *data, size_t len, uint32_t *hash)
{
    if (fwrite(data, 1, len, f) != len) {
        return -1;
    }
    if (hash != NULL) {
        *hash = fnv1a_update(*hash, data, len);
    }
    return 0;
}

static int write_u32(FILE *f, uint32_t val, uint32_t *hash)
{
    uint32_t le = ie_to_le32(val);
    return write_bytes(f, &le, sizeof(le), hash);
}

static int write_i32(FILE *f, int32_t val, uint32_t *hash)
{
    uint32_t le = ie_to_le32((uint32_t)val);
    return write_bytes(f, &le, sizeof(le), hash);
}

static int write_f32(FILE *f, float val, uint32_t *hash)
{
    union { float f; uint32_t u; } u;
    u.f = val;
    u.u = ie_to_le32(u.u);
    return write_bytes(f, &u.u, sizeof(u.u), hash);
}

static int write_str(FILE *f, const char *s, uint32_t *hash)
{
    uint32_t len = s != NULL ? (uint32_t)strlen(s) : 0u;
    if (write_u32(f, len, hash) != 0) {
        return -1;
    }
    if (len > 0) {
        return write_bytes(f, s, len, hash);
    }
    return 0;
}

static int write_qparams(FILE *f, const quantization_params_t *q, uint32_t *hash)
{
    if (write_f32(f, q->scale, hash) != 0 ||
        write_i32(f, q->zero_point, hash) != 0 ||
        write_i32(f, q->scheme, hash) != 0 ||
        write_f32(f, q->min_val, hash) != 0 ||
        write_f32(f, q->max_val, hash) != 0 ||
        write_f32(f, q->calibration_min, hash) != 0 ||
        write_f32(f, q->calibration_max, hash) != 0) {
        return -1;
    }
    return 0;
}

static int write_tensor(FILE *f, const tensor_t *t, uint32_t *hash)
{
    int32_t shape4[4] = {0, 0, 0, 0};
    int i;
    if (t == NULL) {
        return -1;
    }
    for (i = 0; i < t->ndim && i < 4; i++) {
        shape4[i] = t->shape[i];
    }
    if (write_i32(f, (int32_t)t->dtype, hash) != 0 ||
        write_i32(f, (int32_t)t->ndim, hash) != 0 ||
        write_bytes(f, shape4, sizeof(shape4), hash) != 0 ||
        write_u32(f, (uint32_t)t->nbytes, hash) != 0 ||
        write_bytes(f, t->data, t->nbytes, hash) != 0) {
        return -1;
    }
    return 0;
}

int model_save_to_binary(model_t *m, const char *filepath)
{
    FILE *f;
    uint32_t hash = 2166136261u; /* FNV-1a 32-bit offset basis */
    uint32_t version = 1u;
    int i;

    if (m == NULL || filepath == NULL) {
        return -1;
    }

    f = fopen(filepath, "wb");
    if (f == NULL) {
        return -2;
    }

    /* Magic 4 bytes: "IEMOD" is 5 chars in comment, spec says 4 bytes "IEMOD" or string.
       Let's check header: "magic 4 bytes IEMOD" -> exactly "IEMO" or 5 bytes "IEMOD".
       Writing 5 bytes "IEMOD" without hash. */
    if (fwrite("IEMOD", 1, 5, f) != 5) {
        fclose(f);
        return -2;
    }

    /* Hash starts from version up to the end of last layer record */
    if (write_u32(f, version, &hash) != 0 ||
        write_str(f, m->name, &hash) != 0 ||
        write_i32(f, m->input_size, &hash) != 0 ||
        write_i32(f, m->output_size, &hash) != 0 ||
        write_qparams(f, &m->qInput, &hash) != 0 ||
        write_i32(f, m->num_layers, &hash) != 0) {
        fclose(f);
        return -2;
    }

    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        uint32_t has_bias;
        if (l == NULL) {
            fclose(f);
            return -2;
        }
        has_bias = (l->bias != NULL) ? 1u : 0u;

        if (write_i32(f, l->layer_type, &hash) != 0 ||
            write_str(f, l->name, &hash) != 0 ||
            write_i32(f, l->m, &hash) != 0 ||
            write_i32(f, l->n, &hash) != 0 ||
            write_i32(f, l->k, &hash) != 0 ||
            write_qparams(f, &l->qW, &hash) != 0 ||
            write_qparams(f, &l->qB, &hash) != 0 ||
            write_qparams(f, &l->qA_in, &hash) != 0 ||
            write_qparams(f, &l->qA_out, &hash) != 0 ||
            write_u32(f, has_bias, &hash) != 0) {
            fclose(f);
            return -2;
        }

        if (l->layer_type == LAYER_MATMUL) {
            if (write_tensor(f, l->weights, &hash) != 0) {
                fclose(f);
                return -2;
            }
            if (has_bias && write_tensor(f, l->bias, &hash) != 0) {
                fclose(f);
                return -2;
            }
        }
    }

    /* Write trailer hash (not included in hash calculation) */
    if (fwrite(&hash, 1, sizeof(hash), f) != sizeof(hash)) {
        fclose(f);
        return -2;
    }

    fclose(f);
    return 0;
}

static int read_bytes(FILE *f, void *data, size_t len, uint32_t *hash)
{
    if (fread(data, 1, len, f) != len) {
        return -1;
    }
    if (hash != NULL) {
        *hash = fnv1a_update(*hash, data, len);
    }
    return 0;
}

static int read_u32(FILE *f, uint32_t *val, uint32_t *hash)
{
    int rc = read_bytes(f, val, sizeof(*val), hash);
    if (rc == 0 && val != NULL) {
        *val = ie_to_le32(*val);
    }
    return rc;
}

static int read_i32(FILE *f, int32_t *val, uint32_t *hash)
{
    int rc = read_bytes(f, val, sizeof(*val), hash);
    if (rc == 0 && val != NULL) {
        *val = (int32_t)ie_to_le32((uint32_t)*val);
    }
    return rc;
}

static int read_f32(FILE *f, float *val, uint32_t *hash)
{
    union { float f; uint32_t u; } u;
    int rc = read_bytes(f, &u.u, sizeof(u.u), hash);
    if (rc == 0 && val != NULL) {
        u.u = ie_to_le32(u.u);
        *val = u.f;
    }
    return rc;
}

static char *read_str(FILE *f, uint32_t *hash)
{
    uint32_t len = 0;
    char *s;
    if (read_u32(f, &len, hash) != 0) {
        return NULL;
    }
    if (len == 0) {
        return NULL;
    }
    if (len > 1048576) { /* 1 MB sanity check */
        return NULL;
    }
    s = (char *)malloc((size_t)len + 1);
    if (s == NULL) {
        return NULL;
    }
    if (read_bytes(f, s, len, hash) != 0) {
        free(s);
        return NULL;
    }
    s[len] = '\0';
    return s;
}

static int read_qparams(FILE *f, quantization_params_t *q, uint32_t *hash)
{
    int32_t zero_point = 0, scheme = 0;
    if (read_f32(f, &q->scale, hash) != 0 ||
        read_i32(f, &zero_point, hash) != 0 ||
        read_i32(f, &scheme, hash) != 0 ||
        read_f32(f, &q->min_val, hash) != 0 ||
        read_f32(f, &q->max_val, hash) != 0 ||
        read_f32(f, &q->calibration_min, hash) != 0 ||
        read_f32(f, &q->calibration_max, hash) != 0) {
        return -1;
    }
    q->zero_point = zero_point;
    q->scheme = (int)scheme;
    return 0;
}

static tensor_t *read_tensor(FILE *f, uint32_t *hash)
{
    int32_t dtype = 0, ndim = 0;
    int32_t shape4[4] = {0};
    uint32_t nbytes = 0;
    tensor_t *t;
    int shape[4];
    int i;

    if (read_i32(f, &dtype, hash) != 0 ||
        read_i32(f, &ndim, hash) != 0 ||
        read_bytes(f, shape4, sizeof(shape4), hash) != 0 ||
        read_u32(f, &nbytes, hash) != 0) {
        return NULL;
    }

    if (ndim < 1 || ndim > 4) {
        return NULL;
    }
    for (i = 0; i < ndim; i++) {
        shape[i] = (int)shape4[i];
    }

    t = tensor_create((int)dtype, (int)ndim, shape);
    if (t == NULL) {
        return NULL;
    }
    if ((uint32_t)t->nbytes != nbytes) {
        tensor_free(t);
        return NULL;
    }

    if (read_bytes(f, t->data, t->nbytes, hash) != 0) {
        tensor_free(t);
        return NULL;
    }

    return t;
}

model_t *model_load_from_binary(const char *filepath)
{
    FILE *f;
    char magic[5];
    uint32_t hash = 2166136261u;
    uint32_t version = 0;
    char *model_name = NULL;
    int32_t input_size = 0, output_size = 0, num_layers = 0;
    quantization_params_t qInput;
    model_t *m = NULL;
    int i;
    uint32_t expected_hash = 0;

    if (filepath == NULL) {
        return NULL;
    }
    f = fopen(filepath, "rb");
    if (f == NULL) {
        return NULL;
    }

    if (fread(magic, 1, 5, f) != 5 || memcmp(magic, "IEMOD", 5) != 0) {
        fprintf(stderr, "[model_load] invalid magic header\n");
        fclose(f);
        return NULL;
    }

    if (read_u32(f, &version, &hash) != 0 || version != 1u) {
        fprintf(stderr, "[model_load] unsupported version %u\n", version);
        fclose(f);
        return NULL;
    }

    model_name = read_str(f, &hash);
    if (read_i32(f, &input_size, &hash) != 0 ||
        read_i32(f, &output_size, &hash) != 0 ||
        read_qparams(f, &qInput, &hash) != 0 ||
        read_i32(f, &num_layers, &hash) != 0 ||
        num_layers < 1) {
        free(model_name);
        fclose(f);
        return NULL;
    }

    m = model_create((int)num_layers);
    if (m == NULL) {
        free(model_name);
        fclose(f);
        return NULL;
    }
    m->name = model_name;
    m->input_size = (int)input_size;
    m->output_size = (int)output_size;
    m->qInput = qInput;

    for (i = 0; i < num_layers; i++) {
        layer_t l;
        int32_t layer_type = 0, lm = 0, ln = 0, lk = 0;
        uint32_t has_bias = 0;
        int rc;

        memset(&l, 0, sizeof(l));
        if (read_i32(f, &layer_type, &hash) != 0) {
            model_free(m);
            fclose(f);
            return NULL;
        }
        l.layer_type = (int)layer_type;
        l.name = read_str(f, &hash);

        if (read_i32(f, &lm, &hash) != 0 ||
            read_i32(f, &ln, &hash) != 0 ||
            read_i32(f, &lk, &hash) != 0 ||
            read_qparams(f, &l.qW, &hash) != 0 ||
            read_qparams(f, &l.qB, &hash) != 0 ||
            read_qparams(f, &l.qA_in, &hash) != 0 ||
            read_qparams(f, &l.qA_out, &hash) != 0 ||
            read_u32(f, &has_bias, &hash) != 0) {
            free(l.name);
            model_free(m);
            fclose(f);
            return NULL;
        }
        l.m = (int)lm;
        l.n = (int)ln;
        l.k = (int)lk;

        if (l.layer_type == LAYER_MATMUL) {
            l.weights = read_tensor(f, &hash);
            if (l.weights == NULL) {
                free(l.name);
                model_free(m);
                fclose(f);
                return NULL;
            }
            if (has_bias) {
                l.bias = read_tensor(f, &hash);
                if (l.bias == NULL) {
                    tensor_free(l.weights);
                    free(l.name);
                    model_free(m);
                    fclose(f);
                    return NULL;
                }
            }
        }

        rc = model_add_layer(m, &l);
        if (l.name != NULL) {
            free(l.name);
        }
        if (l.weights != NULL) {
            tensor_free(l.weights);
        }
        if (l.bias != NULL) {
            tensor_free(l.bias);
        }

        if (rc != 0) {
            fprintf(stderr, "[model_load] model_add_layer failed (rc=%d)\n", rc);
            model_free(m);
            fclose(f);
            return NULL;
        }
    }

    if (fread(&expected_hash, 1, sizeof(expected_hash), f) != sizeof(expected_hash)) {
        fprintf(stderr, "[model_load] truncated file, missing hash trailer\n");
        model_free(m);
        fclose(f);
        return NULL;
    }

    if (expected_hash != hash) {
        fprintf(stderr, "[model_load] FNV-1a checksum mismatch (got %u, expected %u)\n",
                hash, expected_hash);
        model_free(m);
        fclose(f);
        return NULL;
    }

    fclose(f);
    return m;
}

/* -------------------------------------------------------------------------
 * Memory-based loader (Bare-metal / Flash ROM / Embedded .rodata execution)
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *ptr;
    size_t rem;
} mem_reader_t;

static int mem_read_bytes(mem_reader_t *r, void *data, size_t len, uint32_t *hash)
{
    if (r == NULL || r->rem < len) {
        return -1;
    }
    memcpy(data, r->ptr, len);
    if (hash != NULL) {
        *hash = fnv1a_update(*hash, data, len);
    }
    r->ptr += len;
    r->rem -= len;
    return 0;
}

static int mem_read_u32(mem_reader_t *r, uint32_t *val, uint32_t *hash)
{
    uint32_t raw;
    if (mem_read_bytes(r, &raw, sizeof(raw), hash) != 0) {
        return -1;
    }
    *val = ie_to_le32(raw);
    return 0;
}

static int mem_read_i32(mem_reader_t *r, int32_t *val, uint32_t *hash)
{
    return mem_read_u32(r, (uint32_t *)val, hash);
}

static int mem_read_f32(mem_reader_t *r, float *val, uint32_t *hash)
{
    union { float f; uint32_t u; } u;
    if (mem_read_bytes(r, &u.u, sizeof(u.u), hash) != 0) {
        return -1;
    }
    u.u = ie_to_le32(u.u);
    *val = u.f;
    return 0;
}

static char *mem_read_str(mem_reader_t *r, uint32_t *hash)
{
    uint32_t len = 0;
    char *s;
    if (mem_read_u32(r, &len, hash) != 0) {
        return NULL;
    }
    if (len == 0) {
        return NULL;
    }
    s = (char *)malloc((size_t)len + 1);
    if (s == NULL) {
        return NULL;
    }
    if (mem_read_bytes(r, s, len, hash) != 0) {
        free(s);
        return NULL;
    }
    s[len] = '\0';
    return s;
}

static int mem_read_qparams(mem_reader_t *r, quantization_params_t *q, uint32_t *hash)
{
    int32_t zero_point = 0;
    int32_t scheme = 0;
    if (mem_read_f32(r, &q->scale, hash) != 0 ||
        mem_read_i32(r, &zero_point, hash) != 0 ||
        mem_read_i32(r, &scheme, hash) != 0 ||
        mem_read_f32(r, &q->min_val, hash) != 0 ||
        mem_read_f32(r, &q->max_val, hash) != 0 ||
        mem_read_f32(r, &q->calibration_min, hash) != 0 ||
        mem_read_f32(r, &q->calibration_max, hash) != 0) {
        return -1;
    }
    q->zero_point = zero_point;
    q->scheme = (int)scheme;
    return 0;
}

static tensor_t *mem_read_tensor(mem_reader_t *r, uint32_t *hash)
{
    int32_t dtype = 0, ndim = 0;
    int32_t shape4[4] = {0};
    uint32_t nbytes = 0;
    tensor_t *t;
    int shape[4];
    int i;

    if (mem_read_i32(r, &dtype, hash) != 0 ||
        mem_read_i32(r, &ndim, hash) != 0 ||
        mem_read_bytes(r, shape4, sizeof(shape4), hash) != 0 ||
        mem_read_u32(r, &nbytes, hash) != 0) {
        return NULL;
    }

    if (ndim < 1 || ndim > 4) {
        return NULL;
    }
    for (i = 0; i < ndim; i++) {
        shape[i] = (int)shape4[i];
    }

    t = tensor_create((int)dtype, (int)ndim, shape);
    if (t == NULL) {
        return NULL;
    }
    if ((uint32_t)t->nbytes != nbytes) {
        tensor_free(t);
        return NULL;
    }

    if (mem_read_bytes(r, t->data, t->nbytes, hash) != 0) {
        tensor_free(t);
        return NULL;
    }

    return t;
}

model_t *model_load_from_memory(const void *buffer, size_t size)
{
    mem_reader_t reader;
    char magic[5];
    uint32_t hash = 2166136261u;
    uint32_t version = 0;
    char *model_name = NULL;
    int32_t input_size = 0, output_size = 0, num_layers = 0;
    quantization_params_t qInput;
    model_t *m = NULL;
    int i;
    uint32_t expected_hash = 0;

    if (buffer == NULL || size < 24) {
        return NULL;
    }

    reader.ptr = (const uint8_t *)buffer;
    reader.rem = size;

    if (mem_read_bytes(&reader, magic, 5, NULL) != 0 || memcmp(magic, "IEMOD", 5) != 0) {
        return NULL;
    }

    if (mem_read_u32(&reader, &version, &hash) != 0 || version != 1u) {
        return NULL;
    }

    model_name = mem_read_str(&reader, &hash);
    if (mem_read_i32(&reader, &input_size, &hash) != 0 ||
        mem_read_i32(&reader, &output_size, &hash) != 0 ||
        mem_read_qparams(&reader, &qInput, &hash) != 0 ||
        mem_read_i32(&reader, &num_layers, &hash) != 0 ||
        num_layers < 1) {
        free(model_name);
        return NULL;
    }

    m = model_create((int)num_layers);
    if (m == NULL) {
        free(model_name);
        return NULL;
    }
    m->name = model_name;
    m->input_size = (int)input_size;
    m->output_size = (int)output_size;
    m->qInput = qInput;

    for (i = 0; i < num_layers; i++) {
        layer_t l;
        int32_t layer_type = 0, lm = 0, ln = 0, lk = 0;
        uint32_t has_bias = 0;
        int rc;

        memset(&l, 0, sizeof(l));
        if (mem_read_i32(&reader, &layer_type, &hash) != 0) {
            model_free(m);
            return NULL;
        }
        l.layer_type = (int)layer_type;
        l.name = mem_read_str(&reader, &hash);

        if (mem_read_i32(&reader, &lm, &hash) != 0 ||
            mem_read_i32(&reader, &ln, &hash) != 0 ||
            mem_read_i32(&reader, &lk, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qW, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qB, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qA_in, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qA_out, &hash) != 0 ||
            mem_read_u32(&reader, &has_bias, &hash) != 0) {
            free(l.name);
            model_free(m);
            return NULL;
        }
        l.m = (int)lm;
        l.n = (int)ln;
        l.k = (int)lk;

        if (l.layer_type == LAYER_MATMUL) {
            l.weights = mem_read_tensor(&reader, &hash);
            if (l.weights == NULL) {
                free(l.name);
                model_free(m);
                return NULL;
            }
            if (has_bias) {
                l.bias = mem_read_tensor(&reader, &hash);
                if (l.bias == NULL) {
                    tensor_free(l.weights);
                    free(l.name);
                    model_free(m);
                    return NULL;
                }
            }
        }

        rc = model_add_layer(m, &l);
        if (l.name != NULL) {
            free(l.name);
        }
        if (l.weights != NULL) {
            tensor_free(l.weights);
        }
        if (l.bias != NULL) {
            tensor_free(l.bias);
        }

        if (rc != 0) {
            model_free(m);
            return NULL;
        }
    }

    if (mem_read_bytes(&reader, &expected_hash, sizeof(expected_hash), NULL) != 0) {
        model_free(m);
        return NULL;
    }

    if (expected_hash != hash) {
        model_free(m);
        return NULL;
    }

    return m;
}