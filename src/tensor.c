/*
 * tensor.c - dense N-D tensor container (row-major) for the INT8 engine.
 *
 * Memory layout and stride math are documented in include/tensor.h.
 * Allocation uses the platform aligned allocator:
 *   - Windows: _aligned_malloc / _aligned_free
 *   - POSIX:   posix_memalign / free
 * All element access is bounds-checked and dtype-aware (see accessor docs).
 */

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "tensor.h"

#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h>
#endif

#define TENSOR_ALIGN64_MASK ((uintptr_t)63u)

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static size_t tensor_elem_size(int dtype)
{
    switch (dtype) {
    case DTYPE_FLOAT32:
    case DTYPE_INT32:
        return sizeof(float);
    case DTYPE_INT8:
        return sizeof(int8_t);
    case DTYPE_INT64:
        return sizeof(int64_t);
    default:
        return 0;
    }
}

static const char *tensor_dtype_name(int dtype)
{
    switch (dtype) {
    case DTYPE_FLOAT32: return "F32";
    case DTYPE_INT8:    return "INT8";
    case DTYPE_INT32:   return "INT32";
    case DTYPE_INT64:   return "INT64";
    default:            return "UNKNOWN";
    }
}

static int is_power_of_two(size_t v)
{
    return v != 0 && (v & (v - 1)) == 0;
}

static void *aligned_alloc_bytes(size_t nbytes, size_t alignment)
{
    void *p = NULL;
#if defined(_WIN32)
    p = _aligned_malloc(nbytes, alignment);
#else
    if (posix_memalign(&p, alignment, nbytes) != 0) {
        p = NULL;
    }
#endif
    return p;
}

static void aligned_free_bytes(void *p)
{
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* clamped float -> integer conversions (no UB on overflow) */
static int8_t f32_to_i8(float v)
{
    if (!(v == v)) {
        return 0; /* NaN */
    }
    if (v <= -128.0f) {
        return (int8_t)-128;
    }
    if (v >= 127.0f) {
        return (int8_t)127;
    }
    return (int8_t)(int)v; /* toward zero */
}

static int32_t f32_to_i32(float v)
{
    if (!(v == v)) {
        return 0;
    }
    if ((double)v >= 2147483648.0) {
        return INT32_MAX;
    }
    if ((double)v < -2147483648.0) {
        return INT32_MIN;
    }
    return (int32_t)v;
}

static int64_t f32_to_i64(float v)
{
    if (!(v == v)) {
        return 0;
    }
    if ((double)v >= 9223372036854775808.0) { /* 2^63 */
        return INT64_MAX;
    }
    if ((double)v < -9223372036854775808.0) {
        return INT64_MIN;
    }
    return (int64_t)v;
}

static int8_t i64_to_i8(int64_t v)
{
    if (v <= (int64_t)INT8_MIN) {
        return (int8_t)INT8_MIN;
    }
    if (v >= (int64_t)INT8_MAX) {
        return (int8_t)INT8_MAX;
    }
    return (int8_t)v;
}

static int8_t i32_to_i8(int32_t v)
{
    return i64_to_i8((int64_t)v);
}

/* ------------------------------------------------------------------ */
/* index resolution (bounds-checked)                                   */
/* ------------------------------------------------------------------ */

static int tensor_index_to_elem(const tensor_t *t, const int *indices, size_t *out_elem)
{
    int64_t byte_off = 0;
    size_t elem;
    size_t i;

    if (t == NULL || indices == NULL || out_elem == NULL || t->data == NULL) {
        return 0;
    }
    if (t->ndim < 1 || t->ndim > TENSOR_MAX_NDIM) {
        return 0;
    }
    elem = tensor_elem_size(t->dtype);
    if (elem == 0) {
        return 0;
    }

    for (i = 0; i < (size_t)t->ndim; i++) {
        int idx = indices[i];
        if (idx < 0 || idx >= t->shape[i]) {
            return 0;
        }
        byte_off += (int64_t)idx * t->strides[i];
    }
    if (byte_off < 0 || (uint64_t)byte_off >= (uint64_t)t->nbytes) {
        return 0;
    }
    *out_elem = (size_t)((uint64_t)byte_off / (uint64_t)elem);
    return 1;
}

/* ------------------------------------------------------------------ */
/* public API                                                          */
/* ------------------------------------------------------------------ */

tensor_t *tensor_create_aligned(int dtype, int ndim, int *shape, int alignment)
{
    tensor_t *t;
    void *data = NULL;
    size_t elem;
    size_t numel = 1;
    size_t nbytes;
    int i;

    /* alignment limits are asserted first (debug builds) ... */
    assert(is_power_of_two((size_t)alignment));
    assert((size_t)alignment >= sizeof(void *));

    elem = tensor_elem_size(dtype);
    if (elem == 0 || ndim < 1 || ndim > TENSOR_MAX_NDIM || shape == NULL) {
        return NULL;
    }
    /* ... then enforced at runtime (release builds). */
    if (!is_power_of_two((size_t)alignment) || (size_t)alignment < sizeof(void *)) {
        return NULL;
    }

    for (i = 0; i < ndim; i++) {
        int dim = shape[i];
        if (dim < 1) {
            return NULL;
        }
        if ((size_t)dim > SIZE_MAX / numel) {
            return NULL; /* shape product overflow */
        }
        numel *= (size_t)dim;
    }
    if (numel > SIZE_MAX / elem) {
        return NULL;
    }
    nbytes = numel * elem;

    t = (tensor_t *)malloc(sizeof(*t));
    if (t == NULL) {
        return NULL;
    }
    if (nbytes > 0) {
        data = aligned_alloc_bytes(nbytes, (size_t)alignment);
        if (data == NULL) {
            free(t);
            return NULL;
        }
    }

    memset(t->shape, 0, sizeof(t->shape));
    memset(t->strides, 0, sizeof(t->strides));
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int));
    t->ndim = ndim;
    t->dtype = dtype;
    t->data = (float *)data;
    t->owner = 1;
    t->nbytes = nbytes;
    t->aligned = ((((uintptr_t)data) & TENSOR_ALIGN64_MASK) == 0) ? 1 : 0;

    /* row-major byte strides: strides[i] = elem * product(shape[j], j>i) */
    for (i = 0; i < ndim; i++) {
        int64_t s = (int64_t)elem;
        int j;
        for (j = i + 1; j < ndim; j++) {
            s *= t->shape[j];
        }
        t->strides[i] = s;
    }

    return t;
}

tensor_t *tensor_create(int dtype, int ndim, int *shape)
{
    return tensor_create_aligned(dtype, ndim, shape, TENSOR_DEFAULT_ALIGNMENT);
}

void tensor_free(tensor_t *t)
{
    if (t == NULL) {
        return;
    }
    if (t->owner && t->data != NULL) {
        aligned_free_bytes(t->data);
    }
    free(t);
}

void tensor_print_shape(tensor_t *t, const char *name)
{
    int i;

    if (t == NULL) {
        printf("tensor '%s': NULL\n", name ? name : "(null)");
        return;
    }
    printf("tensor '%s': ndim=%d shape=[", name ? name : "(unnamed)", t->ndim);
    for (i = 0; i < t->ndim; i++) {
        printf(i == 0 ? "%d" : " %d", t->shape[i]);
    }
    printf("] strides=[");
    for (i = 0; i < t->ndim; i++) {
        printf(i == 0 ? "%" PRId64 : " %" PRId64, t->strides[i]);
    }
    printf("] dtype=%s nbytes=%zu %s owner=%d\n",
           tensor_dtype_name(t->dtype), t->nbytes,
           t->aligned ? "aligned64" : "unaligned", t->owner);
}

int tensor_validate(const tensor_t *t)
{
    size_t elem;
    size_t numel = 1;
    size_t i;
    int expect_aligned;

    if (t == NULL || t->data == NULL) {
        return 0;
    }
    if (t->ndim < 1 || t->ndim > TENSOR_MAX_NDIM) {
        return 0;
    }
    elem = tensor_elem_size(t->dtype);
    if (elem == 0) {
        return 0;
    }

    for (i = 0; i < (size_t)t->ndim; i++) {
        int dim = t->shape[i];
        if (dim < 1) {
            return 0;
        }
        if (t->strides[i] <= 0) {
            return 0;
        }
        if ((size_t)dim > SIZE_MAX / numel) {
            return 0;
        }
        numel *= (size_t)dim;
    }

    /* row-major strides must match shape and dtype */
    for (i = 0; i < (size_t)t->ndim; i++) {
        int64_t expected = (int64_t)elem;
        size_t j;
        for (j = i + 1; j < (size_t)t->ndim; j++) {
            int64_t dim = (int64_t)t->shape[j];
            if (expected > INT64_MAX / dim) {
                return 0;
            }
            expected *= dim;
        }
        if (t->strides[i] != expected) {
            return 0;
        }
    }

    if (numel > SIZE_MAX / elem) {
        return 0;
    }
    if (t->nbytes < numel * elem) {
        return 0;
    }

    expect_aligned = ((((uintptr_t)t->data) & TENSOR_ALIGN64_MASK) == 0) ? 1 : 0;
    if (t->aligned != expect_aligned) {
        return 0;
    }

    return 1;
}

/* ------------------------------------------------------------------ */
/* dtype-aware, bounds-checked accessors                               */
/* ------------------------------------------------------------------ */

float tensor_get_f32(tensor_t *t, int *indices)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return 0.0f;
    }
    switch (t->dtype) {
    case DTYPE_FLOAT32:
        return ((const float *)t->data)[elem];
    case DTYPE_INT8:
        return (float)((const int8_t *)t->data)[elem];
    case DTYPE_INT32:
        return (float)((const int32_t *)t->data)[elem];
    case DTYPE_INT64:
        return (float)((const int64_t *)t->data)[elem];
    default:
        return 0.0f;
    }
}

void tensor_set_f32(tensor_t *t, int *indices, float val)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return;
    }
    switch (t->dtype) {
    case DTYPE_FLOAT32:
        ((float *)t->data)[elem] = val;
        break;
    case DTYPE_INT8:
        ((int8_t *)t->data)[elem] = f32_to_i8(val);
        break;
    case DTYPE_INT32:
        ((int32_t *)t->data)[elem] = f32_to_i32(val);
        break;
    case DTYPE_INT64:
        ((int64_t *)t->data)[elem] = f32_to_i64(val);
        break;
    default:
        break;
    }
}

int8_t tensor_get_i8(tensor_t *t, int *indices)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return 0;
    }
    switch (t->dtype) {
    case DTYPE_INT8:
        return ((const int8_t *)t->data)[elem];
    case DTYPE_FLOAT32:
        return f32_to_i8(((const float *)t->data)[elem]);
    case DTYPE_INT32:
        return i32_to_i8(((const int32_t *)t->data)[elem]);
    case DTYPE_INT64:
        return i64_to_i8(((const int64_t *)t->data)[elem]);
    default:
        return 0;
    }
}

void tensor_set_i8(tensor_t *t, int *indices, int8_t val)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return;
    }
    switch (t->dtype) {
    case DTYPE_INT8:
        ((int8_t *)t->data)[elem] = val;
        break;
    case DTYPE_FLOAT32:
        ((float *)t->data)[elem] = (float)val;
        break;
    case DTYPE_INT32:
        ((int32_t *)t->data)[elem] = (int32_t)val;
        break;
    case DTYPE_INT64:
        ((int64_t *)t->data)[elem] = (int64_t)val;
        break;
    default:
        break;
    }
}