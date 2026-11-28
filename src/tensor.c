/*
 * tensor.c - dense N-D tensor container (row-major) for the INT8 engine.
 *
 * See include/tensor.h for the layout, stride and ownership contract.
 *
 * Allocation:
 *   - tensor_create()         : plain malloc(), aligned == 0
 *   - tensor_create_aligned() : posix_memalign / _aligned_malloc with a
 *     power-of-two alignment >= 16; sets aligned == 1 on success and falls
 *     back to tensor_create() (with a warning) when unavailable/failing.
 *
 * All size math is done in uint64_t and checked for overflow. All element
 * access is bounds-checked: out-of-range accesses log, assert in debug
 * builds, and return a safe sentinel (NaN for f32, 0 for i8) in release.
 */

#if defined(__linux__)
#define _POSIX_C_SOURCE 200809L /* expose posix_memalign, sysconf etc. under -std=c99 */
#endif

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "tensor.h"

#include <assert.h>
#include <inttypes.h>
#include <math.h> /* NAN */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h> /* _aligned_malloc / _aligned_free */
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
        return 0; /* not a known dtype */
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

/*
 * Validate dtype/ndim/shape and compute (a) total bytes and (b) row-major
 * byte strides, with overflow-safe uint64_t arithmetic.
 * Returns 0 on any invalid input.
 */
static uint64_t tensor_calc_size(int dtype, int ndim, const int *shape,
                                 int64_t strides[TENSOR_MAX_NDIM])
{
    uint64_t elem = (uint64_t)tensor_elem_size(dtype);
    uint64_t numel = 1;
    int i;

    if (elem == 0 || ndim < 1 || ndim > TENSOR_MAX_NDIM || shape == NULL) {
        return 0;
    }
    for (i = 0; i < ndim; i++) {
        uint64_t dim = (uint64_t)shape[i];
        if (shape[i] < 1) {
            return 0;
        }
        if (numel > UINT64_MAX / dim) {
            return 0; /* product overflow */
        }
        numel *= dim;
    }
    if (numel > UINT64_MAX / elem) {
        return 0; /* byte size overflow */
    }

    /* row-major byte strides: strides[i] = elem * product(shape[j], j>i) */
    for (i = 0; i < ndim; i++) {
        uint64_t s = elem;
        int j;
        for (j = i + 1; j < ndim; j++) {
            s *= (uint64_t)shape[j];
        }
        strides[i] = (int64_t)s;
    }

    return numel * elem;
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
/* index resolution (bounds-checked, logs + asserts on OOB)            */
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
            fprintf(stderr, "[tensor] out-of-bounds index %d (dim %zu, size %d)\n",
                    idx, i, t->shape[i]);
            assert(0 && "tensor index out of bounds");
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
/* allocation / free                                                   */
/* ------------------------------------------------------------------ */

tensor_t *tensor_create(int dtype, int ndim, const int *shape)
{
    tensor_t *t;
    uint64_t nbytes;
    int64_t strides[TENSOR_MAX_NDIM] = {0, 0, 0, 0};
    void *data;
    int i;

    nbytes = tensor_calc_size(dtype, ndim, shape, strides);
    if (nbytes == 0) {
        return NULL;
    }

    t = (tensor_t *)malloc(sizeof(*t));
    if (t == NULL) {
        return NULL;
    }
    data = malloc((size_t)nbytes);
    if (data == NULL) {
        free(t);
        return NULL;
    }

    memset(t->shape, 0, sizeof(t->shape));
    for (i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
    }
    memcpy(t->strides, strides, sizeof(strides));
    t->data = data;
    t->ndim = ndim;
    t->dtype = dtype;
    t->owner = 1;
    t->nbytes = (size_t)nbytes;
    t->aligned = 0; /* plain malloc: no alignment guarantee */

    return t;
}

tensor_t *tensor_create_aligned(int dtype, int ndim, const int *shape, int alignment)
{
    tensor_t *t;
    uint64_t nbytes;
    int64_t strides[TENSOR_MAX_NDIM] = {0, 0, 0, 0};
    void *data = NULL;
    int aligned_ok = 0;
    int i;

    assert(is_power_of_two((size_t)alignment) && (size_t)alignment >= 16u);
    if (!is_power_of_two((size_t)alignment) || (size_t)alignment < 16u) {
        return NULL;
    }

    nbytes = tensor_calc_size(dtype, ndim, shape, strides);
    if (nbytes == 0) {
        return NULL;
    }

#if defined(_WIN32)
    data = _aligned_malloc((size_t)nbytes, (size_t)alignment);
    aligned_ok = (data != NULL);
#else
    aligned_ok = (posix_memalign(&data, (size_t)alignment, (size_t)nbytes) == 0);
#endif

    if (!aligned_ok) {
        fprintf(stderr,
                "[tensor] warning: aligned allocation failed (alignment=%d), "
                "falling back to malloc\n", alignment);
        return tensor_create(dtype, ndim, shape);
    }

    t = (tensor_t *)malloc(sizeof(*t));
    if (t == NULL) {
#if defined(_WIN32)
        _aligned_free(data);
#else
        free(data);
#endif
        return NULL;
    }

    memset(t->shape, 0, sizeof(t->shape));
    for (i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
    }
    memcpy(t->strides, strides, sizeof(strides));
    t->data = data;
    t->ndim = ndim;
    t->dtype = dtype;
    t->owner = 1;
    t->nbytes = (size_t)nbytes;
    /* On Windows, mark that _aligned_malloc was used so tensor_free calls _aligned_free;
     * on all platforms also truthfully reflects 64-byte alignment */
#if defined(_WIN32)
    t->aligned = 1;
#else
    t->aligned = (((uintptr_t)data & TENSOR_ALIGN64_MASK) == 0u) ? 1 : 0;
#endif

    return t;
}

void tensor_free(tensor_t *t)
{
    if (t == NULL) {
        return;
    }
    if (t->owner) {
        if (t->data != NULL) {
#if defined(_WIN32)
            if (t->aligned) {
                _aligned_free(t->data);
            } else {
                free(t->data);
            }
#else
            free(t->data); /* posix_memalign and malloc both free() */
#endif
            t->data = NULL;
        } else {
            fprintf(stderr, "[tensor] double-free detected (owner=1, data already NULL)\n");
            assert(0 && "double free of tensor data");
        }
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

    if (t == NULL) {
        return 0;
    }
    if (t->ndim < 1 || t->ndim > TENSOR_MAX_NDIM) {
        return 0;
    }
    elem = tensor_elem_size(t->dtype);
    if (elem == 0) {
        return 0; /* dtype not in the valid set */
    }

    for (i = 0; i < (size_t)t->ndim; i++) {
        if (t->shape[i] < 1) {
            return 0;
        }
        if (t->strides[i] <= 0) {
            return 0;
        }
        if ((size_t)t->shape[i] > SIZE_MAX / numel) {
            return 0;
        }
        numel *= (size_t)t->shape[i];
    }
    if (numel > SIZE_MAX / elem) {
        return 0;
    }
    if (t->nbytes > 0 && t->data == NULL) {
        return 0; /* storage claimed but no buffer */
    }
    if (t->nbytes < numel * elem) {
        return 0; /* storage too small for the declared shape */
    }

    /* row-major stride consistency with shape and dtype */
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

    /* `aligned` may never claim a 64-byte boundary the pointer lacks */
    if (t->aligned && t->data != NULL &&
        (((uintptr_t)t->data & TENSOR_ALIGN64_MASK) != 0u)) {
        return 0;
    }

    return 1;
}

/* ------------------------------------------------------------------ */
/* dtype-aware, bounds-checked accessors (cast void* data -> typed)    */
/* ------------------------------------------------------------------ */

float tensor_get_f32(tensor_t *t, int *indices)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return NAN; /* out-of-bounds / invalid: NaN sentinel */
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
        return NAN;
    }
}

void tensor_set_f32(tensor_t *t, int *indices, float val)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return; /* out-of-bounds: no-op */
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
        return 0; /* out-of-bounds / invalid: 0 sentinel */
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
        return; /* out-of-bounds: no-op */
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