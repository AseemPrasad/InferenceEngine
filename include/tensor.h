#ifndef TENSOR_H_INCLUDED
#define TENSOR_H_INCLUDED

/*
 * tensor.h - dense N-D tensor container (row-major) for the INT8 engine.
 *
 * Layout: C-style row-major; the LAST index varies fastest. Dimensions are
 * indexed as shape[0]=batch, shape[1]=height, shape[2]=width,
 * shape[3]=channels for 4-D tensors.
 *
 * Stride calculation (documented requirement):
 *   All strides are expressed in BYTES. For row-major tensors
 *       strides[i] = element_size * product(shape[j], for j = i+1 .. ndim-1)
 *   i.e. the last dimension always has stride == element_size.
 *   Element [i0 .. in-1] lives at byte offset
 *       offset = sum_k indices[k] * strides[k]
 *   and its element index is offset / element_size.
 *
 * Memory ownership:
 *   owner == 1  -> the tensor module allocated `data` (aligned allocator)
 *                  and tensor_free() will release it.
 *   owner == 0  -> `data` was supplied externally; tensor_free() leaves it
 *                  untouched (v1 supports no zero-copy views, this only
 *                  covers hand-built structs).
 *
 * Alignment:
 *   Default allocation is 64-byte aligned for SIMD / cache-line efficiency.
 *   `aligned` = 1 when the stored pointer starts on a 64-byte boundary.
 *   The required alignment must be a power of two and at least
 *   sizeof(void*); requested alignment is asserted at allocation time.
 */

#include <stddef.h>
#include <stdint.h>

/* Data type codes */
#define DTYPE_FLOAT32 0
#define DTYPE_INT8    1
#define DTYPE_INT32   2
#define DTYPE_INT64   3

#define TENSOR_MAX_NDIM         4
#define TENSOR_DEFAULT_ALIGNMENT 64

typedef struct {
    float  *data;      /* element storage, 64-byte aligned by default; NULL if
                          not allocated */
    int     shape[TENSOR_MAX_NDIM]; /* batch, height, width, channels */
    int     ndim;                   /* 1..TENSOR_MAX_NDIM */
    int64_t strides[TENSOR_MAX_NDIM]; /* BYTE offsets between elements,
                                         row-major */
    int     dtype;      /* one of DTYPE_* */
    int     owner;      /* 1 = allocated by tensor module, 0 = external */
    size_t  nbytes;     /* total bytes allocated for element storage */
    int     aligned;    /* 1 if `data` starts on a 64-byte boundary */
} tensor_t;

/*
 * tensor_create - allocate an uninitialized tensor with the default
 * 64-byte alignment. Returns NULL on invalid dtype/ndim/shape or on
 * allocation failure.
 */
tensor_t *tensor_create(int dtype, int ndim, int *shape);

/*
 * tensor_create_aligned - like tensor_create but with an explicit
 * alignment (power of two >= sizeof(void*)); asserted at allocation time.
 */
tensor_t *tensor_create_aligned(int dtype, int ndim, int *shape, int alignment);

/*
 * tensor_free - release `data` when owner==1, then the struct itself.
 * Safe on NULL.
 */
void tensor_free(tensor_t *t);

/*
 * tensor_print_shape - one-line report: name, ndim, shape, strides,
 * dtype, nbytes, alignment, ownership.
 */
void tensor_print_shape(tensor_t *t, const char *name);

/*
 * tensor_validate - 1 if the struct is internally consistent:
 *   - non-NULL pointer and metadata, ndim in [1,4], dims >= 1
 *   - known dtype
 *   - row-major byte strides matching shape and dtype
 *   - nbytes large enough for all elements
 *   - the `aligned` flag agrees with the actual pointer
 * Returns 0 otherwise (never crashes, even on garbage input).
 */
int tensor_validate(tensor_t *t);

/*
 * Element accessors. `indices` must point to ndim values. Every access is
 * bounds-checked against shape[]; out-of-range calls return 0 / do nothing.
 *
 * The accessors are dtype-aware: the element is read/written according to
 * t->dtype and converted to/from the accessor's C type. This guarantees
 * the data buffer is always read with the exact element width (no
 * wrong-width reads), and float->int conversions are clamped to the
 * destination type's range (no undefined behavior on overflow).
 */
float   tensor_get_f32(tensor_t *t, int *indices);
void    tensor_set_f32(tensor_t *t, int *indices, float val);
int8_t  tensor_get_i8(tensor_t *t, int *indices);
void    tensor_set_i8(tensor_t *t, int *indices, int8_t val);

#endif /* TENSOR_H_INCLUDED */