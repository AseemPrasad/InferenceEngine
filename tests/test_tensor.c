/*
 * test_tensor.c - functional smoke-test for the tensor module.
 *
 * Exercises creation, alignment, strides, bounds checking, dtype-aware
 * accessors and validate(). Returns nonzero on any failed check (ctest
 * catches it); a hang or crash is likewise a test failure.
 */

#include "tensor.h"

#include <stdint.h>
#include <stdio.h>

static int nfail = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (cond) {                                                        \
            printf("  PASS: %s\n", #cond);                                 \
        } else {                                                           \
            printf("  FAIL: %s\n", #cond);                                 \
            nfail++;                                                       \
        }                                                                  \
    } while (0)

int main(void)
{
    tensor_t *t;
    int shape4[4] = {2, 3, 4, 5};
    int i, j;

    /* F32 4-D tensor: shape, alignment, byte strides, round trip */
    t = tensor_create(DTYPE_FLOAT32, 4, shape4);
    CHECK(t != NULL);
    CHECK(tensor_validate(t) == 1);
    CHECK(t->aligned == 1);
    CHECK(((uintptr_t)t->data & 63u) == 0);
    CHECK(t->nbytes == (size_t)(2 * 3 * 4 * 5 * (int)sizeof(float)));
    CHECK(t->strides[0] == 3 * 4 * 5 * 4);
    CHECK(t->strides[1] == 4 * 5 * 4);
    CHECK(t->strides[2] == 5 * 4);
    CHECK(t->strides[3] == 4);

    for (i = 0; i < 2; i++) {
        for (j = 0; j < 3; j++) {
            tensor_set_f32(t, (int[]){i, j, 1, 2}, (float)(i * 10 + j));
        }
    }
    CHECK(tensor_get_f32(t, (int[]){0, 0, 1, 2}) == 0.0f);
    CHECK(tensor_get_f32(t, (int[]){1, 2, 1, 2}) == 12.0f);
    CHECK(tensor_get_f32(t, (int[]){9, 0, 0, 0}) == 0.0f); /* OOB -> 0 */
    tensor_free(t);

    /* INT8 4-D tensor: stride math and raw buffer equivalence */
    t = tensor_create(DTYPE_INT8, 4, (int[]){2, 2, 2, 2});
    CHECK(t != NULL);
    CHECK(t->strides[0] == 8 && t->strides[1] == 4 &&
          t->strides[2] == 2 && t->strides[3] == 1);
    tensor_set_i8(t, (int[]){0, 1, 0, 0}, (int8_t)42);
    CHECK(tensor_get_i8(t, (int[]){0, 1, 0, 0}) == 42);
    CHECK(((const int8_t *)t->data)[4] == 42); /* offset 0*1 + 1*4 = 4 */
    tensor_set_i8(t, (int[]){-1, 0, 0, 0}, (int8_t)1);
    CHECK(tensor_get_i8(t, (int[]){-1, 0, 0, 0}) == 0); /* OOB no-op */
    tensor_free(t);

    /* explicit alignment */
    t = tensor_create_aligned(DTYPE_FLOAT32, 2, (int[]){3, 3}, 128);
    CHECK(t != NULL);
    CHECK(((uintptr_t)t->data % 128) == 0);
    tensor_free(t);

    /* float -> int8 conversion truncates and clamps (no UB) */
    t = tensor_create(DTYPE_INT8, 1, (int[]){2});
    tensor_set_f32(t, (int[]){0}, 3.9f);
    tensor_set_f32(t, (int[]){1}, 500.0f);
    CHECK(tensor_get_i8(t, (int[]){0}) == 3);
    CHECK(tensor_get_i8(t, (int[]){1}) == 127);
    tensor_free(t);

    /* invalid inputs -> NULL */
    CHECK(tensor_create(DTYPE_FLOAT32, 0, shape4) == NULL);
    CHECK(tensor_create(DTYPE_FLOAT32, 1, NULL) == NULL);
    CHECK(tensor_create(99, 1, shape4) == NULL);            /* bad dtype */
    CHECK(tensor_create(DTYPE_FLOAT32, 4, (int[]){0, 3, 4, 5}) == NULL);
    CHECK(tensor_create(DTYPE_FLOAT32, 5, shape4) == NULL); /* ndim > 4 */
    CHECK(tensor_create_aligned(DTYPE_FLOAT32, 1, shape4, 5) == NULL); /* !pow2 */

    /* validate() catches corrupted metadata */
    t = tensor_create(DTYPE_INT8, 2, (int[]){2, 3});
    CHECK(tensor_validate(t) == 1);
    t->ndim = 5;
    CHECK(tensor_validate(t) == 0);
    t->ndim = 2;
    t->strides[0] = 99;
    CHECK(tensor_validate(t) == 0);
    t->strides[0] = 3;
    CHECK(tensor_validate(t) == 1);
    tensor_free(t);

    tensor_free(NULL); /* must be safe */

    t = tensor_create(DTYPE_INT32, 2, (int[]){3, 4});
    tensor_print_shape(t, "mat");
    tensor_free(t);

    if (nfail == 0) {
        puts("tensor tests OK");
    } else {
        printf("tensor tests FAILED (%d)\n", nfail);
    }
    return nfail == 0 ? 0 : 1;
}