/*
 * test_tensor.c - functional + stress tests for the tensor module.
 *
 * Contract under test (see include/tensor.h for the authoritative text):
 *   - tensor_create():          plain malloc(); owner==1, aligned==0
 *   - tensor_create_aligned(a): power-of-two a >= 16; pointer meets `a`;
 *                               `aligned` reflects the true 64-byte status
 *   - tensor_free():            NULL-safe; double-free aborts (debug)
 *   - byte strides:             row-major, last stride == element size
 *   - accessors:                bounds-checked, dtype-aware
 *   - tensor_validate():        internal-consistency check, never crashes
 *
 * Configuration notes:
 *   - OOB access and invalid alignment abort in DEBUG builds by design, so
 *     those checks are compiled only when NDEBUG is defined (release).
 *   - The double-free abort check needs fork(), so it runs only in debug
 *     builds on POSIX hosts; everywhere else it is skipped.
 *
 * ctest: PASS when stdout matches "tensor tests OK" and exit code is 0.
 */

#if defined(__unix__) || defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L /* expose fork/waitpid under -std=c99 */
#endif

#include "tensor.h"

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h> /* fork */
#endif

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

#define CHECK_Q(cond)                                                        \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("  FAIL: %s\n", #cond);                                   \
            nfail++;                                                         \
        }                                                                    \
    } while (0) /* silent hit-or-fail (used inside loops) */

/* ------------------------------------------------------------------ */
/* creation, stride math, raw-buffer equivalence for every rank        */
/* ------------------------------------------------------------------ */

static void test_basic(void)
{
    int shape[1] = {5};
    int idx[1];
    tensor_t *t;
    int i;

    printf("[basic 1-D f32]\n");
    t = tensor_create(DTYPE_FLOAT32, 1, shape);
    if (t == NULL) {
        nfail++;
        return;
    }
    CHECK(tensor_validate(t) == 1);
    CHECK(t->owner == 1);
    CHECK(t->aligned == 0);      /* plain malloc: no alignment promise */
    CHECK(t->ndim == 1);
    CHECK(t->nbytes == (size_t)20);
    CHECK(t->strides[0] == 4);   /* last stride == element size */

    for (i = 0; i < 5; i++) {
        idx[0] = i;
        tensor_set_f32(t, idx, (float)(i * 1.5f));
    }
    for (i = 0; i < 5; i++) {
        idx[0] = i;
        CHECK_Q(tensor_get_f32(t, idx) == (float)(i * 1.5f));
        CHECK_Q(((const float *)t->data)[i] == (float)(i * 1.5f));
    }
    tensor_free(t);
}

static void test_2d(void)
{
    int shape[2] = {64, 64};
    int idx[2];
    tensor_t *t;
    int i, j;

    printf("[2-D f32 64x64 roundtrip]\n");
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t == NULL) {
        nfail++;
        return;
    }
    CHECK(tensor_validate(t) == 1);
    CHECK(t->nbytes == (size_t)(64 * 64 * 4));
    CHECK(t->strides[0] == 256); /* 64 elems * 4 bytes */
    CHECK(t->strides[1] == 4);

    for (i = 0; i < 64; i++) {
        for (j = 0; j < 64; j++) {
            idx[0] = i;
            idx[1] = j;
            tensor_set_f32(t, idx, (float)(i * 64 + j));
        }
    }
    for (i = 0; i < 64; i++) {
        for (j = 0; j < 64; j++) {
            idx[0] = i;
            idx[1] = j;
            CHECK_Q(tensor_get_f32(t, idx) == (float)(i * 64 + j));
            CHECK_Q(((const float *)t->data)[i * 64 + j] == (float)(i * 64 + j));
        }
    }
    tensor_free(t);
}

static void test_3d_4d(void)
{
    int s3[3] = {2, 3, 4};
    int s4[4] = {2, 3, 4, 5};
    int s8[4] = {2, 2, 2, 2};
    int i3[3], i4[4], i8[4];
    tensor_t *t;

    printf("[3-D and 4-D strides + roundtrip]\n");
    t = tensor_create(DTYPE_FLOAT32, 3, s3);
    if (t == NULL) {
        nfail++;
        return;
    }
    CHECK(t->nbytes == (size_t)(2 * 3 * 4 * 4));
    CHECK(t->strides[0] == 48);  /* 3 * 4 * 4 */
    CHECK(t->strides[1] == 16);  /* 4 * 4 */
    CHECK(t->strides[2] == 4);
    i3[0] = 1; i3[1] = 2; i3[2] = 3;
    tensor_set_f32(t, i3, 7.5f);
    CHECK(tensor_get_f32(t, i3) == 7.5f);
    tensor_free(t);

    t = tensor_create(DTYPE_FLOAT32, 4, s4);
    if (t == NULL) {
        nfail++;
        return;
    }
    CHECK(tensor_validate(t) == 1);
    CHECK(t->nbytes == (size_t)(2 * 3 * 4 * 5 * 4));
    CHECK(t->strides[0] == 240); /* 3 * 4 * 5 * 4 */
    CHECK(t->strides[1] == 80);  /* 4 * 5 * 4 */
    CHECK(t->strides[2] == 20);  /* 5 * 4 */
    CHECK(t->strides[3] == 4);
    i4[0] = 1; i4[1] = 0; i4[2] = 3; i4[3] = 4;
    tensor_set_f32(t, i4, 2.25f);
    CHECK(tensor_get_f32(t, i4) == 2.25f);
    tensor_free(t);

    t = tensor_create(DTYPE_INT8, 4, s8);
    if (t == NULL) {
        nfail++;
        return;
    }
    CHECK(tensor_validate(t) == 1);
    CHECK(t->nbytes == (size_t)8);
    CHECK(t->strides[0] == 8);
    CHECK(t->strides[1] == 4);
    CHECK(t->strides[2] == 2);
    CHECK(t->strides[3] == 1);
    i8[0] = 0; i8[1] = 1; i8[2] = 0; i8[3] = 0;
    tensor_set_i8(t, i8, (int8_t)42);
    CHECK(tensor_get_i8(t, i8) == 42);
    CHECK(((const int8_t *)t->data)[4] == 42); /* offset = 1 * 4 bytes */
    tensor_free(t);
}

/* ------------------------------------------------------------------ */
/* INT32 / INT64 storage + float conversions                           */
/* ------------------------------------------------------------------ */

static void test_multiple_dtypes(void)
{
    int s2[2] = {3, 3};
    int s1[1] = {4};
    int i2[2] = {1, 2};
    int i1[1] = {3};
    tensor_t *t;

    printf("[INT32 / INT64 storage]\n");
    t = tensor_create(DTYPE_INT32, 2, s2);
    if (t == NULL) {
        nfail++;
        return;
    }
    CHECK(tensor_validate(t) == 1);
    CHECK(t->nbytes == (size_t)(3 * 3 * 4));
    tensor_set_f32(t, i2, 123.0f);
    CHECK(tensor_get_f32(t, i2) == 123.0f);
    CHECK(((const int32_t *)t->data)[1 * 3 + 2] == 123);
    CHECK(tensor_get_i8(t, i2) == 123);
    tensor_print_shape(t, "mat");
    tensor_free(t);

    t = tensor_create(DTYPE_INT64, 1, s1);
    if (t == NULL) {
        nfail++;
        return;
    }
    CHECK(tensor_validate(t) == 1);
    CHECK(t->nbytes == (size_t)(4 * 8));
    tensor_set_f32(t, i1, 1.0e9f);
    CHECK(tensor_get_f32(t, i1) == 1.0e9f);
    CHECK(((const int64_t *)t->data)[3] == (int64_t)1000000000LL);
    tensor_free(t);
}

static void test_clamping(void)
{
    static float in[7]       = { 3.9f, 500.0f, -500.0f, 0.0f,
                                 127.4f, -127.9f, -3.9f };
    static const int exp[7]  = { 3, 127, -128, 0, 127, -127, -3 };
    volatile float zero_div = 0.0f;
    int s1[1] = {8};
    int idx[1];
    tensor_t *t;
    int i;

    printf("[float->int8 clamping]\n");
    in[3] = zero_div / zero_div;   /* NaN without constant-fold concerns */
    t = tensor_create(DTYPE_INT8, 1, s1);
    if (t == NULL) {
        nfail++;
        return;
    }
    for (i = 0; i < 7; i++) {
        idx[0] = i;
        tensor_set_f32(t, idx, in[i]);
        CHECK_Q(tensor_get_i8(t, idx) == (int8_t)exp[i]);
    }
    idx[0] = 5;
    CHECK(tensor_get_f32(t, idx) == -127.0f); /* cross-dtype read-back */
    tensor_free(t);

    t = tensor_create(DTYPE_FLOAT32, 1, s1);
    if (t == NULL) {
        nfail++;
        return;
    }
    idx[0] = 2;
    tensor_set_i8(t, idx, (int8_t)(-5));
    CHECK(tensor_get_f32(t, idx) == -5.0f);
    tensor_free(t);

    t = tensor_create(DTYPE_INT32, 1, s1);
    if (t == NULL) {
        nfail++;
        return;
    }
    idx[0] = 0;
    tensor_set_f32(t, idx, 1.0e20f);
    CHECK(((const int32_t *)t->data)[0] == INT32_MAX);
    idx[0] = 1;
    tensor_set_f32(t, idx, -1.0e20f);
    CHECK(((const int32_t *)t->data)[1] == INT32_MIN);
    tensor_free(t);

    t = tensor_create(DTYPE_INT64, 1, s1);
    if (t == NULL) {
        nfail++;
        return;
    }
    idx[0] = 0;
    tensor_set_f32(t, idx, 1.0e38f);
    CHECK(((const int64_t *)t->data)[0] == INT64_MAX);
    idx[0] = 1;
    tensor_set_f32(t, idx, -1.0e38f);
    CHECK(((const int64_t *)t->data)[1] == INT64_MIN);
    tensor_free(t);
}

/* ------------------------------------------------------------------ */
/* aligned allocation                                                  */
/* ------------------------------------------------------------------ */

static void test_aligned(void)
{
    static const int aligns[] = {64, 128, 256, 4096};
    int s1[1] = {16};
    tensor_t *t;
    size_t k;

    printf("[aligned allocation]\n");
    for (k = 0; k < sizeof(aligns) / sizeof(aligns[0]); k++) {
        int a = aligns[k];
        t = tensor_create_aligned(DTYPE_FLOAT32, 1, s1, a);
        if (t == NULL) {
            printf("  FAIL: tensor_create_aligned(..., %d) == NULL\n", a);
            nfail++;
            continue;
        }
        CHECK_Q(((uintptr_t)t->data % a) == 0);
        CHECK_Q(t->aligned == 1);               /* a >= 64 -> 64-aligned */
        CHECK_Q(tensor_validate(t) == 1);
        tensor_free(t);
    }

    t = tensor_create_aligned(DTYPE_FLOAT32, 1, s1, 16);
    if (t != NULL) {                            /* 16/32-byte requests legal */
        CHECK(((uintptr_t)t->data % 16) == 0);
        CHECK(tensor_validate(t) == 1);
        tensor_free(t);
    } else {
        nfail++;
    }
}

/* ------------------------------------------------------------------ */
/* invalid inputs / overflow must return NULL, never crash             */
/* ------------------------------------------------------------------ */

static void test_invalid(void)
{
    int valid[4] = {2, 2, 2, 2};
    int zero[4] = {0, 3, 4, 5};
    int neg[4] = {-2, 3, 4, 5};
    int huge[4] = {INT32_MAX, INT32_MAX, INT32_MAX, 1};
    int big3[3] = {INT32_MAX, INT32_MAX, 2};

    printf("[invalid inputs -> NULL]\n");
    CHECK(tensor_create(DTYPE_FLOAT32, 0, valid) == NULL);      /* ndim 0 */
    CHECK(tensor_create(DTYPE_FLOAT32, 5, valid) == NULL);      /* ndim > 4 */
    CHECK(tensor_create(DTYPE_FLOAT32, 1, NULL) == NULL);       /* no shape */
    CHECK(tensor_create(99, 1, valid) == NULL);                 /* bad dtype */
    CHECK(tensor_create(-1, 1, valid) == NULL);
    CHECK(tensor_create(DTYPE_FLOAT32, 4, zero) == NULL);       /* 0 dim */
    CHECK(tensor_create(DTYPE_FLOAT32, 4, neg) == NULL);        /* neg dim */
    CHECK(tensor_create(DTYPE_INT8, 4, huge) == NULL);          /* numel ovf */
    CHECK(tensor_create(DTYPE_FLOAT32, 3, big3) == NULL);

#ifdef NDEBUG
    /* invalid alignment is asserted (aborts) in debug builds */
    CHECK(tensor_create_aligned(DTYPE_FLOAT32, 1, valid, 0) == NULL);
    CHECK(tensor_create_aligned(DTYPE_FLOAT32, 1, valid, 15) == NULL);
    CHECK(tensor_create_aligned(DTYPE_FLOAT32, 1, valid, 100) == NULL);
    CHECK(tensor_create_aligned(DTYPE_FLOAT32, 1, valid, -16) == NULL);
#else
    printf("  NOTE: invalid-alignment checks skipped (debug asserts on them)\n");
#endif
}

/* ------------------------------------------------------------------ */
/* validate() corruption hunting                                       */
/* ------------------------------------------------------------------ */

static void test_validate_corruption(void)
{
    int s2[2] = {2, 3};
    tensor_t *t;
    void *orig;

    printf("[tensor_validate corruption]\n");
    t = tensor_create(DTYPE_INT8, 2, s2);
    if (t == NULL) {
        nfail++;
        return;
    }
    orig = t->data;
    CHECK(tensor_validate(t) == 1);

    t->ndim = 5;
    CHECK(tensor_validate(t) == 0);
    t->ndim = 2;
    t->shape[1] = 0;
    CHECK(tensor_validate(t) == 0);
    t->shape[1] = 3;
    t->dtype = 99;
    CHECK(tensor_validate(t) == 0);
    t->dtype = DTYPE_INT8;
    t->strides[0] = 99;
    CHECK(tensor_validate(t) == 0);
    t->strides[0] = 3;
    t->nbytes = 1;
    CHECK(tensor_validate(t) == 0);
    t->nbytes = (size_t)(2 * 3);
    t->data = NULL;
    CHECK(tensor_validate(t) == 0);
    t->data = orig;
    CHECK(tensor_validate(t) == 1);
    tensor_free(t);

    /* `aligned` flag may never claim a 64-byte boundary the pointer lacks */
    t = (tensor_t *)malloc(sizeof(*t));
    if (t != NULL) {
        void *raw = malloc(128);
        if (raw != NULL) {
            size_t off = 1;
            void *mis;
            while ((((uintptr_t)raw + off) & 63u) == 0u) {
                off++; /* guarantee a genuinely misaligned pointer */
            }
            mis = (char *)raw + off;
            memset(t->shape, 0, sizeof(t->shape));
            t->data = mis;
            t->nbytes = 64;
            t->ndim = 1;
            t->shape[0] = 64;
            t->strides[0] = 1;
            t->dtype = DTYPE_INT8;
            t->owner = 0;
            t->aligned = 1;                    /* deliberately wrong */
            CHECK(((uintptr_t)mis & 63u) != 0u);
            CHECK(tensor_validate(t) == 0);
            free(raw);
        } else {
            nfail++;
        }
        free(t);
    } else {
        nfail++;
    }
}

/* ------------------------------------------------------------------ */
/* free() semantics: NULL-safety, owner==0, double-free abort          */
/* ------------------------------------------------------------------ */

static void test_free_behaviour(void)
{
    printf("[free paths]\n");
    tensor_free(NULL);      /* must be safe */

    /* owner==0: external buffer must survive tensor_free() */
    {
        int8_t buf[4] = {10, 20, 30, 40};
        int idx[1] = {1};
        tensor_t *ext = (tensor_t *)malloc(sizeof(*ext));
        if (ext == NULL) {
            nfail++;
        } else {
            memset(ext->shape, 0, sizeof(ext->shape));
            ext->data = buf;
            ext->shape[0] = 4;
            ext->ndim = 1;
            ext->strides[0] = 1;
            ext->dtype = DTYPE_INT8;
            ext->owner = 0;
            ext->nbytes = 4;
            ext->aligned = (((uintptr_t)buf & 63u) == 0u) ? 1 : 0;
            CHECK(tensor_validate(ext) == 1);
            CHECK(tensor_get_i8(ext, idx) == 20);
            tensor_free(ext);                  /* frees struct only */
            CHECK(buf[1] == 20);
            CHECK(buf[3] == 40);               /* external buffer intact */
        }
    }

#if !defined(NDEBUG) && (defined(__unix__) || defined(__APPLE__))
    /* owner==1 with data already NULL must abort() in debug builds */
    {
        pid_t pid = fork();
        int status = 0;
        if (pid < 0) {
            printf("  NOTE: fork() failed, double-free check skipped\n");
        } else if (pid == 0) {
            tensor_t *x = (tensor_t *)malloc(sizeof(*x));
            if (x == NULL) {
                _exit(2);
            }
            memset(x->shape, 0, sizeof(x->shape));
            x->data = NULL;                    /* "already freed" state */
            x->shape[0] = 1;
            x->ndim = 1;
            x->strides[0] = 1;
            x->dtype = DTYPE_INT8;
            x->owner = 1;                      /* module owns it: gone */
            x->nbytes = 0;
            x->aligned = 0;
            tensor_free(x);                    /* must abort() here */
            _exit(0);                          /* unreachable */
        } else {
            waitpid(pid, &status, 0);
            if (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT) {
                printf("  PASS: double-free aborts with SIGABRT\n");
            } else {
                printf("  FAIL: expected SIGABRT on double-free (status=%d)\n",
                       status);
                nfail++;
            }
        }
    }
#else
    printf("  NOTE: double-free abort check skipped (debug build + POSIX only)\n");
#endif
}

/* ------------------------------------------------------------------ */
/* out-of-bounds sentinels (release/NDEBUG builds only: debug aborts)  */
/* ------------------------------------------------------------------ */

static void test_oob_release_only(void)
{
#ifdef NDEBUG
    int s4[4] = {2, 3, 4, 5};
    int inb[4] = {0, 1, 0, 0};
    int oob[4] = {9, 9, 9, 9};
    int neg[4] = {-1, 0, 0, 0};
    int s2[2] = {3, 4};
    int inb2[2] = {1, 2};
    int oob2[2] = {7, 7};
    int neg2[2] = {-1, 0};
    tensor_t *t;

    printf("[out-of-bounds sentinels (release)]\n");
    t = tensor_create(DTYPE_INT8, 4, s4);
    if (t == NULL) {
        nfail++;
        return;
    }
    tensor_set_i8(t, inb, (int8_t)42);
    CHECK(tensor_get_i8(t, oob) == 0);         /* read sentinel */
    CHECK(tensor_get_i8(t, neg) == 0);         /* negative index sentinel */
    tensor_set_i8(t, oob, (int8_t)1);          /* write is a no-op */
    tensor_set_i8(t, neg, (int8_t)1);
    CHECK(tensor_get_i8(t, inb) == 42);        /* unchanged */
    tensor_free(t);

    t = tensor_create(DTYPE_FLOAT32, 2, s2);
    if (t == NULL) {
        nfail++;
        return;
    }
    tensor_set_f32(t, inb2, 5.0f);
    {
        float q = tensor_get_f32(t, oob2);
        CHECK(q != q);                         /* NaN sentinel */
    }
    {
        float q = tensor_get_f32(t, neg2);
        CHECK(q != q);
    }
    tensor_set_f32(t, oob2, 99.0f);            /* no-op */
    tensor_set_f32(t, neg2, 99.0f);
    CHECK(tensor_get_f32(t, inb2) == 5.0f);
    tensor_free(t);
#else
    printf("  NOTE: OOB sentinel checks skipped (debug build aborts on OOB)\n");
#endif
}

/* ------------------------------------------------------------------ */
/* 1000x randomized create/validate/access/free stress                 */
/* ------------------------------------------------------------------ */

static void test_stress(void)
{
    static const int aligns[] = {16, 64, 128, 256};
    int shape[TENSOR_MAX_NDIM];
    int idx[TENSOR_MAX_NDIM];
    tensor_t *t;
    int i, k, ndim, n;

    printf("[stress: 1000 randomized tensors x 4 dtypes]\n");
    srand(12345u); /* deterministic */
    for (i = 0; i < 1000; i++) {
        ndim = (rand() % TENSOR_MAX_NDIM) + 1;
        for (k = 0; k < ndim; k++) {
            shape[k] = (rand() % 8) + 1;
        }
        if ((i & 1) == 0) {
            int a = aligns[rand() % (sizeof(aligns) / sizeof(aligns[0]))];
            t = tensor_create_aligned(rand() % 4, ndim, shape, a);
        } else {
            t = tensor_create(rand() % 4, ndim, shape);
        }
        if (t == NULL) {
            printf("  FAIL: create #%d\n", i);
            nfail++;
            continue;
        }
        if (tensor_validate(t) != 1) {
            printf("  FAIL: validate #%d\n", i);
            nfail++;
            tensor_free(t);
            continue;
        }
        for (n = 0; n < 3; n++) {
            float v = (float)((rand() % 40) - 20); /* within all int ranges */
            for (k = 0; k < ndim; k++) {
                idx[k] = rand() % shape[k];
            }
            tensor_set_f32(t, idx, v);
            if (tensor_get_f32(t, idx) != v) {
                printf("  FAIL: roundtrip #%d\n", i);
                nfail++;
                break;
            }
        }
        tensor_free(t);
    }
    printf("  stress loop complete\n");
}

/* ------------------------------------------------------------------ */

int main(void)
{
    test_basic();
    test_2d();
    test_3d_4d();
    test_multiple_dtypes();
    test_clamping();
    test_aligned();
    test_invalid();
    test_validate_corruption();
    test_free_behaviour();
    test_oob_release_only();
    test_stress();

    if (nfail == 0) {
        puts("tensor tests OK");
        return 0;
    }
    printf("tensor tests FAILED (%d)\n", nfail);
    return 1;
}