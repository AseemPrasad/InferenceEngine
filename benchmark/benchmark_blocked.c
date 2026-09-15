/*
 * benchmark_blocked.c - scalar vs cache-blocked INT8 GEMM speed comparison.
 *
 * For every size s in {64, 128, 256, 512} (m = n = k = s), times
 * matmul_int8_scalar() and matmul_int8_blocked() and reports throughput in
 * GOPS (counts the 2*m*n*k MAC operator-count of a GEMM) plus the speedup
 *   speedup = blocked_GOPS / scalar_GOPS
 * (equivalently the wall-clock time ratio).
 *
 * Methodology: tensors are filled with a deterministic PRNG. Each kernel
 * gets WARMUP uninstrumented calls (the FP32 output is verified bit-identical
 * between the kernels on the last warm-up), then REPS timed calls whose total
 * elapsed time is averaged.
 *
 * EXPECTED TRADE-OFF (documented at the top of src/matmul_blocked.c): at
 * 64x64 the scratch allocation and per-chunk preload overhead usually let
 * the scalar kernel win; from ~256x256 up the cache blocking shows a
 * measured ~2-4x on modern x86. This program prints both sides of the
 * crossover rather than asserting a single speedup, so the trade-off stays
 * visible on machines where the crossover point differs.
 *
 * Hardware view of cache behavior (Linux, optional - the library itself
 * avoids hardware counters to stay portable):
 *   perf stat -e L1-dcache-load-misses,L1-dcache-store-misses,cache-misses \
 *            -r 5 ./bin/benchmark_blocked
 *
 * The tile constants under test are whatever MC/KC/NC (and
 * IE_BLOCKED_L1/L2_BYTES) src/matmul_blocked.c was built with.
 */

#include "ie_timer.h"
#include "matmul.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WARMUP      5
#define REPS        10
#define SIZES_COUNT 4

static uint32_t rng_state = 0x9E3779B9u;

static uint8_t rnd_u8(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (uint8_t)rng_state;
}

static tensor_t *make_i8(int rows, int cols)
{
    int shape[2];
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_INT8, 2, shape);
    if (t) {
        int i, count = rows * cols;
        for (i = 0; i < count; i++) {
            ((int8_t *)t->data)[i] = (int8_t)((int)rnd_u8() - 128);
        }
    }
    return t;
}

static tensor_t *make_f32_zero(int rows, int cols)
{
    int shape[2];
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t) {
        memset(t->data, 0, (size_t)rows * (size_t)cols * sizeof(float));
    }
    return t;
}

/* run `which` kernel REPS times, return average seconds per call */
static double time_kernel(tensor_t *A, tensor_t *B, tensor_t *C,
                          quantization_params_t *qa, quantization_params_t *qb,
                          quantization_params_t *qout, gemm_config_t *cfg,
                          int blocked)
{
    uint64_t t0, t1;
    int it;

    for (it = 0; it < WARMUP; it++) {
        if (blocked) {
            matmul_int8_blocked(A, B, C, qa, qb, NULL, qout, *cfg);
        } else {
            matmul_int8_scalar(A, B, C, qa, qb, NULL, qout, *cfg);
        }
    }
    t0 = ie_now_ns();
    for (it = 0; it < REPS; it++) {
        if (blocked) {
            matmul_int8_blocked(A, B, C, qa, qb, NULL, qout, *cfg);
        } else {
            matmul_int8_scalar(A, B, C, qa, qb, NULL, qout, *cfg);
        }
    }
    t1 = ie_now_ns();
    return (double)(t1 - t0) * 1e-9 / (double)REPS;
}

int main(void)
{
    static const int sizes[SIZES_COUNT] = {64, 128, 256, 512};
    quantization_params_t qa, qb, qout;
    int si;

    memset(&qa, 0, sizeof(qa));
    qa.scale = 0.01f;
    qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = 0.01f;
    qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f;
    qout.scheme = QUANT_SYMMETRIC;

    printf("%8s | %14s | %14s | %8s\n", "Size", "Scalar_GOPS",
           "Blocked_GOPS", "Speedup");
    printf("---------+----------------+----------------+--------\n");

    for (si = 0; si < SIZES_COUNT; si++) {
        int s = sizes[si];
        int m = s, n = s, k = s;
        tensor_t *A, *B, *Cscalar, *Cblocked;
        gemm_config_t cfg;
        double t_sc, t_bl, g_sc, g_bl, speedup;
        int rc_sc, rc_bl;

        A = make_i8(m, k);
        B = make_i8(k, n);
        Cscalar = make_f32_zero(m, n);
        Cblocked = make_f32_zero(m, n);
        if (A == NULL || B == NULL || Cscalar == NULL || Cblocked == NULL) {
            fprintf(stderr, "benchmark: allocation failed at size %d\n", s);
            tensor_free(A);
            tensor_free(B);
            tensor_free(Cscalar);
            tensor_free(Cblocked);
            return 1;
        }

        memset(&cfg, 0, sizeof(cfg));
        cfg.m = m;
        cfg.n = n;
        cfg.k = k;
        cfg.alpha = 1.0f;
        cfg.beta = 0.0f;
        cfg.num_threads = 1;

        /* bit-identical output is part of Phase 5's exit criterion: run each
         * kernel once here and memcmp the FP32 results before timing */
        rc_sc = matmul_int8_scalar(A, B, Cscalar, &qa, &qb, NULL, &qout, cfg);
        rc_bl = matmul_int8_blocked(A, B, Cblocked, &qa, &qb, NULL, &qout, cfg);
        if (rc_sc != 0 || rc_bl != 0) {
            printf("  size %4d: kernel error (scalar=%d blocked=%d)\n",
                   s, rc_sc, rc_bl);
            tensor_free(A);
            tensor_free(B);
            tensor_free(Cscalar);
            tensor_free(Cblocked);
            return 1;
        }
        {
            int identical = memcmp(Cscalar->data, Cblocked->data,
                                   (size_t)m * (size_t)n * sizeof(float)) == 0;
            if (!identical) {
                fprintf(stderr, "benchmark: blocked != scalar at size %d\n", s);
                tensor_free(A);
                tensor_free(B);
                tensor_free(Cscalar);
                tensor_free(Cblocked);
                return 1;
            }
        }

        t_sc = time_kernel(A, B, Cscalar, &qa, &qb, &qout, &cfg, 0);
        t_bl = time_kernel(A, B, Cblocked, &qa, &qb, &qout, &cfg, 1);

        g_sc = (2.0 * (double)m * (double)n * (double)k) / (t_sc * 1e9);
        g_bl = (2.0 * (double)m * (double)n * (double)k) / (t_bl * 1e9);
        speedup = g_bl / g_sc;

        printf("%8d | %14.3f | %14.3f | %8.2fx\n", s, g_sc, g_bl, speedup);

        tensor_free(A);
        tensor_free(B);
        tensor_free(Cscalar);
        tensor_free(Cblocked);
    }

    printf("Note: at 64x64 the tile setup/scratch overhead usually makes\n"
           "scalar win; the blocked kernel is expected to pull 2-4x ahead\n"
           "from 256x256 up (see src/matmul_blocked.c).\n");
    puts("benchmark blocked OK");
    return 0;
}