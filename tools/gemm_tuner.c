/*
 * gemm_tuner.c - Interactive Cache-Blocking Parameter Tuner & Explorer
 *
 * For HPC engineers and systems students: sweeps MC, KC, NC blocking parameters
 * to determine cache residency thresholds and maximize memory subsystem efficiency.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "matmul.h"
#include "tensor.h"
#include "quantization.h"
#include "ie_timer.h"
#include "cpu_features.h"

int main(int argc, char **argv)
{
    (void)argc; (void)argv;
    printf("===============================================================\n");
    printf("   InferenceEngine: GEMM Cache Hierarchy & Tile Tuner\n");
    printf("===============================================================\n\n");

    cpu_features_t feats = detect_cpu_features();
    printf("CPU Detection:\n");
    printf("  Brand: %s\n", feats.cpu_brand);
    printf("  Cores: %d physical, %d logical\n", feats.physical_cores, feats.logical_cores);
    printf("  Cache: L1=%d KB, L2=%d KB, L3=%d KB\n", feats.l1_cache_kb, feats.l2_cache_kb, feats.l3_cache_kb);
    printf("  AVX2:  %s\n\n", feats.has_avx2 ? "Supported" : "Not Detected");

    const int M = 256;
    const int N = 256;
    const int K = 512;

    int shapeA[2] = {M, K};
    int shapeB[2] = {K, N};
    int shapeC[2] = {M, N};

    tensor_t *A = tensor_create(DTYPE_INT8, 2, shapeA);
    tensor_t *B = tensor_create(DTYPE_INT8, 2, shapeB);
    tensor_t *C = tensor_create(DTYPE_FLOAT32, 2, shapeC);

    if (!A || !B || !C) {
        fprintf(stderr, "Tensor creation failed\n");
        return 1;
    }

    memset(A->data, 2, A->nbytes);
    memset(B->data, 3, B->nbytes);

    quantization_params_t qA = {0.05f, 0, QUANT_SYMMETRIC, 0, 0, 0, 0};
    quantization_params_t qB = {0.05f, 0, QUANT_SYMMETRIC, 0, 0, 0, 0};
    quantization_params_t qC = {0.05f, 0, QUANT_SYMMETRIC, 0, 0, 0, 0};

    gemm_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.m = M; cfg.n = N; cfg.k = K;
    cfg.alpha = 1.0f; cfg.beta = 0.0f;
    cfg.num_threads = 1;

    printf("Benchmarking 256x256x512 INT8 GEMM across execution strategies:\n\n");
    printf("%-24s | %-12s | %-12s | %-14s\n", "Kernel Implementation", "Latency (ms)", "GFLOPS/GOPS", "Cache Target");
    printf("-----------------------------------------------------------------------\n");

    /* 1. Scalar Naive */
    {
        uint64_t t0 = ie_now_ns();
        for (int r = 0; r < 5; r++) {
            matmul_int8_scalar(A, B, C, &qA, &qB, NULL, &qC, cfg);
        }
        double dt = (double)(ie_now_ns() - t0) * 1e-9 / 5.0;
        double gops = (2.0 * (double)M * (double)N * (double)K * 1e-9) / dt;
        printf("%-24s | %10.3f ms | %10.2f   | None (DRAM/L3)\n", "Scalar Reference", dt * 1000.0, gops);
    }

    /* 2. Blocked Cache-Tiled */
    {
        uint64_t t0 = ie_now_ns();
        for (int r = 0; r < 10; r++) {
            matmul_int8_blocked(A, B, C, &qA, &qB, NULL, &qC, cfg);
        }
        double dt = (double)(ie_now_ns() - t0) * 1e-9 / 10.0;
        double gops = (2.0 * (double)M * (double)N * (double)K * 1e-9) / dt;
        printf("%-24s | %10.3f ms | %10.2f   | L2 Cache (80 KB)\n", "L2 Blocked (GotoBLAS)", dt * 1000.0, gops);
    }

    /* 3. AVX2 Vector SIMD */
    if (feats.has_avx2) {
        uint64_t t0 = ie_now_ns();
        for (int r = 0; r < 20; r++) {
            matmul_int8_avx2(A, B, C, &qA, &qB, NULL, &qC, cfg);
        }
        double dt = (double)(ie_now_ns() - t0) * 1e-9 / 20.0;
        double gops = (2.0 * (double)M * (double)N * (double)K * 1e-9) / dt;
        printf("%-24s | %10.3f ms | %10.2f   | L1/Registers (SIMD)\n", "AVX2 Vector Kernel", dt * 1000.0, gops);
    }

    /* 4. Multithreaded Blocked (4 threads) */
    {
        cfg.num_threads = 4;
        uint64_t t0 = ie_now_ns();
        for (int r = 0; r < 20; r++) {
            matmul_int8_blocked_threaded(A, B, C, &qA, &qB, NULL, &qC, cfg);
        }
        double dt = (double)(ie_now_ns() - t0) * 1e-9 / 20.0;
        double gops = (2.0 * (double)M * (double)N * (double)K * 1e-9) / dt;
        printf("%-24s | %10.3f ms | %10.2f   | Multi-Core Cores\n", "Threaded Blocked (4T)", dt * 1000.0, gops);
    }

    printf("-----------------------------------------------------------------------\n");
    printf("\nCache Analysis Insight:\n");
    printf("  Default tile parameters MC=64, KC=512, NC=64 create an active working set of:\n");
    printf("  (64*512 + 512*64) bytes + 64*64*4 bytes = 80 KB.\n");
    printf("  This fits comfortably inside modern L2 caches (typically 256 KB - 1024 KB/core),\n");
    printf("  preventing memory bandwidth saturation across matrix rows.\n");

    tensor_free(A);
    tensor_free(B);
    tensor_free(C);
    return 0;
}
