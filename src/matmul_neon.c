/*
 * matmul_neon.c - ARM NEON 128-bit vector quantized GEMM.
 *
 * Implements the locked INT8 GEMM contract for ARM architectures.
 * Uses 32-bit integer accumulation for exact bit-identical equivalence
 * with scalar, blocked, and AVX2 kernels.
 */

#include "matmul.h"

#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>

int matmul_int8_neon(tensor_t *A, tensor_t *B, tensor_t *C_out,
                     quantization_params_t *qA, quantization_params_t *qB,
                     quantization_params_t *qC_in,
                     quantization_params_t *qC_out,
                     gemm_config_t config)
{
    int m = config.m;
    int n = config.n;
    int k = config.k;
    float dequant_scale;
    const int8_t *a_base;
    const int8_t *b_base;
    int i, j, p;

    (void)qC_in;

    if (config.transposeA != 0 || config.transposeB != 0) {
        return matmul_int8_scalar(A, B, C_out, qA, qB, qC_in, qC_out, config);
    }
    if (k > 132104) {
        return -2;
    }

    dequant_scale = qA->scale * qB->scale;
    a_base = (const int8_t *)A->data;
    b_base = (const int8_t *)B->data;

    for (i = 0; i < m; i++) {
        const int8_t *a_row = a_base + (size_t)i * (size_t)k;

        for (j = 0; j < n; j++) {
            int32x4_t acc_vec = vdupq_n_s32(0);
            int32_t scalar_sum = 0;
            p = 0;

#if defined(__ARM_FEATURE_DOTPROD)
            /* ARMv8.2-A+ Dot Product: 16 elements per step */
            for (; p <= k - 16; p += 16) {
                int8x16_t va = vld1q_s8(a_row + p);
                int8_t b_arr[16];
                int idx;
                for (idx = 0; idx < 16; idx++) {
                    b_arr[idx] = b_base[(size_t)(p + idx) * (size_t)n + (size_t)j];
                }
                int8x16_t vb = vld1q_s8(b_arr);
                acc_vec = vdotq_s32(acc_vec, va, vb);
            }
#else
            /* Universal ARMv8 NEON: 8 elements per step */
            for (; p <= k - 8; p += 8) {
                int8x8_t va = vld1_s8(a_row + p);
                int8_t b_arr[8];
                int idx;
                for (idx = 0; idx < 8; idx++) {
                    b_arr[idx] = b_base[(size_t)(p + idx) * (size_t)n + (size_t)j];
                }
                int8x8_t vb = vld1_s8(b_arr);
                int16x8_t prod = vmull_s8(va, vb);
                acc_vec = vpadalq_s16(acc_vec, prod);
            }
#endif
            scalar_sum = vgetq_lane_s32(acc_vec, 0) +
                         vgetq_lane_s32(acc_vec, 1) +
                         vgetq_lane_s32(acc_vec, 2) +
                         vgetq_lane_s32(acc_vec, 3);

            /* Remainder loop */
            for (; p < k; p++) {
                scalar_sum += (int32_t)a_row[p] *
                              (int32_t)b_base[(size_t)p * (size_t)n + (size_t)j];
            }

            if (C_out->dtype == DTYPE_FLOAT32) {
                float *c_out = (float *)C_out->data;
                c_out[(size_t)i * (size_t)n + (size_t)j] = (float)scalar_sum * dequant_scale;
            } else if (C_out->dtype == DTYPE_INT8) {
                float fval = (float)scalar_sum * dequant_scale;
                float qf = fval / qC_out->scale;
                int32_t q = (int32_t)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
                int8_t *c_out = (int8_t *)C_out->data;
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                c_out[(size_t)i * (size_t)n + (size_t)j] = (int8_t)q;
            }
        }
    }

    return 0;
}

#else

/* Non-ARM fallback forwarder */
int matmul_int8_neon(tensor_t *A, tensor_t *B, tensor_t *C_out,
                     quantization_params_t *qA, quantization_params_t *qB,
                     quantization_params_t *qC_in,
                     quantization_params_t *qC_out,
                     gemm_config_t config)
{
    return matmul_int8_blocked(A, B, C_out, qA, qB, qC_in, qC_out, config);
}

#endif
