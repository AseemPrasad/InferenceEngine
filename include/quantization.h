#ifndef QUANTIZATION_H_INCLUDED
#define QUANTIZATION_H_INCLUDED

/*
 * quantization.h - affine FP32 <-> INT8 quantization for the INT8 engine.
 *
 * Affine mapping between a real FP32 value x and a quantized integer q:
 *     q   = round((x - zero_point) / scale)      clamped to the int8 range
 *     x   = q * scale + zero_point
 *
 * Per-tensor (single scale/zero-point) parameters. For matmul payloads,
 * C is kept as an INT32 accumulator; A and B are INT8 activations/weights.
 *
 * SCHEMES
 *   QUANT_SYMMETRIC (default, v1):
 *     scale      = max(|min_val|, |max_val|) / 127.0
 *     zero_point = 0
 *     q = round(x / scale),  q in [-128, 127]
 *     True for any input whose range is symmetric about zero; weights are
 *     typically already so, which is what makes this the default.
 *
 *   QUANT_ASYMMETRIC (optional fallback for activations):
 *     scale      = (max_val - min_val) / 255.0
 *     zero_point = round(min_val + 128 * scale)  (centres q into [-128,127])
 *     q = round((x - zero_point) / scale),  q in [-128, 127]
 *     x = q * scale + zero_point
 *     Uses the full 8-bit range for asymmetric distributions.
 *     Constant data has no range to spread: scale = 1.0, zero_point = value.
 *
 * ERROR METRICS (used by tests and measure_quantization_error):
 *     MAE             = mean(|original - dequantized|)
 *     MSE             = mean((original - dequantized)^2)
 *     relative error  = MAE / mean(|original|)
 *
 * RETURN CODES (functions returning int):
 *    0  success
 *   -1  invalid arguments: NULL tensor/params, dtype mismatch, bad scheme,
 *       mismatched shapes, or out-of-range quantization parameters.
 */

#include <stdint.h>

#include "tensor.h"

/* Quantization schemes */
#define QUANT_SYMMETRIC   0
#define QUANT_ASYMMETRIC  1

/* ---- quantization parameters ---------------------------------------- */
typedef struct {
    float   scale;    /* step size: q = (x - zero_point) / scale           */
    int32_t zero_point; /* real value encoded at q = 0 (0 for symmetric)    */
    float   min_val;  /* FP32 range actually represented                   */
    float   max_val;  /*                                                    */
    int     scheme;   /* QUANT_SYMMETRIC or QUANT_ASYMMETRIC               */
    float   calibration_min; /* observed range from calibration data       */
    float   calibration_max; /*                                              */
} quantization_params_t;

/*
 * quantize_tensor_f32_to_int8 - convert each FP32 element of src_f32 to an
 * INT8 element of dst_i8 using `params` (round-half-away, clamped to
 * [-128, 127]). src_f32 must be DTYPE_FLOAT32, dst_i8 DTYPE_INT8, and the
 * shapes must match element-for-element.
 *
 * A NaN or Inf in src_f32 is an error: a warning is logged to stderr and
 * -1 is returned. Values that round outside [-128, 127] are clamped (never
 * silently truncated/overflowed); each clamp is logged to stderr and
 * counted in the return value. Returns the number of clipped elements
 * (0 = clean, everything exactly representable).
 */
int quantize_tensor_f32_to_int8(tensor_t *src_f32, tensor_t *dst_i8,
                                quantization_params_t *params);

/*
 * dequantize_tensor_int8_to_f32 - convert each INT8 element of src_i8 back
 * to FP32: x = q * scale + zero_point. src_i8 must be DTYPE_INT8, dst_f32
 * DTYPE_FLOAT32, shapes matching. Returns 0 on success.
 */
int dequantize_tensor_int8_to_f32(tensor_t *src_i8, tensor_t *dst_f32,
                                  quantization_params_t *params);

/*
 * compute_quantization_params_symmetric - derive `params` from data_f32
 * (DTYPE_FLOAT32) using the symmetric scheme (scale = max(|min|,|max|)/127).
 * min_val/max_val and calibration_min/max are filled from the data range.
 * All-zero (or otherwise range-less) data yields scale = 1.0 so every value
 * maps to q = 0 exactly. Returns 0 on success, -1 on invalid input (NULL,
 * wrong dtype, empty data, or non-finite values).
 */
int compute_quantization_params_symmetric(tensor_t *data_f32,
                                          quantization_params_t *params);

/*
 * compute_quantization_params_asymmetric - derive `params` from data_f32
 * using the asymmetric scheme (scale = (max-min)/255, zero_point centred so
 * the full int8 range is used). Constant data yields scale = 1.0 and
 * zero_point = min. Returns 0 on success, -1 on invalid input (NULL, wrong
 * dtype, empty data, or non-finite values).
 */
int compute_quantization_params_asymmetric(tensor_t *data_f32,
                                           quantization_params_t *params);

/*
 * measure_quantization_error - quantify the round-trip loss of the given
 * params. `original_f32` is the source FP32 tensor, `quantized_i8` the
 * INT8 tensor produced from it. Computes MAE, MSE and the maximum absolute
 * error, logs a summary to stderr, and warns for any element whose relative
 * error exceeds 1%. Returns the MAE
 *     mean(|original - dequantize(quantized)|)
 * computed with the int8-to-f32 round trip. Returns -1.0f on invalid
 * arguments (NULL tensors, dtype mismatch, mismatched shapes, NULL params).
 */
float measure_quantization_error(tensor_t *original_f32,
                                 tensor_t *quantized_i8,
                                 quantization_params_t *params);

#endif /* QUANTIZATION_H_INCLUDED */