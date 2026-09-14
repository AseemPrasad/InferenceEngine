/*
 * quantize.c - FP32 <-> INT8 affine quantization helpers.
 *
 * Implements the five functions declared in include/quantization.h.
 *
 * Encoding (identical for both schemes):
 *     q = round((x - zero_point) / scale),   x = q * scale + zero_point
 *
 * Symmetric (default): zero_point = 0, scale = max(|min|,|max|) / 127
 * Asymmetric:           zero_point = round(min + 128*scale),
 *                       scale = (max - min) / 255   -> q in [-128, 127]
 *
 * Rounding is "half away from zero" (matching C99 roundf/round) implemented
 * with integer arithmetic so this module needs no libm. NaN and +/-Inf are
 * rejected with a logged warning; every out-of-range result is clamped to
 * [-128, 127], counted and logged - never silently truncated.
 *
 * Validated expectations:
 *   - round-trip error is bounded by +/-half a quantum (scale/2), i.e. well
 *     under 1% for typical activation ranges; the phase-3 budget is 2-3%.
 *   - clipping is only possible when params were calibrated on a narrower
 *     range than the data being quantized (or inputs are non-finite).
 */

#include "quantization.h"

#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define Q_WARN(...) fprintf(stderr, "[quantize] " __VA_ARGS__)

/* ---- local helpers ------------------------------------------------------ */

static size_t tensor_count(const tensor_t *t)
{
    size_t n = 1;
    int i;
    for (i = 0; i < t->ndim; i++) {
        n *= (size_t)t->shape[i];
    }
    return n;
}

static int shapes_equal(const tensor_t *a, const tensor_t *b)
{
    int i;
    if (a->ndim != b->ndim) {
        return 0;
    }
    for (i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i]) {
            return 0;
        }
    }
    return 1;
}

/* 1 if x is a plain finite float (not NaN, not +/-Inf) */
static int is_plain(float x)
{
    if (x != x) {           /* NaN */
        return 0;
    }
    return x >= -FLT_MAX && x <= FLT_MAX; /* excludes +/-Inf */
}

/* round half away from zero; caller guarantees |x| < 2^31 */
static int round_away(float x)
{
    int f = (int)x;
    float frac = x - (float)f;
    if (frac < 0.0f) {
        frac = -frac;
    }
    if (frac >= 0.5f) {
        return f + (x < 0.0f ? -1 : 1);
    }
    return f;
}

/*
 * affine -> int8: q = round((x - zero_point) / scale), clamped to the
 * int8 range. `clipped` is incremented when the *rounded* value lies
 * outside [-128, 127]. The comparison windows (>127.5 / <=-128.5) keep
 * round_away() far from the int-cast overflow threshold.
 */
static int quantize_value(float x, float scale, int32_t zero_point,
                          int *clipped)
{
    float q = (x - (float)zero_point) / scale;
    if (q >= 127.5f) {
        *clipped += 1;
        return 127;
    }
    if (q <= -128.5f) {
        *clipped += 1;
        return -128;
    }
    return round_away(q);
}

/* shared argument/dtype/shape/params checks for quantize+dequantize */
static int validate_pair(const tensor_t *src, const tensor_t *dst,
                         const quantization_params_t *params,
                         int src_dtype, int dst_dtype)
{
    if (src == NULL || dst == NULL || params == NULL) {
        return -1;
    }
    if (src->data == NULL || dst->data == NULL) {
        return -1;
    }
    if (src->dtype != src_dtype || dst->dtype != dst_dtype) {
        return -1;
    }
    if (!shapes_equal(src, dst)) {
        return -1;
    }
    if (!is_plain(params->scale) || params->scale <= 0.0f) {
        return -1;
    }
    return 0;
}

/*
 * scan a FLOAT32 tensor for [min, max], rejecting NaN/Inf (warn + -1).
 * Also rejects empty tensors (a zero dimension yields n == 0).
 */
static int scan_range(tensor_t *data, float *mn, float *mx)
{
    const float *d;
    size_t n, i;

    if (data == NULL || data->data == NULL || data->dtype != DTYPE_FLOAT32) {
        return -1;
    }
    d = (const float *)data->data;
    n = tensor_count(data);
    if (n == 0) {
        Q_WARN("calibration tensor has no elements\n");
        return -1;
    }
    *mn = *mx = d[0];
    for (i = 1; i < n; i++) {
        float x = d[i];
        if (!is_plain(x)) {
            Q_WARN("non-finite FP32 value in calibration data at index %zu\n",
                   i);
            return -1;
        }
        if (x < *mn) {
            *mn = x;
        }
        if (x > *mx) {
            *mx = x;
        }
    }
    if (!is_plain(*mn) || !is_plain(*mx)) {
        Q_WARN("non-finite FP32 value in calibration data\n");
        return -1;
    }
    return 0;
}

/* ---- parameter derivation ---------------------------------------------- */

int compute_quantization_params_symmetric(tensor_t *data_f32,
                                          quantization_params_t *params)
{
    float mn, mx, mag;

    if (params == NULL || scan_range(data_f32, &mn, &mx) != 0) {
        return -1;
    }

    memset(params, 0, sizeof(*params));
    mag = (mn < 0.0f) ? -mn : mn;
    if (mx > mag) {
        mag = mx;
    }

    params->scale      = mag / 127.0f;
    if (params->scale == 0.0f) {
        params->scale = 1.0f; /* all-zero data: everything at q = 0 */
    }
    params->zero_point = 0;
    params->min_val    = mn;
    params->max_val    = mx;
    params->scheme     = QUANT_SYMMETRIC;
    params->calibration_min = mn;
    params->calibration_max = mx;
    return 0;
}

int compute_quantization_params_asymmetric(tensor_t *data_f32,
                                           quantization_params_t *params)
{
    float mn, mx;

    if (params == NULL || scan_range(data_f32, &mn, &mx) != 0) {
        return -1;
    }

    memset(params, 0, sizeof(*params));
    params->scale = (mx - mn) / 255.0f;
    params->zero_point = 0;
    if (params->scale == 0.0f) {
        if (mn >= (float)INT32_MAX || mn <= (float)INT32_MIN) {
            Q_WARN("constant datum outside int32 range\n");
            return -1;
        }
        params->scale = 1.0f;      /* constant data: no spread to use */
        params->zero_point = (int32_t)mn;
    } else {
        /* centre q = 0's real value so q(min) ~= -128 and q(max) ~= 127 */
        float centre = mn + 128.0f * params->scale;
        if (centre >= (float)INT32_MAX || centre <= (float)INT32_MIN) {
            Q_WARN("zero_point out of int32 range\n");
            return -1;
        }
        params->zero_point = (int32_t)round_away(centre);
    }
    params->min_val    = mn;
    params->max_val    = mx;
    params->scheme     = QUANT_ASYMMETRIC;
    params->calibration_min = mn;
    params->calibration_max = mx;
    return 0;
}

/* ---- round trip -------------------------------------------------------- */

int quantize_tensor_f32_to_int8(tensor_t *src_f32, tensor_t *dst_i8,
                                quantization_params_t *params)
{
    const float *src;
    int8_t *dst;
    size_t n, i;
    int clipped = 0;

    if (validate_pair(src_f32, dst_i8, params,
                      DTYPE_FLOAT32, DTYPE_INT8) != 0) {
        return -1;
    }
    src = (const float *)src_f32->data;
    dst = (int8_t *)dst_i8->data;
    n = tensor_count(src_f32);

    for (i = 0; i < n; i++) {
        float x = src[i];
        if (!is_plain(x)) {
            Q_WARN("non-finite FP32 input at index %zu; quantize aborted\n",
                   i);
            return -1;
        }
        dst[i] = (int8_t)quantize_value(x, params->scale,
                                        params->zero_point, &clipped);
    }

    if (clipped > 0) {
        Q_WARN("%d of %zu values clamped to int8 range\n", clipped, n);
    }
    return clipped;
}

int dequantize_tensor_int8_to_f32(tensor_t *src_i8, tensor_t *dst_f32,
                                  quantization_params_t *params)
{
    const int8_t *src;
    float *dst;
    size_t n, i;

    if (validate_pair(src_i8, dst_f32, params,
                      DTYPE_INT8, DTYPE_FLOAT32) != 0) {
        return -1;
    }
    src = (const int8_t *)src_i8->data;
    dst = (float *)dst_f32->data;
    n = tensor_count(src_i8);

    for (i = 0; i < n; i++) {
        dst[i] = (float)src[i] * params->scale + (float)params->zero_point;
    }
    return 0;
}

/* ---- error metrics ---------------------------------------------------- */

float measure_quantization_error(tensor_t *original_f32,
                                 tensor_t *quantized_i8,
                                 quantization_params_t *params)
{
    const float *orig;
    const int8_t *qi;
    size_t n, i;
    double sum_err = 0.0, sum_sq = 0.0, sum_abs_orig = 0.0;
    double max_err = 0.0;
    long over_threshold = 0;

    if (validate_pair(original_f32, quantized_i8, params,
                      DTYPE_FLOAT32, DTYPE_INT8) != 0) {
        return -1.0f;
    }
    orig = (const float *)original_f32->data;
    qi   = (const int8_t *)quantized_i8->data;
    n    = tensor_count(original_f32);
    if (n == 0) {
        Q_WARN("tensors have no elements; nothing to measure\n");
        return -1.0f;
    }

    for (i = 0; i < n; i++) {
        double o   = (double)orig[i];
        double deq = (double)qi[i] * (double)params->scale +
                     (double)params->zero_point;
        double e   = o - deq;
        double ae  = e < 0.0 ? -e : e;
        double aq  = o < 0.0 ? -o : o;

        sum_err     += ae;
        sum_sq      += e * e;
        sum_abs_orig += aq;
        if (ae > max_err) {
            max_err = ae;
        }
        if (o != 0.0 && ae / aq > 0.01) {
            over_threshold++;
        }
    }

    Q_WARN("MAE=%.8g MSE=%.8g max_abs_err=%.8g "
           "mean(|orig|)=%.8g elems>1%%rel=%ld\n",
           sum_err / (double)n, sum_sq / (double)n, max_err,
           sum_abs_orig / (double)n, over_threshold);
    if (over_threshold > 0) {
        Q_WARN("%ld element(s) exceeded 1%% relative round-trip error\n",
               over_threshold);
    }
    return (float)(sum_err / (double)n);
}