#ifndef LAYER_H_INCLUDED
#define LAYER_H_INCLUDED

/*
 * layer.h - sequential inference-graph node for the INT8 engine.
 *
 * A layer_t is one node in a model's feed-forward chain. v1 has no branches
 * or control flow: layers execute in array order, each consuming the
 * previous layer's output (or the model input) and producing an activation
 * tensor cached in model_t.layer_outputs.
 *
 * LAYER TYPES
 *   LAYER_MATMUL   quantized matrix multiply + optional bias. The INCOMING
 *                  activation is quantized with qA_in, multiplied in exact
 *                  int32, and dequantized back to a FP32 output by the
 *                  kernel (bias, if any, is added on the FP32 result).
 *   LAYER_RELU     rectified linear unit on the FP32 activation: max(0, x).
 *   LAYER_OUTPUT   terminal identity: the FP32 model result is copied into
 *                  the caller-supplied output tensor (see model.h).
 *
 * SHAPE CONVENTION (MATMUL):
 *   C[m x n] = A[m x k] @ W[k x n], where:
 *     m  = activation rows (batch; from the previous layer's output)
 *     k  = inner dimension (input_size for input-connected layers)
 *     n  = output dimension
 *   `weights` must be a 2-D INT8 tensor with shape [k, n] (row-major, the
 *   exact B-operand layout the INT8 GEMM kernels expect).
 *
 * BIAS
 *   `bias` is optional (NULL = none). When present it must be 1-D with `n`
 *   elements and dtype DTYPE_FLOAT32 or DTYPE_INT32. v1 applies it in FP32
 *   after the matmul's dequantization and before requantization; qB records
 *   the scale/zero-point used when the bias was derived.
 *
 * QUANTIZATION
 *   qW / qB describe the static weights/bias. qA_in is used by the layer
 *   itself to quantize its incoming activation for the matmul; qA_out
 *   records the quantization expected of the layer's FP32 output when a
 *   downstream layer consumes it (the consumer re-quantizes with its own
 *   qA_in, so qA_out is informative; scale > 0 is enforced by the kernel's
 *   FP32-output validation). Every layer may use different parameters,
 *   though tiny models typically share one scale.
 *
 * OWNERSHIP
 *   The layer does not own its tensors: it borrows `weights`/`bias` (static,
 *   typically file-lifetime) and `name` is a borrowed label string. When a
 *   layer is added to a model, model_add_layer() deep-copies everything the
 *   model needs so the caller may free the originals afterwards.
 */

#include "tensor.h"
#include "quantization.h"

/* Layer types */
#define LAYER_MATMUL       0   /* quantized matmul (+ optional bias) + requantize */
#define LAYER_RELU         1   /* ReLU on the dequantized activation + requantize */
#define LAYER_OUTPUT       2   /* terminal identity: emit FP32 model result */
#define LAYER_RESIDUAL_ADD 3   /* element-wise residual addition from a prior layer */
#define LAYER_TANH         4   /* hyperbolic tangent activation via fast LUT/approx */
#define LAYER_SIGMOID      5   /* logistic sigmoid activation via fast LUT/approx */

typedef struct {
    int layer_type;                 /* one of LAYER_*                         */
    tensor_t *weights;              /* INT8 static weights, 2-D [k x n]       */
    tensor_t *bias;                 /* FP32 or INT32, 1-D [n]; NULL = none    */
    quantization_params_t qW;       /* weights quantization                   */
    quantization_params_t qB;       /* bias quantization (derivation record)  */
    quantization_params_t qA_in;    /* input activation quantization          */
    quantization_params_t qA_out;   /* output activation quantization         */
    int m, n, k;                    /* MATMUL shape (see SHAPE CONVENTION)    */
    char *name;                     /* borrowed label, e.g. "fc1" (may be
                                       NULL; not freed by the layer)          */
    int source_layer_idx;           /* For LAYER_RESIDUAL_ADD: prior layer index */
} layer_t;

#endif /* LAYER_H_INCLUDED */