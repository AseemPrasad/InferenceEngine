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
 *   LAYER_MATMUL   quantized matrix multiply + optional bias, then requantize
 *                  to the output activation quantization (qA_out).
 *   LAYER_RELU     rectified linear unit, applied on the FP32 dequantized
 *                  activation before requantizing to qA_out.
 *   LAYER_OUTPUT   terminal identity: emits the model's FP32 result into the
 *                  caller-supplied output tensor (see model.h).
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
 *   qW / qB describe the static weights/bias; qA_in the activation entering
 *   the layer; qA_out the activation the layer writes. Every layer may use
 *   different parameters, though tiny models typically share one scale.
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
#define LAYER_MATMUL 0   /* quantized matmul (+ optional bias) + requantize */
#define LAYER_RELU   1   /* ReLU on the dequantized activation + requantize */
#define LAYER_OUTPUT 2   /* terminal identity: emit FP32 model result */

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
} layer_t;

#endif /* LAYER_H_INCLUDED */