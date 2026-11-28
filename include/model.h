#ifndef MODEL_H_INCLUDED
#define MODEL_H_INCLUDED

/*
 * model.h - sequential INT8 inference model (v1).
 *
 * A model_t owns an ordered array of layer_t nodes plus the per-layer
 * activation cache. v1 executes strictly sequentially:
 *
 *   y0 = input                       (FP32 activation, 1-D or 2-D)
 *   yi = layer_i(y_{i-1})            for i in 0..num_layers-1
 *   result = y_last (FP32)           copied into the caller's output tensor
 *
 * Activations flow between layers as FP32. Each LAYER_MATMUL node quantizes
 * its INCOMING activation to INT8 with its own qA_in, computes the
 * exact-int32 GEMM, and receives an FP32-dequantized result; requantization
 * is decided by the consumer, not the producer.
 *
 * NUMERICS (v1)
 *   MATMUL node: quantize input with qA_in (symmetric, as the locked v1
 *   kernel contract requires), GEMM in exact int32 with the kernel
 *   dequantizing once to FP32 using qA_in->scale * qW->scale (see
 *   matmul_int8_* in matmul.h), then add the FP32/INT32 bias (if any) per
 *   output column. Result stays FP32.
 *   RELU node: FP32 max(0, x); output requantization is not performed here.
 *   OUTPUT node: terminal identity; model_infer copies the final FP32
 *   activation into the caller's DTYPE_FLOAT32 `output` tensor.
 *   layer->qA_out records the quantization expected of the layer's FP32
 *   output when a downstream layer consumes it. It is informative (the
 *   consumer re-quantizes with its own qA_in); only scale > 0 is enforced,
 *   because the FP32-output kernel path validates qC_out.
 *
 * THREADING
 *   model_infer() forwards `num_threads` into the matmul dispatch: 1 ->
 *   single-threaded kernel (matmul_int8_avx2 with automatic runtime
 *   fallback), >1 -> matmul_int8_blocked_threaded. num_threads must be in
 *   [1, GEMM_MAX_THREADS]. On builds without pthreads (no IE_HAVE_THREADED)
 *   the >1 case silently runs single-threaded; results are unchanged. The
 *   quantize/relu/bias post-pass is single-threaded.
 *
 * RETURN CODES (all functions returning int)
 *   0  success
 *  -1  invalid arguments (NULL pointer, inconsistent shapes/params)
 *  -2  invalid configuration (unsupported layer type/dtype, file/format
 *      error, size mismatch with the input/output tensors)
 *  -3  allocation failure
 *
 * BINARY FORMAT (model_save_to_binary / model_load_from_binary, v1)
 *   All integers native-endian, quantization_params_t stored field-order as
 *   (scale f32, zero_point i32, scheme i32, min_val f32, max_val f32,
 *   calibration_min f32, calibration_max f32):
 *
 *     magic      4 bytes "IEMOD"
 *     version    u32  = 1
 *     name       u32 len + len bytes            (len 0 -> NULL)
 *     input      i32 input_size
 *     output     i32 output_size
 *     qInput     quantization record
 *     num_layers i32
 *     per layer:
 *       layer_type i32
 *       name       u32 len + len bytes
 *       m, n, k    i32 x3
 *       qW, qB, qA_in, qA_out    quantization records x4
 *       has_bias   u32  (0 or 1)
 *       weights    tensor record
 *       bias       tensor record                (only if has_bias == 1)
 *     trailer    u32 FNV-1a hash of every byte from offset 4 ("version") to
 *                the end of the last layer record (exclusive of the trailer)
 *
 *   tensor record: dtype i32, ndim i32 (1..4), shape[4] i32 (unused dims 0),
 *   nbytes u32, then nbytes of element data. model_load_from_binary
 *   reconstructs the tensor with tensor_create().
 *
 *   model_load_from_binary() returns NULL (and prints a reason to stderr) on
 *   any error: wrong magic/version, truncated file, hash mismatch, or a
 *   structural inconsistency (e.g. ndim/`n`/dtype that tensor_create or the
 *   layer validation rejects).
 */

#include "layer.h"

typedef struct {
    layer_t **layers;             /* array of exactly num_layers slot pointers;
                                     empty slots are NULL until filled in order
                                     by model_add_layer() (owned)             */
    int num_layers;               /* fixed capacity == array length          */
    tensor_t **layer_outputs;     /* per-layer FP32 activation cache, indexed
                                     by layer position; allocated on the first
                                     model_infer() call, freed by model_free  */
    int input_size;               /* input activation element count per row   */
    int output_size;              /* final result element count              */
    quantization_params_t qInput; /* reserved in v1: input arrives as FP32 and
                                     each layer quantizes with its own qA_in;
                                     kept for serialization/metadata and the
                                     future INT8-input path                   */
    char *name;                   /* model label (owned copy)                */
} model_t;

/*
 * model_create - allocate a model with capacity for `num_layers` layers
 * (>= 1). The name is initialized to NULL; input_size/output_size/qInput are
 * left for the caller. Returns NULL on invalid num_layers or OOM.
 */
model_t *model_create(int num_layers);

/*
 * model_free - release the layer array, the activation cache (all of model's
 * owned tensor storage), the model name, and the model struct. NULL-safe.
 */
void model_free(model_t *m);

/*
 * model_add_layer - deep-copy `layer` (struct, borrowed name string, and the
 * pointed-to weights/bias tensor storage) into the model. Returns 0 on
 * success, -1 on NULL/incompatible arguments, -2 when the model's layer
 * capacity is full or the layer fails model-level validation (weights bias
 * dtype/shape constraints, k/n consistency with input_size/output_size).
 */
int model_add_layer(model_t *m, layer_t *layer);

/*
 * model_infer - run the model sequentially on `input` and write the final
 * FP32 activation into `output` (DTYPE_FLOAT32, output_size elements).
 * `input` is a DTYPE_FLOAT32 activation (1-D with input_size elements, or
 * 2-D [m x input_size]) whose quantization is chosen per layer by each
 * LAYER_MATMUL node's qA_in (a 1-D input is promoted to [1 x input_size]).
 * `num_threads` in [1, GEMM_MAX_THREADS]. Layer activations are cached in
 * model->layer_outputs for inspection; a previous run's cache is released
 * at the start of each call. Returns 0 on success, -1/-2/-3 per the contract.
 */
int model_infer(model_t *m, tensor_t *input, tensor_t *output, int num_threads);

/*
 * model_get_workspace_size - calculate the scratch memory (in bytes) needed
 * to run inference on `m` with zero heap allocations.
 * `batch_size` is the activation row count (1 for 1-D or single-item batch).
 * Returns byte count, or 0 on error.
 */
size_t model_get_workspace_size(const model_t *m, int batch_size);

/*
 * model_infer_workspace - zero-heap-allocation inference path.
 * Uses caller-allocated memory `workspace` of at least `workspace_size` bytes
 * (queried via model_get_workspace_size). Guaranteed to never call malloc/free
 * during execution. Returns 0 on success.
 */
int model_infer_workspace(model_t *m, tensor_t *input, tensor_t *output,
                          void *workspace, size_t workspace_size, int num_threads);

/* Persistent execution context (avoids per-inference heap and thread-pool allocations) */
typedef struct {
    model_t       *model;
    void          *pool; /* opaque thread_pool_t handle */
    void          *workspace;
    size_t         workspace_size;
    int            num_threads;
} ie_context_t;

/* Create long-lived engine context: pre-allocates scratch memory and worker threads once */
ie_context_t *ie_context_create(model_t *m, int batch_size, int num_threads);

/* Fast inference using persistent context (zero allocation, zero thread spawn overhead) */
int ie_context_infer(ie_context_t *ctx, tensor_t *input, tensor_t *output);

/* Release persistent context resources */
void ie_context_free(ie_context_t *ctx);

/*
 * model_print_summary - one line per layer: type, name, m/n/k, per-output
 * bytes, and per-layer quantization scale/zero-point; plus model totals.
 * Returns 0 on success, -1 on a NULL model.
 */
int model_print_summary(model_t *m);

/*
 * model_save_to_binary - write the model (structure + static weights/bias +
 * quantization parameters) in the BINARY FORMAT described above. Returns 0
 * on success, -1 on NULL arguments, -2 on file/IO error.
 */
int model_save_to_binary(model_t *m, const char *filepath);

/*
 * model_load_from_binary - rebuild a model from a file written by
 * model_save_to_binary (same format/version). Returns the model on success,
 * NULL on any error (file/format/validation/OOM; reason printed to stderr).
 */
model_t *model_load_from_binary(const char *filepath);

/*
 * model_load_from_memory - restore a complete model graph directly from a
 * contiguous memory buffer (e.g. Flash ROM / embedded byte array in .rodata).
 * Zero file-system calls; performs exact same validation and FNV-1a check.
 * Returns NULL on error or data corruption.
 */
model_t *model_load_from_memory(const void *buffer, size_t size);

#endif /* MODEL_H_INCLUDED */