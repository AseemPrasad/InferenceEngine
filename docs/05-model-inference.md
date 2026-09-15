# 05 — Model / Inference / Tiny Model

## Layers (`include/layer.h`)

A `layer_t` is one node in a sequential feed-forward chain. v1 has no branches
or control flow; layers execute in array order.

```c
typedef struct {
    int layer_type;              /* LAYER_MATMUL / LAYER_RELU / LAYER_OUTPUT */
    tensor_t *weights;           /* INT8, 2-D [k x n] (MATMUL only)         */
    tensor_t *bias;              /* FP32 or INT32, 1-D [n]; NULL = none      */
    quantization_params_t qW;    /* weights quantization                     */
    quantization_params_t qB;    /* bias quantization (derivation record)    */
    quantization_params_t qA_in; /* this layer quantizes its input with this */
    quantization_params_t qA_out;/* informative: expected output quant       */
    int m, n, k;                 /* MATMUL geometry                          */
    char *name;                  /* borrowed label, e.g. "fc1" (owned copy
                                    created by model_add_layer)              */
} layer_t;
```

- **LAYER_MATMUL**: quantize incoming activation with `qA_in` (symmetric),
  exact-int32 GEMM, dequant once with `qA_in.scale * qW.scale`, add bias
  (FP32 or INT32) per output column in FP32. Output FP32.
- **LAYER_RELU**: `max(0, x)` FP32 elementwise, shape preserved.
- **LAYER_OUTPUT**: terminal identity; the final FP32 activation is copied
  to the caller's output tensor by `model_infer`.

Ownership note: the layer borrows `weights`/`bias`/`name`; when added to a
model, `model_add_layer` deep-copies everything the model needs.

## Model lifecycle (`include/model.h`, `src/model.c`)

```c
model_t { layer_t **layers; int num_layers; tensor_t **layer_outputs;
          int input_size; int output_size; quantization_params_t qInput;
          char *name; }
```

- `model_create(num_layers)`: allocate arrays of exactly `num_layers` slots
  + the activation-cache pointer array. Returns NULL on OOM/invalid count.
- `model_add_layer(m, layer)`: **deep-copy** the layer struct, name string,
  weights and bias tensor storage into the next free slot. Validates:
  - MATMUL: `m,n,k >= 1`; weights 2-D INT8 `[k x n]`; bias (if any) 1-D `[n]`
    FP32 or INT32; `qA_in`/`qW` symmetric positive-scale; `qA_out` positive
    scale (only).
  - Sets `input_size` (first MATMUL only, from its `k`) and `output_size`
    (every MATMUL overwrites with its `n`).
  - Return codes: 0 ok / -1 args/shapes / -2 config (unknown type, capacity
    full, bad params) / -3 OOM.
- `model_free(m)`: NULL-safe deep teardown of layers, tensors, names,
  activation cache (all `m->layer_outputs`), model name, model struct.
- `model_print_summary(m)`: pretty-prints one line per layer (type, name,
  m/n/k, scales, bias flag) plus the model totals.

## Inference (`model_infer`, `src/inference.c`)

Full algorithm and return codes live in [02-architecture.md](02-architecture.md)
and the header comments. Quick recap:

- Signature: `int model_infer(model_t *m, tensor_t *input, tensor_t *output,
  int num_threads)`.
- `input`/`output` must be FP32; 1-D input is promoted to `[1 x input_size]`.
  Output element count must equal `m->output_size` (1-D or 2-D OK).
- `num_threads ∈ [1, GEMM_MAX_THREADS]` (else `-2`).
- Layers run in order; results cached in `m->layer_outputs` (fully released
  and re-allocated each call). Note: `LAYER_OUTPUT` marks the terminal slot
  with `NULL`.
- Dispatch per MATMUL node:
  - `num_threads > 1` **and** build has `IE_HAVE_THREADED` →
    `matmul_int8_blocked_threaded`
  - else `matmul_int8_avx2` (runtime AVX2 with bit-identical blocked
    fallback). Output identical either way.
- Failure leaves the partial cache for inspection; `-1/-2/-3` codes as
  documented; kernel error codes propagate unchanged.

## Tiny demo model (`models/tiny_model.c`)

Deterministic MLP used by `inference_probe`, `inference_benchmark`, and the
Phase-9 harness:

```
input [1 x 8] → fc1(8x16 + bias) → relu1 → fc2(16x16 + bias) → relu2
              → fc3(16x10 + bias) → relu3 → output [1 x 10]
```

6 layers: MATMUL, RELU, MATMUL, RELU, MATMUL, RELU (no explicit OUTPUT node —
the last RELU's activation is the result).

Build details (`create_tiny_model()`):
- Weights: deterministic `int8` in `[-8, 7]` (bounded, never the int8 edge),
  `qW.scale = 8/127`. Filled by `w_value(i,j,seed)`:
  `(i*1009 + j*31 + seed) * 2654435761u` xorshift-folded, `%16 - 8`.
- Bias: FP32 in `[-0.1, +0.1)` from the same deterministic hash family.
- Activation scales: **uniform `1/128`** on fc1/fc2 (qA_in and qA_out) and
  `1/128` in / `1.0` out on fc3 (see [03-numerics-contract.md](
  03-numerics-contract.md) for why this matches actual hidden magnitudes).
- Builder borrows name strings, deep-copies tensors/layers into the model via
  `model_add_layer`, then frees its own temporaries — the result is fully
  self-contained (own `model_free()`).
- `model->name = "tiny_mlp_8_16_16_10"`, `input_size=8`, `output_size=10`.

Reproducibility: everything is seed-derived ⇒ summary lines and any
measurements are repeatable runs-to-run.

## Binary model format (`model_save_to_binary` / `model_load_from_binary`)

> **Status**: the format is fully specified in `include/model.h`; both
> functions are declared there. Their implementation lands in a future
> model-IO step (tracked in [11-roadmap-history.md](11-roadmap-history.md)).

Native-endian layout:

```
magic      4 bytes  "IEMOD"
version    u32      = 1
name       u32 len + len bytes                (len 0 → NULL)
input      i32      input_size
output     i32      output_size
qInput     quantization record
num_layers i32
per layer:
  layer_type i32
  name       u32 len + len bytes
  m, n, k    i32 ×3
  qW, qB, qA_in, qA_out    ×4 quantization records
  has_bias   u32          (0 or 1)
  weights    tensor record
  bias       tensor record                   (only if has_bias==1)
trailer    u32 FNV-1a hash of every byte from offset 4 ("version")
           through the end of the last layer record
```

Tensor record: `dtype i32, ndim i32 (1..4), shape[4] i32 (unused == 0),
nbytes u32, then nbytes of element data`.

Quantization record field order:
`scale f32, zero_point i32, scheme i32, min_val f32, max_val f32,
calibration_min f32, calibration_max f32`.

`model_load_from_binary()` returns NULL + a stderr reason on any error
(wrong magic/version, truncation, hash mismatch, structural inconsistency).