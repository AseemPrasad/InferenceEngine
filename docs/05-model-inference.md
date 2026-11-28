# 05 — Model Inference & Serialization

## 1. Sequential Execution Graph

InferenceEngine represents neural networks as an ordered array of layer nodes (`layer_t`):

```
Input [m x k] ──► LAYER_MATMUL ──► LAYER_RELU ──► LAYER_RESIDUAL_ADD ──► LAYER_OUTPUT
```

### Supported Layer Types
- `LAYER_MATMUL` (Type 0): Quantized matrix multiply + optional 1D FP32/INT32 bias addition. Incoming activation is quantized using `layer->qA_in`, multiplied in exact INT32, dequantized to FP32, and offset by bias.
- `LAYER_RELU` (Type 1): In-place or separate FP32 activation node computing $\max(0, x)$.
- `LAYER_OUTPUT` (Type 2): Terminal identity node copying the final FP32 activation into caller-supplied output memory.
- `LAYER_RESIDUAL_ADD` (Type 3): Skip-connection node adding activations from a previous layer index:
  $$\text{current}[j] = \text{current}[j] + \text{layer\_outputs}[\text{source\_layer\_idx}][j]$$

---

## 2. Dual Inference Modes

### A. Standard Inference (`model_infer`)
```c
int model_infer(model_t *m, tensor_t *input, tensor_t *output, int num_threads);
```
- Automatically promotes 1-D vectors `[elements]` to 2-D matrices `[1, elements]`.
- Caches layer intermediate activations in `model->layer_outputs` for debugging.
- Allocates transient conversion tensors dynamically per layer.

### B. Zero-Allocation Workspace Inference (`model_infer_workspace`)
```c
size_t model_get_workspace_size(const model_t *m, int batch_size);

int model_infer_workspace(model_t *m, tensor_t *input, tensor_t *output,
                          void *workspace, size_t workspace_size, int num_threads);
```
- Pre-calculates exact maximum transient memory required across all layers.
- Uses caller-supplied `workspace` memory with 64-byte alignment.
- **Zero calls to `malloc()` or `free()` during execution.** Guaranteed safe for real-time audio threads and embedded microcontrollers.

---

## 3. Native Model Binary Specification (`.iemod`)

InferenceEngine defines an endian-portable, standalone binary specification with integrity verification:

```
+-------------------------------------------------------------------------+
| Magic Header: "IEMOD" (5 bytes ASCII)                                  |
+-------------------------------------------------------------------------+
| Format Version: uint32 (1)                                              |
| Model Name: uint32 len + UTF-8 bytes                                    |
| Input Size: int32                                                       |
| Output Size: int32                                                      |
| qInput: Quantization Record (scale f32, zero_point i32, scheme i32, ...) |
| Number of Layers: int32                                                 |
+-------------------------------------------------------------------------+
| Per-Layer Records (for each layer 0 .. N-1):                            |
|   - Layer Type: int32                                                   |
|   - Layer Name: uint32 len + UTF-8 bytes                                |
|   - m, n, k: int32 x 3                                                  |
|   - Quantization Records x 4 (qW, qB, qA_in, qA_out)                    |
|   - Has Bias Flag: uint32 (0 or 1)                                      |
|   - Weights Tensor Record (dtype, ndim, shape[4], nbytes, raw data)     |
|   - Bias Tensor Record (optional)                                       |
+-------------------------------------------------------------------------+
| Checksum Trailer: uint32 FNV-1a hash across all bytes from version to   |
| the end of the last layer payload                                       |
+-------------------------------------------------------------------------+
```

### FNV-1a Checksum Algorithm
Integrity is validated against bit corruption using 32-bit FNV-1a:
$$\text{hash} = 2166136261$$
$$\text{hash} = (\text{hash} \oplus \text{byte}) \times 16777619 \pmod{2^{32}}$$
If the computed checksum does not match the file trailer, `model_load_from_binary()` rejects the model and returns `NULL`.
