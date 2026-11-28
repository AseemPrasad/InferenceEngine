# 02 — Architecture & System Design

## 1. System Philosophy

InferenceEngine is designed around two non-negotiable architectural requirements:
1. **Mathematical Determinism**: Results must be bit-for-bit identical regardless of hardware vector width (scalar, AVX2, NEON) or thread scheduling.
2. **Deterministic Latency**: For real-time applications (audio DSP, robotics, high-frequency control loops), heap memory allocations (`malloc`/`free`) in the execution path must be zero.

---

## 2. High-Level System Architecture

```
                    ┌──────────────────────────────────────────────┐
                    │               User Application               │
                    │         (Audio VST / Game / Embedded)        │
                    └──────────────────────┬───────────────────────┘
                                           │
                    ┌──────────────────────▼───────────────────────┐
                    │      InferenceEngine C99 API (ie.h)          │
                    └───────┬───────────────────────────────┬──────┘
                            │                               │
            Standard Mode   │               Workspace Mode  │
            (Dynamic Cache) │               (Zero-Alloc)    │
                            │                               │
    ┌───────────────────────▼─────────┐   ┌─────────────────▼──────────────┐
    │     model_infer()               │   │   model_infer_workspace()      │
    │  - Allocates activation cache   │   │  - Zero heap allocations       │
    │  - Best for debugging/testing   │   │  - Static pre-sized arena      │
    └───────────────────────┬─────────┘   └─────────────────┬──────────────┘
                            │                               │
                            └───────────────┬───────────────┘
                                            │
                        ┌───────────────────▼───────────────────┐
                        │      Sequential Execution Graph       │
                        │   MATMUL | RELU | RESIDUAL_ADD        │
                        └───────────────────┬───────────────────┘
                                            │
        ┌───────────────────────────────────┼───────────────────────────────────┐
        ▼                                   ▼                                   ▼
┌───────────────┐                   ┌───────────────┐                   ┌───────────────┐
│  x86-64 AVX2  │                   │   ARM NEON    │                   │ Cache-Blocked │
│  256-bit SIMD │                   │  128-bit SIMD │                   │ L1/L2 Tiled   │
└───────────────┘                   └───────────────┘                   └───────────────┘
```

---

## 3. Dual Execution Paradigms

### A. Standard Execution (`model_infer`)
- Activations flow between layers as FP32 tensors.
- Each layer caches its output in `model->layer_outputs[i]`.
- Best suited for diagnostic inspection, validation testing, and exploratory scripts.

### B. Zero-Allocation Workspace Execution (`model_infer_workspace`)
- Uses a caller-allocated scratchpad memory arena.
- **Contract**:
  1. Caller queries required scratch memory once:
     ```c
     size_t ws_bytes = model_get_workspace_size(model, batch_size);
     ```
  2. Caller allocates `workspace` (on heap, stack, or static memory).
  3. Inference executes without a single `malloc()` or `free()`:
     ```c
     model_infer_workspace(model, input, output, workspace, ws_bytes, num_threads);
     ```
- **Memory Arena Layout**:
  The workspace holds double-buffered (ping-pong) FP32 activations plus one transient INT8 conversion buffer with strict 64-byte alignment:
  $$\text{Total Bytes} = 2 \times (\text{batch} \times \max(\text{dim}) \times 4) + (\text{batch} \times \max(K) \times 1) + 512\text{ (padding)}$$

---

## 4. Persistent Execution Context (`ie_context_t`)

To eliminate the thread spawn and termination overhead associated with standard fork-join multi-threading:
- `ie_context_create(model, batch_size, num_threads)`:
  - Spawns long-lived worker threads waiting on a condition variable (`pthread_cond_wait`).
  - Pre-allocates the inference workspace arena once at application initialization.
- `ie_context_infer(ctx, input, output)`:
  - Wakes up sleeping worker threads with zero context creation latency.
  - Workers execute disjoint row-bands and signal completion via `pthread_cond_broadcast`.
- `ie_context_free(ctx)`:
  - Shuts down worker threads cleanly and frees memory at application termination.

---

## 5. Tensor Memory Model (`tensor_t`)

- **Row-Major Layout**: Dimensions indexed as `[batch, height, width, channels]`.
- **Precomputed Byte Strides**:
  $$\text{strides}[i] = \text{element\_size} \times \prod_{j=i+1}^{\text{ndim}-1} \text{shape}[j]$$
- **Alignment**: Standard heap allocations via `malloc()`; 64-byte cache-aligned allocations via `_aligned_malloc()` (Windows) or `posix_memalign()` (POSIX).
- **Ownership**: `owner == 1` indicates tensor owns its buffer and releases it on `tensor_free()`; `owner == 0` denotes a non-owning borrowed view.
