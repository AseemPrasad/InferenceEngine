# InferenceEngine

> **A zero-dependency, bit-exact INT8 neural-network inference engine and dense GEMM micro-runtime written in portable C99.**

[![Standard: C99](https://img.shields.io/badge/C-C99-blue.svg)](#)
[![Dependencies: Zero](https://img.shields.io/badge/Dependencies-Zero-brightgreen.svg)](#)
[![Accuracy: 98.7%](https://img.shields.io/badge/Accuracy-98.7%25%20vs%20FP32-success.svg)](#)
[![Determinism: Bit--Identical](https://img.shields.io/badge/Determinism-Bit--Identical-orange.svg)](#)
[![Architectures: x86__64%20%7C%20ARM64](https://img.shields.io/badge/SIMD-AVX2%20%2F%20ARM%20NEON-purple.svg)](#)

---

## What Is InferenceEngine?

**InferenceEngine** is an embeddable, single-file or modular C99 micro-runtime designed for running quantized neural networks (MLPs, feed-forward nets, and linear classifiers) with **provable numerical determinism and zero dynamic memory allocations in the hot path**.

It is architected in the tradition of **SQLite** and **STB single-header libraries**:
- **Zero External Dependencies:** No BLAS, no OpenBLAS, no MKL, no C++ runtime, and no `libm` in core kernels.
- **Two Files to Embed:** Can be integrated by simply copying `dist/ie.h` and `dist/ie.c` into any project.
- **Dual Inference Paradigms:** Supports standard dynamic activation caching and **Zero-Allocation Workspace Mode** (`model_infer_workspace`), making it safe for real-time audio (VST plugins), robotics control loops, and embedded microcontrollers.
- **Provable Bit-Identical Invariant:** Accumulations occur in exact 32-bit signed integers ($k \le 132,104$ overflow-guarded). Results are bit-for-bit identical across scalar, cache-blocked, AVX2, ARM NEON, and multi-threaded engines.

---

## Key Capabilities

| Feature | Description |
| :--- | :--- |
| **Hardware SIMD** | Auto-detected **256-bit x86 AVX2** and **128-bit ARM NEON** (ARMv8.2-A+ Dot Product `vdotq_s32` + universal fallback). |
| **Cache-Blocked GEMM** | Tiled matrix multiplication ($MC=64, KC=512, NC=64$) maintaining an $\sim 80\text{ KB}$ working set resident in L1/L2 caches. |
| **Zero-Alloc Workspace** | Calculate scratch memory once with `model_get_workspace_size()` and run inference with **0 `malloc` / `free` calls**. |
| **Persistent Thread Pool** | Condition-wait (`pthread_cond_wait`) worker pool eliminating fork-join thread spawn overhead in high-frequency loops. |
| **Native Model Format** | Compact, standalone `.iemod` binary specification with an **FNV-1a 32-bit checksum trailer** and endian-neutral portability. |
| **Python Exporter** | Offline tool (`python/ie_export.py`) supporting direct export of PyTorch `nn.Sequential` models with forward-hook activation calibration. |
| **Residual Connections** | Supports linear graphs and skip connections (`LAYER_RESIDUAL_ADD`). |

---

## 30-Second Quickstart (The Drop-In Method)

No CMake, no package managers, and no linkers required.

### 1. Copy the Amalgamated Distribution
Copy two files from `dist/` into your project source directory:
- `dist/ie.h`
- `dist/ie.c`

### 2. Write Your C Application (`main.c`)
```c
#include "ie.h"
#include <stdio.h>

int main(void) {
    // 1. Load an exported model
    model_t *model = model_load_from_binary("classifier.iemod");
    if (!model) return 1;

    // 2. Prepare tensors
    int in_shape[2]  = {1, model->input_size};
    int out_shape[2] = {1, model->output_size};
    tensor_t *input  = tensor_create(DTYPE_FLOAT32, 2, in_shape);
    tensor_t *output = tensor_create(DTYPE_FLOAT32, 2, out_shape);

    // Populate inputs...
    float *in_data = (float *)input->data;
    for (int i = 0; i < model->input_size; i++) in_data[i] = 0.5f;

    // 3. Run inference (auto-dispatches to AVX2 or NEON SIMD)
    model_infer(model, input, output, 1);

    // 4. Inspect results
    float *logits = (float *)output->data;
    printf("Output score 0: %f\n", logits[0]);

    // Cleanup
    tensor_free(input);
    tensor_free(output);
    model_free(model);
    return 0;
}
```

### 3. Compile with Any C99 Compiler
```bash
# GCC / Clang (Linux, macOS)
gcc -O3 main.c ie.c -o my_app

# MSVC (Windows)
cl.exe /O2 main.c ie.c
```

---

## Real-Time & Zero-Allocation Mode

In audio DSP callbacks (VST plugins), game tick loops, or embedded microcontrollers, calling `malloc()` or `free()` causes priority inversion and latency spikes.

InferenceEngine provides a **guaranteed zero-heap-allocation** inference path:

```c
#include "ie.h"

// 1. Calculate required scratchpad memory at startup
size_t ws_bytes = model_get_workspace_size(model, 1 /* batch size */);
void *workspace = malloc(ws_bytes); // Allocated once at startup!

// 2. Inside your 44.1 kHz audio thread or 1,000 Hz robotics loop:
void process_live_sample(tensor_t *live_input, tensor_t *live_output) {
    // Zero heap allocations occur inside this call:
    model_infer_workspace(model, live_input, live_output, workspace, ws_bytes, 1);
}
```

---

## Training & Exporting from PyTorch

Train your model in PyTorch and export it to `.iemod` in one clean step:

```python
import torch
import torch.nn as nn
from ie_export import export_pytorch_sequential

# 1. Define and train your model
model = nn.Sequential(
    nn.Linear(8, 16),
    nn.ReLU(),
    nn.Linear(16, 10)
)
model.eval()

# 2. Export with automated activation range calibration
sample_batch = torch.randn(100, 8)
export_pytorch_sequential(model, sample_batch, "classifier.iemod", model_name="sensor_net")
```

The exporter automatically:
- Symmetrically quantizes weights: $\text{scale}_W = \max(|W|) / 127.0$.
- Runs a calibration pass on `sample_batch` to compute exact activation dynamic scales.
- Computes and appends an **FNV-1a 32-bit checksum trailer**.

---

## Performance & Invariants

```
===================================================================================
Kernel Performance Benchmark (192 x 192 x 192 Matrix Multiplication)
===================================================================================
  Scalar FP32 Reference:     0.16 GOPS
  Scalar INT8 Reference:     0.16 GOPS
  Cache-Blocked INT8 (L1/L2): 11.43 GOPS   (71x speedup over scalar)
  AVX2 256-bit SIMD:         11.16 GOPS   (Bit-identical to scalar)
-----------------------------------------------------------------------------------
Inference Accuracy vs. FP32 Baseline: 98.7% (Within <1.3% error)
Accumulator Bound Guard:             k <= 132,104 (Provable INT32 overflow safety)
===================================================================================
```

---

## Repository Structure

```
InferenceEngine/
├── dist/                     # Single-file distributions (SQLite-style)
│   ├── ie.h                  # Complete public API header
│   └── ie.c                  # Complete unified implementation
├── include/                  # Modular public headers
│   ├── tensor.h              # Multi-dimensional tensor container
│   ├── quantization.h        # Affine FP32 <-> INT8 quantization
│   ├── matmul.h              # GEMM kernels & configuration
│   ├── layer.h               # Layer graph node definitions
│   ├── model.h               # Model lifecycle, workspace & binary I/O
│   ├── inference.h           # Execution engine & context API
│   ├── cpu_features.h        # Runtime CPU detection & topology
│   └── thread_pool.h         # Persistent condition-wait worker pool
├── src/                      # Modular implementation files
│   ├── matmul_blocked.c      # Cache-tiled matrix multiplication
│   ├── matmul_avx2.c         # x86-64 256-bit vectorization
│   ├── matmul_neon.c         # ARMv8/ARMv9 128-bit vectorization
│   ├── matmul_multithreaded.c# Row-band multi-threaded GEMM
│   ├── thread_pool.c         # Condition-wait thread pool
│   ├── inference.c           # Sequential inference & workspace engine
│   └── model.c               # Model binary serialization & checksums
├── python/                   # Python tooling
│   └── ie_export.py          # PyTorch exporter & calibration bridge
├── tools/                    # Build tooling
│   └── amalgamate.py         # Amalgamation bundler
├── tests/                    # Exhaustive correctness test harness
│   ├── test_all_correctness.c
│   └── test_serialization_and_workspace.c
├── benchmark/                # Performance and cache profiling suites
└── docs/                     # Comprehensive technical documentation
```

---

## Documentation Index

Read the in-depth technical manuals in `docs/`:

1. [01 — Overview](docs/01-overview.md): Mission, design philosophy, and capabilities.
2. [02 — Architecture](docs/02-architecture.md): Deep-dive into memory hierarchy, data flow, and context design.
3. [03 — Numerics Contract](docs/03-numerics-contract.md): Mathematical proofs of bit-identical determinism and quantization invariants.
4. [04 — GEMM Kernels](docs/04-gemm-kernels.md): Hardware vectorization (AVX2/NEON), cache blocking ($MC/KC/NC$), and threading.
5. [05 — Model Inference](docs/05-model-inference.md): Inference pipeline, zero-alloc workspace mechanics, and `.iemod` binary specification.
6. [06 — Platform & CPU Detection](docs/06-platform.md): Runtime CPUID, cache size discovery, and OS topology probes.
7. [07 — Build System](docs/07-build.md): Modular CMake build targets, compiler warning policies, and single-file usage.
8. [08 — Tools & Benchmarks](docs/08-tools-benchmarks.md): Benchmark suites, crossover studies, and profiling utilities.
9. [09 — Testing & Validation](docs/09-testing-validation.md): Bit-for-bit equivalence testing, memory safety audits, and test harness details.
10. [10 — Results](docs/10-results.md) & [RESULTS.md](RESULTS.md): Architectural design parameters and performance measurements.
11. [11 — Roadmap & History](docs/11-roadmap-history.md): Technical roadmap and project development history.

---

## License

Standard permissive C99 open-source reference code. See project headers for details.
