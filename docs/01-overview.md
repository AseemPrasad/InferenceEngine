# 01 — Overview

## What This Is

A small, high-integrity, **portable INT8 neural-network inference engine** and dense GEMM micro-runtime written in **C99**, with **zero external runtime dependencies**. It implements everything required to train, export, and run deep feed-forward neural networks in integer arithmetic on modern CPUs:

- **Dense N-D Tensor Container (`tensor.h` / `tensor.c`)**: Row-major strided tensors supporting `FLOAT32`, `INT8`, `INT32`, and `INT64` with up to 64-byte alignment and double-free guards.
- **Affine FP32 $\leftrightarrow$ INT8 Quantization (`quantization.h` / `quantize.c`)**: Symmetric and asymmetric quantization models with bounds checking and clipping counters.
- **Five GEMM Compute Engines (`matmul.h`)**: Portable scalar FP32, reference scalar INT8, cache-blocked INT8, 256-bit x86 AVX2 SIMD, and 128-bit ARM NEON SIMD.
- **Thread-Parallel Execution (`thread_pool.h` / `matmul_multithreaded.c`)**: Row-band matrix partitioning utilizing a long-lived condition-wait worker pool.
- **Dual Inference Paradigms (`inference.h` / `model.h`)**:
  - *Standard Mode:* Dynamic activation caching for inspection and debugging.
  - *Zero-Allocation Workspace Mode (`model_infer_workspace`):* Static scratchpad execution with **zero dynamic heap allocations in the hot path**, making it safe for real-time audio threads and embedded loops.
- **Native Model Persistence (`model.c`)**: Compact `.iemod` binary specification with an **FNV-1a 32-bit checksum trailer** and endian-neutral portability.
- **Python Tooling (`python/ie_export.py`)**: Direct exporter for PyTorch `nn.Sequential` models with forward-hook activation dynamic range calibration.
- **Single-File Amalgamation (`tools/amalgamate.py`, `dist/`)**: Single-header and single-source SQLite-style distribution (`dist/ie.h`, `dist/ie.c`).

---

## Mission

Provide a **correct, documented, portable, dependency-free** INT8 inference and GEMM reference implementation whose numeric behavior is *exactly specified*, guaranteeing:

1. **Bit-Identical Determinism Across All Execution Engines:**
   Results are bit-identical across scalar, cache-blocked, AVX2, ARM NEON, and multi-threaded paths for the same inputs. Tests assert exact equality (`memcmp`) rather than floating-point tolerances.
2. **Zero Allocation in Critical Paths:**
   Real-time systems (audio DSP, robotics control) cannot tolerate `malloc`/`free` calls during execution. InferenceEngine pre-calculates scratch memory requirements so inference runs entirely within a caller-allocated static buffer.
3. **Effortless Integration:**
   Users can choose either full modular CMake builds or single-file drop-in integration (`#include "ie.h"`), compiling on any standard C99 compiler in seconds.

---

## Design Principles

- **Exact Integers, Then One Dequantization:**
  INT8 matrix multiplications accumulate in exact 32-bit signed integers. An inner-dimension bound ($k \le 132,104$) guarantees zero integer overflow, making accumulation order independent of hardware architecture or thread scheduling.
- **Symmetric Quantization as Default:**
  $\text{scale} = \max(|\min|, |\max|) / 127.0$, $\text{zero\_point} = 0$. Eliminates zero-point subtraction in inner loops and provides optimal representation for zero-centered weights.
- **FP32 Inter-Layer Activations:**
  Activations dequantize to FP32 between layers. Each layer dynamically quantizes incoming activations using its own calibrated scale (`qA_in`), preventing quantization error compounding.
- **No Platform Dependencies in Core Logic:**
  Operating system-specific APIs are isolated strictly to `src/ie_cpu.c` (CPU feature discovery). The core runtime compiles anywhere a C99 compiler exists.
- **Compiler Warning Policy:**
  `-Wall -Wextra -Wpedantic -Werror` (GCC/Clang), `/W4 /WX` (MSVC). Zero warnings allowed.

---

## Current Status & Verification

| Component | Status | Verification |
| :--- | :--- | :--- |
| **Numerical Correctness** | **100% Passed** | Bit-identical across Scalar, Blocked, AVX2, NEON (`test_all_correctness.c`) |
| **Inference Accuracy** | **98.7% vs FP32** | Evaluated on 8-16-16-10 MLP (`tiny_model.c`), well within the 95% budget |
| **Memory Safety** | **Verified Clean** | Bounds checking on all tensor indexing, double-free detection, zero leaks |
| **Workspace Inference** | **Verified Clean** | Zero `malloc` calls during `model_infer_workspace()` |
| **Binary Model I/O** | **Verified Clean** | Full save/load roundtrip with FNV-1a checksum validation |
| **Amalgamated Build** | **Verified Clean** | Drop-in compilation verified with GCC, Clang, and MSVC |
