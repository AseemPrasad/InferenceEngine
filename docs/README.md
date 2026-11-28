# InferenceEngine — Technical Documentation Index

Documentation index for the **INT8 InferenceEngine**, a portable, zero-dependency dense GEMM and neural-network inference engine written in C99.

This directory is the authoritative technical manual for the codebase. Every `include/` header carries a strict contract; these documents explain *why* the engine is designed as it is, how memory and hardware pipelines operate, and how to build, test, benchmark, and deploy it.

---

## Technical Manual Index

| Document | Title & Focus |
| :--- | :--- |
| **[01-overview.md](01-overview.md)** | **Overview & Mission**: Core purpose, architectural values, status matrix, and design philosophy. |
| **[02-architecture.md](02-architecture.md)** | **Architecture & System Design**: Memory layout, dual execution paradigms (Standard vs. Zero-Alloc Workspace), and persistent thread-pool design. |
| **[03-numerics-contract.md](03-numerics-contract.md)** | **Numerics & Quantization**: Exact 32-bit accumulation math, mathematical overflow proof ($k \le 132,104$), and bit-identical invariants. |
| **[04-gemm-kernels.md](04-gemm-kernels.md)** | **GEMM Compute Engines**: Scalar, Cache-Blocked ($MC=64, KC=512, NC=64$), x86 AVX2, ARM NEON, and Threaded execution. |
| **[05-model-inference.md](05-model-inference.md)** | **Model Inference & Serialization**: Execution graph, `.iemod` native binary format specification, FNV-1a checksums, and residual additions. |
| **[06-platform.md](06-platform.md)** | **Platform & Hardware Probing**: Runtime CPUID, ARM HWCAP, OS cache hierarchy discovery (Linux/macOS/Windows), and monotonic timers. |
| **[07-build.md](07-build.md)** | **Build System & Toolchains**: Modular CMake configuration, single-file amalgamation (`dist/ie.h`, `dist/ie.c`), and compiler options. |
| **[08-tools-benchmarks.md](08-tools-benchmarks.md)** | **Benchmarking & Tooling**: Performance profiling (GFLOPS/GOPS), cache crossover studies, and Python PyTorch exporter usage. |
| **[09-testing-validation.md](09-testing-validation.md)** | **Testing & Quality Assurance**: Bit-for-bit test harness (`test_all_correctness.c`), workspace validation, and memory safety audits. |
| **[10-results.md](10-results.md)** | **Results & Measurements**: Detailed performance benchmarks, speedup ratios, and cross-reference with `RESULTS.md`. |
| **[11-roadmap-history.md](11-roadmap-history.md)** | **Roadmap & History**: Technical development history and future architectural directions. |

---

## Quick Reference

- **Standard**: ANSI C99 (`-std=c99`, extensions off), zero external libraries, zero dynamic heap allocations in workspace mode.
- **Top-Level Directories**:
  - `dist/` — Single-file amalgamation (`ie.h`, `ie.c`) for drop-in use.
  - `include/` — Modular public API headers.
  - `src/` — Modular C99 engine implementations.
  - `python/` — PyTorch model exporter and activation range calibration tool.
  - `tools/` — Code generation and amalgamation utilities.
  - `tests/` — Correctness and serialization test runners.
  - `benchmark/` — Throughput and cache crossover benchmarking utilities.
  - `models/` — Reference models (`tiny_model.c`).
