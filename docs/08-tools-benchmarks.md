# 08 — Tooling & Benchmarking

## 1. Benchmarking Suite (`benchmark/`)

InferenceEngine provides three dedicated profiling binaries built under `build/bin/`:

### A. GEMM Kernel Performance Matrix (`benchmark_all`)
```bash
./build/bin/benchmark_all <warmup_iters> <measure_iters> <max_threads>
# Example: ./build/bin/benchmark_all 10 5 8
```
- Measures throughput across all compute engines (FP32 Scalar, INT8 Scalar, Cache-Blocked, AVX2, and Multi-Threaded).
- Evaluates four matrix geometries: $64^3, 128^3, 256^3, 512^3$.
- Reports execution times in milliseconds, throughput in GFLOPS / GOPS, and thread scaling efficiency.

### B. Cache Crossover Analysis (`benchmark_blocked`)
```bash
./build/bin/benchmark_blocked
```
- Compares portable scalar INT8 against the cache-blocked kernel across increasing matrix dimensions ($M=N=K$ from 16 to 512).
- Pinpoints the empirical crossover point where the $\sim 80\text{ KB}$ L2 cache tile overhead surpasses scalar execution.

### C. End-to-End Model Benchmark (`benchmark_inference`)
```bash
./build/bin/benchmark_inference <iterations>
# Example: ./build/bin/benchmark_inference 100
```
- Measures latency distributions (mean, p50, p99), throughput (inferences/sec), memory footprint, and numerical drift against an FP32 reference model.

---

## 2. Python Model Exporter (`python/ie_export.py`)

A clean bridge between PyTorch / NumPy training and the C runtime:

```python
import torch
import torch.nn as nn
from ie_export import export_pytorch_sequential

# Define sequential network
model = nn.Sequential(
    nn.Linear(8, 16),
    nn.ReLU(),
    nn.Linear(16, 10)
)
model.eval()

# Export with automatic activation dynamic range calibration
sample_data = torch.randn(100, 8)
export_pytorch_sequential(model, sample_data, "model.iemod", model_name="my_classifier")
```

### Exporter Features
- Symmetrically quantizes weight matrices to signed 8-bit integers.
- Instruments forward hooks to measure true activation dynamic ranges.
- Formats tensor shapes, quantization parameters, and layer graph nodes.
- Computes and appends an **FNV-1a 32-bit integrity checksum**.
