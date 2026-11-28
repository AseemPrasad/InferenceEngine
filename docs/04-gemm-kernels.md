# 04 — GEMM Compute Engines & Vector Acceleration

## 1. Overview of Compute Engines

InferenceEngine implements five General Matrix Multiplication (GEMM) engines executing:
$$C[m \times n] = \alpha (A[m \times k] \times B[k \times n]) + \beta C[m \times n]$$

```
                   ┌────────────────────────────────────────┐
                   │             gemm_dispatch              │
                   └───────────────────┬────────────────────┘
                                       │
        ┌───────────────┬──────────────┼──────────────┬──────────────┐
        ▼               ▼              ▼              ▼              ▼
  ┌───────────┐   ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐
  │   FP32    │   │   INT8    │  │  Blocked  │  │   AVX2    │  │   NEON    │
  │  Scalar   │   │  Scalar   │  │   L1/L2   │  │  256-bit  │  │  128-bit  │
  └───────────┘   └───────────┘  └───────────┘  └───────────┘  └───────────┘
```

---

## 2. The Five GEMM Engines

### 1. Portable Scalar FP32 (`matmul_fp32_scalar`)
- Baseline triple-loop matrix multiplication in IEEE 754 float arithmetic.
- Full support for general $\alpha, \beta$ scaling and arbitrary transpositions (`transposeA`, `transposeB`).
- Serves as the mathematical reference for testing float convergence.

### 2. Portable Scalar INT8 (`matmul_int8_scalar`)
- Reference integer matrix multiplication with 32-bit integer accumulation.
- Supports arbitrary transposition flags.
- Output can be dequantized directly to FP32 or requantized to INT8.

### 3. Cache-Blocked INT8 (`matmul_blocked.c`)
- Tiled loop algorithm parameterized by cache budgets:
  - $MC = 64$ (Row tile)
  - $NC = 64$ (Column tile)
  - $KC = 512$ (Inner dimension tile)
- **Cache Budget Rationale**:
  - $A\text{ tile}: 64 \times 512 \times 1\text{ byte} = 32\text{ KB}$ (Fits L1 Data cache)
  - $B\text{ tile}: 512 \times 64 \times 1\text{ byte} = 32\text{ KB}$ (Fits L1 Data cache)
  - $C_{\text{accum}}: 64 \times 64 \times 4\text{ bytes} = 16\text{ KB}$ (L1 Data cache resident)
  - **Active Working Set**: $\sim 80\text{ KB}$ (Comfortably fits typical 512 KB per-core L2 caches).
- Delivers up to **70x speedup** over naive scalar multiplication on modern CPUs.
- Seamless fallback: if transposed operands are passed, it automatically forwards to `matmul_int8_scalar()`.

### 4. x86-64 AVX2 Vectorized INT8 (`matmul_avx2.c`)
- Hand-tuned 256-bit SIMD vectorization for Intel/AMD x86-64 processors.
- Vectorized along output column chunks using:
  - `_mm256_loadu_si256`: 32-byte vector loads.
  - `_mm256_maddubs_epi16`: Unsigned/signed byte multiply and add into 16-bit intermediate pairs.
  - `_mm256_madd_epi16`: Horizontal 16-bit to 32-bit sign-extended accumulation.
- **Dynamic CPU Gating**: Probes CPUID leaf 7 and OS XSAVE state at runtime. Automatically falls back to the cache-blocked kernel if AVX2 is not supported.

### 5. ARM NEON Vectorized INT8 (`matmul_neon.c`)
- 128-bit vectorization for ARMv8/ARMv9 architectures (Apple Silicon M-series, Raspberry Pi, AWS Graviton, Android/iOS).
- Utilizes hardware dot-product instructions (`vdotq_s32`) on ARMv8.2-A+ silicon (16 byte multiplies per instruction into 4x32-bit accumulators).
- Universal ARMv8 fallback using `vmlal_s8` and `vpadalq_s16`.
- Produces bit-identical results to x86 AVX2.

---

## 3. Multi-Threaded GEMM (`matmul_multithreaded.c`)

- Partitions the row dimension ($M$) into disjoint horizontal bands across up to 8 threads (`GEMM_MAX_THREADS`).
- **Zero-Lock Hot Path**: Each thread computes rows $[M_{\text{start}}, M_{\text{end}})$ writing to disjoint memory addresses in $C$, avoiding cache-line false sharing.
- Utilizes long-lived worker threads waiting on condition variables (`pthread_cond_wait`), eliminating thread creation latency.
