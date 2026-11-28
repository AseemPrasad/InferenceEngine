# 03 — Numerics Contract & Quantization Invariants

## 1. The Core Numerical Invariant

The signature mathematical guarantee of InferenceEngine is:
> **All INT8 GEMM engines (Scalar, Cache-Blocked, AVX2, ARM NEON, and Threaded) produce bit-identical results on all platforms for the same inputs.**

In standard floating-point engines (FP32/FP16), changing loop tiling or SIMD lane widths reorders additions, producing minor rounding differences ($a + b + c \ne c + b + a$ in float). InferenceEngine avoids this completely by **accumulating entirely in exact 32-bit signed integers**.

---

## 2. Mathematical Overflow Proof ($k \le 132,104$)

Every INT8 matrix multiplication computes dot products of the form:
$$\text{accum} = \sum_{p=0}^{k-1} A[i, p] \times B[p, j]$$

Where:
- $A[i, p] \in [-128, 127]$
- $B[p, j] \in [-128, 127]$

The maximum possible absolute product of two signed 8-bit integers is:
$$\max(|A_p \times B_p|) = 128 \times 127 = 16,256$$

The maximum possible accumulated sum across $k$ terms is:
$$\text{Max Sum} = k \times 16,256$$

For this sum to be guaranteed never to exceed the range of a signed 32-bit integer ($\text{INT32\_MAX} = 2,147,483,647$):
$$k \le \left\lfloor \frac{2,147,483,647}{16,256} \right\rfloor = 132,104$$

**Pre-Flight Guard**:
Every INT8 kernel enforces:
```c
if (k > 132104) return -2;
```
Because overflow is mathematically impossible, integer addition is **strictly associative and commutative**. Tiling into $KC=512$ blocks, unrolling across 256-bit AVX2 vectors, or partitioning across 8 worker threads produces the exact same bit pattern.

---

## 3. Quantization Specifications

### Symmetric Quantization (`QUANT_SYMMETRIC` — Engine Default)
- **Mathematical Formulation**:
  $$\text{scale} = \frac{\max(|\min|, |\max|)}{127.0}$$
  $$\text{zero\_point} = 0$$
  $$q = \text{clamp}\left(\text{round}\left(\frac{x}{\text{scale}}\right), -128, 127\right)$$
  $$x = q \times \text{scale}$$
- **Advantages**:
  Since $\text{zero\_point} = 0$, inner GEMM loops require no per-element offsets:
  $$\sum (A_i - z_A)(B_i - z_B) = \sum A_i B_i$$
  Kernel dequantization is performed once per output element:
  $$\text{out}_{\text{FP32}} = \left(\sum A_i B_i\right) \times \text{scale}_A \times \text{scale}_B$$

### Asymmetric Quantization (`QUANT_ASYMMETRIC`)
- **Mathematical Formulation**:
  $$\text{scale} = \frac{\max - \min}{255.0}$$
  $$\text{zero\_point} = \text{round}(\min + 128 \times \text{scale})$$
  $$q = \text{clamp}\left(\text{round}\left(\frac{x - \text{zero\_point}}{\text{scale}}\right), -128, 127\right)$$

---

## 4. Post-Training Quantization (PTQ) Calibration

When exporting deep neural networks from PyTorch via `python/ie_export.py`, activation dynamic ranges must be calibrated to prevent clipping distortion:
- **Forward-Hook Calibration**:
  The exporter instruments all `nn.Linear` layers with forward hooks and passes a representative sample batch (`sample_input`).
- **Dynamic Scale Resolution**:
  For each layer activation $A$:
  $$\text{scale}_A = \frac{\max(|A|)}{127.0}$$
- **Fallback**:
  If no calibration data is provided, the engine defaults to a safe scale of $1.0 / 128.0$.
