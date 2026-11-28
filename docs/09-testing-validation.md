# 09 — Testing, Verification & Quality Assurance

## 1. Testing Philosophy

InferenceEngine enforces a **zero-tolerance testing contract**:
1. **Bit-Identical Correctness**: All INT8 kernels must yield bit-identical tensors to the scalar reference (`memcmp` bit checks, not epsilon tolerances).
2. **Deterministic Roundtrips**: Models saved to binary format must reload with bit-identical weights, biases, and inference results.
3. **Zero Heap Leaks in Real-Time Paths**: `model_infer_workspace()` must execute with zero calls to `malloc()` or `free()`.

---

## 2. Test Harness Structure (`tests/`)

```
tests/
├── test_all_correctness.c             # Comprehensive regression & correctness gate
├── test_serialization_and_workspace.c # Binary persistence & zero-alloc validation
├── test_tensor.c                      # Tensor creation, strides, and memory checks
├── test_quantization.c                # Quantize/dequantize error metrics & clamping
├── test_matmul_fp32.c                 # FP32 scalar accuracy against FP64 reference
├── test_matmul_int8_scalar.c          # Scalar INT8 edge cases and k-bound checks
├── test_matmul_blocked.c              # Cache-blocked bit-identical verification
├── test_matmul_avx2.c                 # AVX2 SIMD bit-identical verification
├── test_matmul_threaded.c             # Multi-threaded row-band equivalence
├── test_cpu_features.c                # CPUID and platform topology probes
└── test_inference.c                   # End-to-end model inference accuracy test
```

---

## 3. Fast Validation Gate (`test_all_correctness.c`)

The primary integration gate used in automated verification:
```bash
./build/bin/test_all_correctness
```

### Verified Checks
- **FP32 vs FP64 Reference**: Validates error is within $10^{-6}$ numerical tolerance.
- **INT8 Quantization Error**: Confirms error against FP32 reference is $<1.0\%$.
- **Bit-Identical Kernel Equivalence**:
  - $64 \times 64 \times 64$ exact tiles: Scalar == Blocked == AVX2 == NEON (`memcmp == 0`).
  - $132 \times 132 \times 520$ remainder tiles: Scalar == Blocked == AVX2 == NEON (`memcmp == 0`).
  - $256 \times 256 \times 256$ large matrices: Bit-identical verification.
- **Inference Model Accuracy**: Evaluates the 8-16-16-10 MLP over 20 deterministic inputs; asserts accuracy $\ge 95\%$ (currently measuring **98.7%**).
- **Zero-Allocation Workspace Mode**: Asserts bit-identical equivalence to standard inference.
- **Binary Format Roundtrip**: Serializes `.iemod`, verifies FNV-1a checksum, reloads, and asserts identical outputs.

---

## 4. Memory Safety & Sanitizer Matrix

The codebase is built and tested against:
- **AddressSanitizer (ASan)**: `-fsanitize=address`
- **UndefinedBehaviorSanitizer (UBSan)**: `-fsanitize=undefined`
- **ThreadSanitizer (TSan)**: `-fsanitize=thread`
- **Valgrind**: `--leak-check=full --error-exitcode=1`
