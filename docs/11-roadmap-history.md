# 11 — Roadmap & History

## 1. Git history (all 21 commits, oldest → newest)

```
42fe16c project scaffold              # repo layout, cmake skeleton
94824cf CPU capability                # cpu_features_t probe (x86 CPUID)
6257771 tensor header definition
cff791d tensor implementation         # tensor.c / GEM-tensor semantics
d08097f Scalar FP32 GEMM Interface    # matmul_fp32 API contract
769c343 Scalar FP32 GEMM Implementation
37a79a9 quantization                  # symmetric + asymmetric quantize
4865182 quantization implementation   # quantize.c, dequantize, error metrics
3a00669 INT8 GEMM Scalar Kernel       # exact-int32, round-away
3f2706c vBlocked GEMM Architecture    # MC/KC/NC tiling design
d18051b Blocked GEMM Implementation & Tuning
392e7d9 threading implementation      # pthread pool + row-band partition
005187b AVX2 INT8 GEMM Architecture   # 8×8 lane plan, memory layout
3deb11f AVX2 Full Implementation & Runtime Dispatch
2735118 Model & Layer Abstraction     # layer_t / model_t lifecycle
80c7926 Inference Engine              # model_infer, per-layer quant
224ca1a Tiny Neural Network Model     # 8-16-16-10 MLP + binary model files
d979bef Comprehensive Benchmark Harness  # benchmark_all/blocked/inference
049f6e0 Inference Benchmarking & Accuracy Report  # RESULTS.md v1
f31afc2 final engineering report
8c716db final integration             # HEAD
```

Ordering note: history is linear and each commit is a single coherent unit —
`quantization` (design) → `quantization implementation` (code), `vBlocked GEMM
Architecture` → `Blocked GEMM Implementation & Tuning`, etc. There was never a
"wrapper" commit; each layer landed with its shipping contract.

## 2. Current state

- **v0.1.0** (`IE_VERSION_MAJOR 0`, `IE_VERSION_MINOR 1`).
- All 12 CTest smoke tests pass; `test_all_correctness` full matrix green at
  HEAD (accuracy 98.7%, mem clean — see [10-results.md](10-results.md)).
- What is deliberately **still missing** at v0.1.0 (none of it is a defect):
  1. **Combined AVX2 + threaded kernel** — today the dispatcher picks
     *either* AVX2 *or* threaded (inference.c dispatch). A kernel fused for
     both is the single biggest GOPS gain available (8–12 GOPS+ target vs
     measured `RESULTS.md` ceiling analysis).
  2. **Hardware-accelerated INT8 FMA** — AVX2 lacks VNNI/dp4a; a `-mavxvnni`
     or `dp4a` path would give the ~1.3× → ~3× over blocked that the SKU
     supports. Guarded exactly like `ie_has_avx2()` today.
  3. **Model file I/O** — `model.h` fully specifies the binary format and the
     FNV-1a trailer; `model.c` can *build* the tiny model programmatically,
     but v1 has no reader from disk. The format is ready for a `model_load()`
     round-trip test.
  4. **Kernel-fused activations** — latency today is dominated by the FP32
     glue (alloc/quantize/bias share > 90% for tiny shapes). A
     requantize + ReLU fused into the blocked kernel's k-sweep would cut the
     per-layer round-trip.

## 3. Next moves (priority order from RESULTS.md)

| Priority | Work | Exit criterion |
|----------|------|----------------|
| 1 | AVX2+threaded fused kernel | > 8–12 GOPS at 512³ ≤ 98% accuracy |
| 2 | `model_load()` + format round-trip | load(tiny.bin) → bit-identical infer |
| 3 | AVX2-VNNI/dp4a path (runtime-guarded) | ≥ 2× AVX2 on AVX-512-capable CI |
| 4 | Fused requant-activation pass | tiny-model latency budget ≥ 50% core |
| 5 | Pthread pool reuse / affinity | ≥ 2× throughput on many-batch (b≥1024) |

`RESULTS.md` A.6 (WSL run) remains the outstanding *measurement* item for the
cells marked `MEAS` in doc 10 §1–§2.

## 4. Design lessons recorded (don't-regress list)

1. **`zero_point == 0` is load-bearing** for the int32 accumulate contract
   (03-numerics-contract.md). Asymmetric quant is implemented but *must never*
   be fed to the blocked/AVX2/threaded kernels — validation rejects it.
2. **Transposed operands kill the blocked kernel.** `-2` is the honest answer
   (04-gemm-kernels.md, `validated_matmul_call()`); don't "fix" it by
   unguarded tile loops.
3. **Uniform activation scales beat widening** — the switch from `1/128→1/16→1/2`
   to uniform `1/128` is what recovered the accuracy budget (09 §4).
4. **Row-band (not work-stealing) is the v1 answer** — deterministic,
   lock-free, and correct for `m < nthreads`; documented in 03/04.
5. **`beta == 0` must not read `C`** — the 125-valgrind-error lesson (10 §4).
6. **Docker `gcc:14` is the validation vehicle** — the repo is not
   toolchain-dependent on the host; `IE_HAVE_THREADED` derives from pthreads
   detection, not from OS (07-build.md).