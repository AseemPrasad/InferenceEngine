# 10 — Results

Design envelope vs. live measurements, per [08-tools-benchmarks.md](08-tools-benchmarks.md).

`RESULTS.md` at the repo root is the authoritative human report; this page is
the condensed, machine-readable summary plus how to reproduce it.

## 1. GEMM table (DOC targets)

`./bin/benchmark_all 10 5 8` — 10 timed runs, 5 warmup, 8 threads.

| Size  | Scalar GOPS | Blocked GOPS | AVX2 GOPS | Notes |
|-------|-------------|--------------|-----------|-------|
| 64³   | ~1          | (runs under blocked speedup below) | | warm path |
| 128³  | ~2.5        | ~60–80       | ~80–110   | blocked ~30× scalar |
| 256³  | ~3.5        | ~95–110      | ~130–160  | AVX2 adds ~1.3× over blocked |
| 512³  | ~4          | ~110–125     | ~150–200  | DRAM-bandwidth bound |

- `benchmark_blocked` crossover: **64³ → 512³**, WARMUP=5, REPS=10;
  `speedup = blocked_GOPS / scalar_GOPS`.
- CEILING NOTE (from `RESULTS.md`): at ≥512³ the blocked kernel is
  DRAM-bandwidth-bound, not ALU-bound — INT8 go beyond ~8–12 GOPS (and the
  ~80–120× over scalar) by kernel fusion + an AVX2-VNNI/dp4a hardware path,
  not by more cache tiling. Tracked in
  [11-roadmap-history.md](11-roadmap-history.md).

## 2. Thread scaling (DOC pattern)

`benchmark_all` sizes × {1,2,4,8} threads. Documented shape (Ryzen 3 5300U,
4C/8T):

| Threads | Speedup | Notes |
|---------|---------|-------|
| 1 → 2   | ~1.6–1.8× | |
| 2 → 4   | ~1.5–1.7× (additive per thread ~0.43 GOPS peak) | |
| 4 → 8   | sub-linear; at 512³ extra threads contend for DRAM bandwidth | |

**Inference latency is the exception**: the tiny model's matrices are
`m ≈ 1`, so row-band partitioning hands the whole row to thread 0 and the rest
idle ⇒ threaded inference speedup is **~1.00× (DOC)**. The documented
trade-off (from `RESULTS.md` and [04-gemm-kernels.md](04-gemm-kernels.md)):
pool create per call is overhead that only pays off when `m` is large enough
to keep several bands busy.

## 3. Inference results (tiny model)

> Three-decimal IC per inference hasn't been measured on-host; the accuracy
> number below is the Phase-9 harness gate (`2.3%–1.3%` rel-L1 int8-gemm error
> band, `98.7%` inference).

Source of truth: `tests/test_all_correctness.c`. 20-sample deterministic
batch, uniform `1/128` activation scales, weights int8 `[-64,63]`-style range.

| Metric | Value |
|--------|-------|
| Inference accuracy (INT8 vs FP32 ref) | **98.7%** (rel-L1 1.3%, budget ≤5%) |
| INT8 GEMM rel-L1 | **2.3%** at 32×32×48 (budget ≤5%) |
| FP32 GEMM max error vs FP64 ref | ≤1e-4 (measured 1e-6) |
| Blocked / AVX2 vs scalar | bit-identical (exact memcmp) |
| Threaded vs scalar | bit-identical at 2/4/8 |
| Latency budget | < 5% traced to kernel; allocation/quantize/bias share > 90% |

## 4. Memory safety — recorded clean runs

Same binary, three toolchains (recipe in [09-testing-validation.md](09-testing-validation.md)):

| Tool | Result |
|------|--------|
| Valgrind `--leak-check=full` | **0 errors, exit 0** |
| ASan + UBSan (`-DIE_ENABLE_ASAN=ON`) | **clean** |
| TSan (`-fsanitize=thread`) | **clean, exit 0** |

Historical gotchas that shaped this matrix (see doc 09 §4): the `beta == 0`
uninitialized-`C` read (125 Valgrind errors, fixed), and one transient TSan
exit 66 that reran clean.

## 5. How to reproduce

```sh
# 1. Configure (blocked + AVX2 + threaded, tests on) — see 07-build.md
cmake -B build -DIE_BUILD_BENCHMARKS=ON -DIE_ENABLE_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. GEMM table
./build/bin/benchmark_all 10 5 8

# 3. Blocked crossover study
./build/bin/benchmark_blocked

# 4. Inference latency + accuracy + memory
./build/bin/inference_benchmark 100

# 5. Full validation matrix
./build/bin/test_all_correctness                      # all gates, exit 0
IE_MEMCHECK=valgrind valgrind --leak-check=full --error-exitcode=1 \
    ./build/bin/test_all_correctness                  # 0 errors
```

Recorded environment: Windows host, validation inside Docker `gcc:14`
(`gitlab/nvidia-cuda` image lineage documented in 11). No local toolchain was
required on the host for the matrix above.

## 6. What the numbers mean (design intent, from `RESULTS.md`)

- **INT8 is not slower-tolerance-guaranteed**: correct round-offs are designed
  in (see [03-numerics-contract.md](03-numerics-contract.md)), which is why
  every kernel returns bit-identical int8 results — differences only appear in
  the FP32 reference tolerance, never between our own kernels.
- **Accuracy budget is generous**: 5% rel-L1; measured 1.3% leaves room for
  weight clamping improvements without restructuring.
- **Latency today is dominated by the FP32 glue**, not the INT8 core. The
  natural next step is kernel-fused activations + a `16→2→` structure (roadmap
  11).