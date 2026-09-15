# 08 — Tools & Benchmarks

This page documents every runnable binary beyond the CTest probes, their
protocols, methodology and what the numbers mean.

## `inference_env` (src/main.c)

Prints an environment report: CPU vendor/model/brand, physical & logical
core counts, L1/L2/L3 sizes, AVX/AVX2/FMA3/os-supports-avx from runtime CPUID,
"AVX2 path usable", whether AVX2 kernels were compiled, and the toolchain
(compiler + C standard + flags + thread backend). Ends with
`Environment ready` (the ctest `env_smoke` regex).

Usage:
```
./build/bin/inference_env
```

## `benchmark_all` (benchmark/benchmark.c)

The main GEMM benchmark. Times every kernel across 4 sizes × thread counts
and prints a comparison table.

- Sizes: 64³, 128³, 256³, 512³.
- Kernels: `Scalar` (int8 scalar), `Blocked`, `AVX2`, `Threaded` (blocked,
  threads {1,2,4,8}; present only with pthreads). Single-threaded kernels are
  measured at 1T only.
- Protocol per (size, kernel, thread count):
  1. Tensors filled once with a **deterministic xorshift32 PRNG**; int8 values
     `[-64, 63]`, `scaleA = scaleB = 0.01` (product ~1e-4 ⇒ no FP32 denormals
     after dequant).
  2. CPU warm-up (1000-iteration dummy loop) + `WARMUP` uninstrumented kernel
     calls.
  3. `runs` **individually timed** calls via `ie_now_ns()` (monotonic).
  4. Report the **median** (robust vs scheduler preemption / turbo spikes).
  5. `GOPS = 2·m·n·k / median_seconds / 1e9`; speedup vs the scalar-1T
     median.
- Before timing, sanity-check every kernel equals the scalar result.
- Pins the timing thread to a physical core (best effort; `IE_BENCH_PIN_CORE`
  overrides); prints an SMT warning when `logical > physical`.

Usage:
```
./build/bin/benchmark_all [runs(1..64)] [warmup(0..64)] [threads(1..8)]
./build/bin/benchmark_all 10 5 8
```

Expected envelopes (documented in the source for a modern desktop x86 at
256³, pinned, performance governor):

| Kernel | GOPS (DOC) | Speedup vs scalar |
|--------|------------|-------------------|
| Scalar (1T) | 0.10–0.20 | baseline |
| Blocked (1T) | 0.30–0.50 | 2–3x |
| Threaded blocked (8T) | ~3.5 | 20–35x scalar |
| AVX2+threaded (8T) | 8–12 | 80–120x (**future target; not in v1**) |

> v1 has **no combined AVX2+threaded kernel** — AVX2 is single-threaded, the
> threaded row is the blocked kernel. The last row is the documented Phase-9+
> target, not a v1 measurement.

```
./build/bin/benchmark_all 10 5 8        # full table (minutes at 512³ scalar)
```

## `benchmark_blocked` (benchmark/benchmark_blocked.c)

Scalar vs cache-blocked INT8 GEMM **crossover study** — the trusted way to see
where blocking starts to pay off, instead of asserting one speedup.

- Sizes 64/128/256/512; `WARMUP=5` uninstrumented calls (FP32 outputs checked
  bit-identical on the last warm-up), `REPS=10` timed calls, median.
- Prints GOPS for both kernels and `speedup = blocked_GOPS / scalar_GOPS` for
  each size.
- Deterministic PRNG (xorshift32, same family as the other benches).

Expected: at 64×64 the scratch + memcpy preload overhead usually lets scalar
win (speedup < 1); from ~256×256 the blocked kernel leads ~2–4x.

```
./build/bin/benchmark_blocked
perf stat -e L1-dcache-load-misses,L1-dcache-store-misses,cache-misses \
          -r 5 ./build/bin/benchmark_blocked
```

## `inference_benchmark` (benchmark/benchmark_inference.c)

End-to-end tiny-model benchmark: accuracy + latency + memory.

**Section 1 — Accuracy (INT8 vs FP32 reference)**
- Loads `tiny_model.c`, runs a batch of single-sample inferences through
  `model_infer()`.
- Reference = same topology in pure FP32 via `matmul_fp32_scalar()`: weights
  dequantized once with `qW.scale`, FP32 accumulation, FP32 bias/ReLU.
- Metrics: MAE, MSE, max abs error, **relative error
  `MAE / mean(|ref|) * 100`**, outliers (`|ref-i8| > 5%*(|ref|+1e-6)`),
  verdict `< 5%` inside tolerance.
- Deterministic inputs bounded to `[-0.9, 0.9]` (no int8 clamp ever logged).

**Section 2 — Latency / Throughput (threads 1/2/4/8)**
- `WARMUP_INFERS=5` uninstrumented calls per thread count, then a timed batch.
- Reports total ms, mean latency ms/inference, inferences/sec, speedup vs 1T.
- The tiny model is `m == 1`, so threading reads ~1.00x by construction
  (§1.5 in RESULTS.md): the single row is one band.
- v1 re-allocates the per-layer FP32 activation cache every `model_infer()` —
  allocation cost is a real, measured part of per-inference latency.

**Section 3 — Memory (analytical)**
- Per-layer footprint table (weights/bias bytes, cached activation bytes, peak
  transient) + totals. Authoritative peak-RSS via valgrind massif (recipe
  printed by the program).

**Exit codes**: 0 success (an "exceeded tolerance" verdict is still a valid
measurement), 2 usage error, 1 cannot-run.

```
./build/bin/inference_benchmark [batch(1..100000)]
./build/bin/inference_benchmark 100
./build/bin/inference_benchmark 1000   # thicker accuracy stats
```

## Determinism principle

Everything reproducible: weights, biases and PRNGs are seeded; same
seed+input ⇒ bit-identical reruns. That determinism is what makes the
Phase-9 determinism gate possible (see [09-testing-validation.md](
09-testing-validation.md)).

## Methodology constraints (before trusting numbers)

- **Idle machine.** Stop background load.
- **Performance governor** on Linux: `cpupower frequency-set -g performance`.
- **BIOS-level SMT-off** for physical-core throughput; the harness warns when
  SMT is active.
- The harness pins only the *timing* thread — pool workers are not pinned
  (v1 thread_pool has no affinity API).
- Report the environment (`inference_env`) alongside any numbers.

See [10-results.md](10-results.md) for which GOPS/latency cells have actually
been measured vs which are documented design envelopes.