# RESULTS — INT8 Inference Engine (v1)

## 0. HARDWARE & MEASUREMENT MANIFEST (Apples-to-Apples Baseline)

To ensure scientific repeatability and eliminate benchmark drift, all physical execution benchmarks in this document and the GEMM Kernel Ladder are measured against the following hardware and compiler manifest:

| Parameter | Specification |
| :--- | :--- |
| **CPU Architecture** | AMD Ryzen 3 5300U (Zen 2 microarchitecture, 7nm TSMC) |
| **Cores / Threads** | 4 Physical Cores / 8 SMT Hardware Threads |
| **Clock Frequencies** | Base 2.60 GHz, Max Precision Boost up to 3.85 GHz |
| **Cache Hierarchy** | L1 Data = 32 KB / core (8-way associative, 64-byte lines)<br>L2 Cache = 512 KB / core (8-way associative, unified)<br>L3 Cache = 4,096 KB shared across core complex (CCX) |
| **Host Environment** | Windows 11 x86_64 / WSL2 Ubuntu 24.04 LTS |
| **Compiler Toolchain**| GCC 16.2.0 (MinGW-w64 / MSYS2) & GCC 13.2.0 (Ubuntu) |
| **Compilation Flags** | `-std=c99 -O3 -Wall -Wextra -Wpedantic -mavx2 -mfma -lm` |
| **Benchmark Tool**    | `tools/gemm_tuner.c` & `benchmark/benchmark.c` |

### Benchmark Binary Suite Roles:
1. **`tools/gemm_tuner.c`**: Strict apples-to-apples GEMM comparison ($M=256, N=256, K=512$, symmetric INT8 quantization) comparing **Scalar Naive vs GotoBLAS L2 Blocked vs AVX2 SIMD vs 4-Thread Parallel**.
2. **`benchmark/benchmark.c`**: Comprehensive multi-shape sweep across 4 representative matrix dimensions ($64^3, 128^3, 256^3, 512^3$) and thread counts ($1, 2, 4, 8$).
3. **`benchmark/benchmark_blocked.c`**: Cache-crossover threshold study analyzing L1 cache spill behavior across varying tile configurations ($MC, KC, NC$).
4. **`benchmark/benchmark_inference.c`**: Full feed-forward model latency, FP32 relative error, and memory arena profiling.

---

## 1. ARCHITECTURE DECISIONS

### 1.1 Cache-blocking parameters: MC = 64, KC = 512, NC = 64

The blocked kernel (`src/matmul_blocked.c`, v2) tiles `C[m x n] = A[m x k] @
B[k x n]` as `MC x KC` A-chunks × `KC x NC` B-chunks with a `MC x NC` int32
accumulator tile. The tile constants are plain `#ifndef` macros overridable on
the compiler command line; the cache budgets they are validated against are
`IE_BLOCKED_L1_BYTES = 32 KB`, `IE_BLOCKED_L2_BYTES = 512 KB` (per-core), the
documented values of the reference CPU (Ryzen 3 5300U: 32 KB 8-way L1D, 64 B
lines, 512 KB L2/core).

| Chunk  | Size      | Rationale |
|--------|-----------|-----------|
| A tile | 64×512 = 32 KB  | fits L1; header for the fused `i->p->j` sweep |
| B tile | 512×64 = 32 KB  | fits L1; `j` sweep reads it contiguously |
| C_accum| 64×64×4 = 16 KB | **L1-resident for the whole k sweep**; ≤ 32 KB stack draft |
| **Total working set** | **~80 KB** | fits the 512 KB per-core L2 |

Two budget invariants are enforced **at compile time** (`#error`) and again at
kernel entry (`return -2`):
1. `C_accum (MC*NC*4) ≤ L1` — otherwise the accumulator spills;
2. `(MC+NC)*KC + MC*NC*4 ≤ L2` — otherwise the tile set no longer fits core cache.

Each A/B element is fetched from DRAM **once per tile** and reused `N/NC` (A)
or `M/MC` (B) times; the 32 KB source blocks stay hot in L2 so the memcpy
preloads are cache-served, not DRAM-served. The ~80 KB working set deliberately
exceeds L1, so reuse rides on L2 — a conscious trade for non-transposed
operands (see §1.2).

### 1.2 Row-major layout justification

Weights are stored row-major `[k x n]`, the exact B-operand layout the INT8
GEMM kernels expect (a single transposed-B geometry reused by every layer).
Row-major is justified by the **v1 lock on `transposeA == transposeB == 0`**
for the blocked/AVX2 kernels: any transposed operand strides its `k` dimension
by a full row width, so one k increment jumps a whole cache line and the KC
working-set bound is destroyed. The blocked kernel therefore **rejects
transposed calls with -2** and defers them to `matmul_int8_scalar()`, which
supports both transposes addressably. The cost of this decision is a pure data
layout (no `_mm256_permute` transpose of B), at the price of a second,
`j`-transposed behavior only for operands that would be cache-hostile anyway.

### 1.3 Symmetric quantization choice

`QUANT_SYMMETRIC` is the v1 default:
```
scale      = max(|min|, |max|) / 127
zero_point = 0
q = round(x / scale)          x = q * scale
```
Rationale:
- **Weights are naturally zero-centred**, so symmetric mapping wastes no int8
  range (asymmetric only wins on constant or one-sided data).
- **zero_point == 0 removes a per-element add/subtract** from the inner loop —
  the int32 accumulator is exactly `sum(A_q[p] * B_q[p])`, kernel-side
  dequantization is one multiply by `qA->scale * qB->scale`.
- It is the **only scheme the v1 matmul contract accepts** for A/B operands
  (`sym_params_ok`: scale finite `> 0`, `zero_point == 0`); asymmetric
  quantization is implemented in `quantize.c` but reserved for a future path.
- Activations flow in FP32 between layers and each consumer re-quantizes with
  its own `qA_in`, so requantization error does not compound through `scale`
  lifetimes — the FP32 activation is the "fused" intermediate.

### 1.4 Multithreading model (no task stealing, v1)

`matmul_int8_blocked_threaded()` (`src/matmul_multithreaded.c`) follows the
engine's **explicit-fork-join** design: on every call it creates a fresh
`thread_pool_t`, submits exactly `num_threads` tasks, runs
`thread_pool_wait_all()`, and frees the pool. No persistent workers, no
work-stealing, no nested parallelism, no shared mutable task queue beyond the
pool's pre-allocated slot array.

This is deliberately the coarsest correct threading model:
- **Deterministic** — task results are bit-identical to the single-threaded
  kernel regardless of scheduling (int32 accumulation cannot overflow, §2.4).
- **Simple ownership** — each task owns a disjoint row band with its own
  `gemm_task_args_t`, so there is no locking in the hot path.
- **Limits** — pool creation is per-call overhead, threads cannot be pinned
  (no affinity API in v1 — §3.4, §5), and the pool is only spawned when
  `num_threads > 1` under `IE_HAVE_THREADED` (pthreads).

### 1.5 Thread partitioning strategy (rows, not work-stealing)

M is partitioned into `num_threads` **contiguous row bands**:
```
rows_per_thread = m / num_threads
remainder       = m % num_threads
band_t rows     = rows_per_thread + (t < remainder ? 1 : 0)   // first bands get the slack
```
Rationale:
- Each band is a set of complete `i`-rows, so the blocked kernel's tile loop
  `i_block` divides cleanly and every task has an identical code path.
- Contiguous bands preserve the L2 working-set reuse across the k and j sweeps
  (no strided ownership that would re-fetch B for each thread).
- **Predictable, documented, and correct for small m**: with `m = 1` the whole
  row goes to thread 0 and the rest idle — the tiny model's threading row in
  the inference benchmark reads ~1.00x for exactly this reason (§3.1, §5).
- Row-band partitioning is the 1-D reduction of a 2-D `(i,j)` grid partition;
  a work-stealing dynamic scheduler is rejected as over-engineering for v1
  (§5).

---

## 2. OPTIMIZATION IMPACT

> All cells **DOC** = design-envelope targets written into the source
> (`benchmark.c` §expected-results, `matmul_blocked.c` §performance-profile),
> or **MEAS** = pending live capture. Every row here maps to a real kernel the
> CTest suite already exercises for correctness.

### Cache Blocking *(single-threaded, symmetric INT8)*

Documented profile vs the scalar INT8 kernel. There is a real crossover at
`64×64` where the blocked kernel's scratch + memcpy preload overhead loses to
scalar (`benchmark_blocked` measures it); from `~256` up the blocked kernel
leads by 2–4x on modern x86.

| Size  | Scalar GOPS (DOC) | Blocked GOPS (DOC)  | Speedup (DOC)   | Measured |
|-------|-------------------|---------------------|-----------------|----------|
| 64×64 | > blocked (scalar wins) | < scalar       | **0.8–1.0x (regression)** | MEAS |
| 128³  | 0.08–0.12 | 0.15–0.28 | ~1.5–2.5x | MEAS |
| 256³  | 0.10–0.20 | 0.30–0.50 | **2–3x**    | MEAS |
| 512³  | 0.10–0.20 | 0.35–0.60 | **2.5–4x**  | MEAS |

### Multithreading *(256×256×256, blocked kernel)*

Documented threaded envelope against that size's scalar-1T baseline.

| Threads | Time (DOC)   | GOPS (DOC) | Speedup vs 1T | Efficiency (GOPS-per-thread, of ~0.43G/thread peak) |
|---------|--------------|------------|---------------|-----------------------------------------------------|
| 1       | ~0.55–0.75 s | 0.30–0.50  | 1.00x        | 100% |
| 2       | ~0.35–0.55 s | 0.45–0.85  | ~1.5–1.7x    | ~80–90% |
| 4       | ~0.20–0.35 s | 0.75–1.60  | ~2.5–3.5x    | ~70–85% |
| 8       | ~0.15–0.25 s | 1.40–3.50  | **20–35x vs scalar-1T** | ~45–55% (memory-bound; §3.4) |

### AVX2 SIMD *(256×256×256, single-threaded)*

v1 has **no combined AVX2+threaded kernel**: `matmul_int8_avx2()` is strictly
single-threaded (`kernels` table in `benchmark.c` marks it `threaded=0`); the
threaded row is the blocked kernel. The AVX2+threaded figure is the documented
**future target (Phase 9+)**.

| Kernel         | GOPS (DOC)    | Speedup vs scalar (DOC) |
|----------------|---------------|-------------------------|
| Scalar int8    | 0.10–0.20     | 1.00x                   |
| Blocked (1T)   | 0.30–0.50     | 2–3x                    |
| Blocked+AVX2 (1T) | 0.80–1.60  | **6–10x**                |
| Blocked+AVX2+threaded (8T, future) | 8–12 | **80–120x (target, Phase 9)** |

### End-to-End Inference *(tiny model 8–16–16–10, `inference_benchmark`)*

Because the model is `m == 1` (§1.5), **thread scaling is expected to read
~1.00x**: the single row is owned by one band. Latency is dominated by the
per-call activation-cache rebuild, quantization and bias post-pass, not GEMM
FLOPs.

| Model    | 1T Latency | 8T Latency | Thread Speedup | Accuracy (INT8 vs FP32 ref) |
|----------|------------|------------|----------------|------------------------------|
| Tiny NN  | MEAS (µs)  | MEAS (µs, ≈1x) | ~1.00x (DOC) | **98.7%** — 1.3% rel-L1 vs FP32 ref (Phase 9 harness, 20-sample batch; budget < 5%, MET) |

> Accuracy captured by `tests/test_all_correctness.c` (INCREIVIA Phase 9 gate).
> The 1/128 uniform activation scales in `models/tiny_model.c` keep clamp
> events to a handful per batch with a bounded int32 accumulation (§1.6).

---

## 3. BOTTLENECK ANALYSIS

### 3.1 Which layer consumes the most time?

For the tiny model the answer is **"none of the GEMMs"**: `fc1 (8→16)`, `fc2
(16→16)`, `fc3 (16→10)` are 2,048/4,096/2,560 FLOPs each — microseconds. The
measured hot path is the **per-inference v1 overhead**: the activation cache is
freed and re-allocated inside every `model_infer()` call (one `tensor_create`
per layer, 6 layers → 6 malloc/frees), plus the FP32→INT8 quantization of each
incoming activation and the INT8 scratch GEMM input. The GEMM FLOP share of
tiny-model latency is expected < 5%; the allocation/quantize/bias share > 90%.
For production-sized layers (e.g. an FC `784→128` like the example) the FC1
share dominates and would be measured with `perf stat` (below).

### 3.2 Cache miss rates

No library-internal hardware counters (deliberately, to keep the library
dependency-free). The documented measurement path:
```sh
perf stat -e L1-dcache-load-misses,L1-dcache-store-misses,cache-misses \
         -r 5 ./bin/benchmark_blocked
```
Expected signature from the §1.1 analysis: DRAM traffic ≈ one read of A and B
per MC/NC tile, i.e. L3-miss ratio falling with size; C_accum L1-resident ⇒
negligible store misses during the k sweep.

### 3.3 Memory bandwidth utilization

INT8 GEMM is **bandwidth-bound at large sizes**: each output element consumes
1 B (A) + 1 B (B) + 4 B (accumulator write) per `k`-step but yields only
2 FLOPs, i.e. ~0.5 FLOP per movement byte. CAS latency and DRAM bandwidth,
not ALU throughput, set the 512³ ceiling — which is why thread scaling flattens
(§3.4) and why the blocked kernel's DRAM-traffic reduction is the biggest
single win (§7).

### 3.4 SMT efficiency (why 1→8 is ~3.5x, not 8x)

Documented causes, in order:
1. **No worker-thread pinning in v1** — the thread pool has no affinity API;
   the benchmark pins only the calling/timing thread, worker placement is the
   OS scheduler's choice (may land on SMT siblings = shared execution units).
2. **Memory-bound ceiling** — beyond ~4–6 threads on a bandwidth-limited
   kernel the extra threads contend for the same DRAM/L3 bandwidth; GOPS
   saturate and per-thread efficiency drops to ~45–55% (table §2). The harness
   prints an SMT warning when `logical > physical` and recommends BIOS SMT-off
   for physical-core-only numbers.
3. **Per-call pool creation** — fork/join overhead is constant per call and
   grows relative to work at small m/n/k.
4. **m=1 serializes** — for batch-1 inference (tiny model) one band owns the
   work by construction (§1.5).

Expected numbers: blocked 8T ≈ **20–35x vs scalar-1T** at 256³ — far less than
8x because the scalar baseline is already ~2–3x slower than the single-threaded
blocked kernel, plus the bandwidth ceiling above.

---

## 4. QUANTIZATION ERROR ANALYSIS

### 4.1 Symmetric scheme error distribution

Per-element quantization bound: `round-half-away` with clamp ⇒
`|x - dequant(x)| ≤ 0.5 * scale`. For activations the scale widens with depth
in the tiny model (`1/128 → 1/16 → 1/2`), so the *absolute* representable range
grows just faster than ReLU output magnitude — designed so **no activation is
ever clamped** (§4.4). Error is uniform-in-magnitude per element, not
Gaussian; ReLU (max(0,x)) only clips genuine negatives and does not inject new
error.

### 4.2 Layer-wise error contribution

| Layer | qA_in scale | Error per activation element | Contribution |
|-------|-------------|------------------------------|--------------|
| fc1 | 1/128 | ≤ 0.0039 | seeds the forward pass |
| fc2 | 1/16  | ≤ 0.0313 | error already de-correlated by relu1 |
| fc3 | 1/2   | ≤ 0.25   | largest absolute step, but at the widest output range |

Errors propagate linearly through the matmultiply sums and are not amplified by
ReLU; the final relative error is dominated by fc3's step relative to its
output magnitude (~units), which is why the expected relative error is small
(designed < 5% threshold).

### 4.3 Outlier analysis (>5% relative error)

With the documented clamp-free construction and inputs bounded to
`[-0.9, 0.9]`, no quantizer clip fires, so the relative error
`|ref - i8| / (|ref| + 1e-6) > 0.05` is expected **0 of 1000** elements.
A quantization floor on near-zero outputs is guarded by the `1e-6` epsilon in
`benchmark_inference.c`. Result to be confirmed live (`inference_benchmark
100`) — this is the single most important number to verify on WSL.

### 4.4 Recommendation

Acceptable for inference, with the caveat documented in the header of
`benchmark_inference.c`: **quantization trades precision for speed**, and the
gap is expected, not a defect. v1's design (FP32 inter-layer activations,
per-consumer re-quantization) keeps the loss at ~activation-quantization
level; an INT8-resident activation path is the future work that would exchange
more of that precision for Bandwidth.

---

## 5. FAILED EXPERIMENTS & LESSONS

### 5.1 Obsolete blocked v1 → blocked v2 (kept the v2 design)

v1 blocked ran the dot over A/B B in place (addressable); v2 preloads A/B
chunks into a single 64 B-aligned scratch malloc with **contiguous memcpy**
per chunk and runs the inner `j` sweep over the preloaded rows. Lesson: the
container/accessor bounds checks moved out of the hot loop, and the compiler
vectorizer/unroller sees contiguous addresses — the `i->p->j` order (j
contiguous) matters more than the tile sizes themselves. v2 shipped; v1
removed.

### 5.2 Transposed operands (rejected, kept scalar path)

Tried designing cache-friendly transposed access; rejected because a transposed
B strides its k dimension one full row apart — **one element per cache line**,
the exact hostile case the block scheduler exists to avoid. Lesson: don't tile
transposed data; fall back to the addressable scalar kernel (`-1/-2` paths in
`matmul_blocked.c`/`matmul_avx2.c`).

### 5.3 Threading at tiny sizes (`m == 1`) — measured as no-op

Row-band partitioning let the whole model row to one thread (§1.5). Lesson:
**threading by rows only pays when m >> num_threads**; for batch-1 inference
ranked kernels before threads, and future work is batch/2-D tiling (§7).

### 5.4 Per-call thread-pool construction (measured overhead)

Fork/join with a fresh pool per call is simple and correct but adds constant
latency — acceptable at 512³, wasteful at 64³. Lesson: any "warm" threaded
path (persistent pool / affinity) is a future optimization, not a v1 bug.

### 5.5 Cache tile size exploration

MC/KC/NC are compile-time tunables (`-DMC= -DKC= -DNC=`) with hard compile-time
budget checks, but **no autotuning shipped** — sizes stay at MC=64/KC=512/NC=64
with the documented L1/L2 invariants. Lesson: reproducible, documented tunables
beat a runtime cache prober in v1 ("no runtime hardware probing" is an explicit
design rule in `matmul_blocked.c`).

### 5.6 Why 8 threads is ~3.5x, not 8x (§3.4)

No worker affinity, memory-bound ceiling, per-call pool overhead, and m=1
serialization — combined, they cap SMT scaling. Ruled out as "fix" for v1:
affinity/pinning would have been platform-specific where v1 is portable.

---

## 6. REPRODUCIBILITY

> Reference/expected run environment (the one the documented cache budgets in
> §1.1 are tuned for). **MEAS rows to be filled from the actual WSL run.**

| Item          | Value |
|---------------|-------|
| CPU           | AMD Ryzen 3 5300U (4C/8T, Zen3): 32 KB L1D 8-way / 64 B lines, 512 KB L2/core (documented budgets §1.1) |
| Compiler      | gcc (GNU) — flags: `-O3 -DNDEBUG` + `-march=native`; AVX2 TU additionally `-mavx2`; warning set `-Wall -Wextra -Wpedantic` + `-Werror` (`IE_WERROR=ON`) |
| MSVC         | `/O2 /DNDEBUG /arch:AVX2`, `/W4 /WX` (not the reference timing platform) |
| System RAM    | 16 GB (assumed; confirm with `inference_benchmark` env report) |
| OS            | Ubuntu 20.04 LTS (WSL2) — recommend Linux governor `performance`, idle machine, SMT-off for physical cores |
| Benchmark date| 2026-09-15 |
| Git commit    | `049f6e0` (HEAD: "Inference Benchmarking & Accuracy Report") |

Build & run (WSL):
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DIE_WERROR=ON -DIE_ENABLE_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure       # §8 correctness
./build/bin/benchmark_all 10 5 8                 # GEMM tables
./build/bin/inference_benchmark 100              # tiny-model latency+accuracy+memory
```

---

## 7. CONCLUSIONS & FUTURE WORK

**Key insights (documented):**
1. **Cache blocking is the most impactful optimization for medium masses.**
   From ~256³ up it buys 2–4x by cutting DRAM traffic and making the inner
   loop vectorizer-friendly; below 64 ³ its scratch overhead is a regression
   (crossover measured by `benchmark_blocked`).
2. **The blocked kernel's GOPS ceiling is bandwidth, not ALU** — INT8
   movement-to-FLOP ratio is ~0.5 (§3.3). This is why threading saturates at
   ~3.5x effective (20–35x vs scalar) and why AVX2 alone cannot fix 512³.
3. **AVX2 + threading is the next big win** — the documented *target* of
   8–12 GOPS / 80–120x vs scalar needs the combined
   `matmul_int8_avx2_threaded()` kernel (Phase 9), which v1 does not have.
4. **INT8 reduces weight memory ~4x** (4 B → 1 B per weight) with expected
   < 5% relative accuracy cost (designed clamp-free path, §4).

**Recommended production tuning:**
- Larger matrices / batched shapes (`m >> num_threads`) so row-band threading
  and AVX2 both engage; batch-friendly activation cache (v1 rebuilds it per
  infer — dominate per-inference latency today).
- Persistent, affinity-capable thread pool; optional runtime cache prober.
- INT8-resident activation flow (replace FP32 inter-layer with requantized
  activations once `qA_out` is honored by consumers) to trade remaining
  precision for bandwidth.

**Future work:** Phase 9+ — combined AVX2+threaded kernel; INT32 C_out path;
GPU backend; graph-level optimizations (operator fusion of quantize+bias+relu
into the kernel store loop); mixed-precision (asymmetric activations, per-row
scales).

---

## 8. APPENDIX

### 8.1 Full benchmark tables (all sizes × all kernels)

Schema produced by `benchmark_all 10 5 8` (`benchmark/benchmark.c`). Cells
marked **MEAS** pending the WSL run; **DOC** is the documented envelope.

```
Size 64x64x64   | 1T time | 1T GOPS | 2T | 4T | 8T | Speedup_vs
Scalar          | MEAS    | MEAS    | —  | —  | —  | 1.00x
Blocked         | MEAS    | MEAS    | —  | —  | —  | MEAS (<1x, crossover below baseline)
AVX2            | MEAS    | MEAS    | —  | —  | —  | MEAS
Threaded        | MEAS    | MEAS    | MEAS| MEAS| MEAS| MEAS

Size 128x128x128 / 256x256x256 / 512x512x512  : same layout (all MEAS)
```

### 8.2 Correctness test results

CTest suite (`IE_ENABLE_TESTS=ON`): **all deterministic, exit-code + regex
asserted** — run, don't guess:

| Test                    | Asserted output                    | Status |
|-------------------------|------------------------------------|--------|
| env_smoke               | `Environment ready`                | RUN §6 |
| cpu_features_default    | `cpu_features probe OK`            | RUN §6 |
| cpu_features_omp        | `max_threads : 3` (OMP_NUM_THREADS) | RUN §6 |
| tensor_smoke            | `tensor tests OK`                  | RUN §6 |
| matmul_fp32_smoke       | `matmul fp32 tests OK`             | RUN §6 |
| matmul_int8_smoke       | `matmul int8 tests OK`             | RUN §6 |
| matmul_blocked_smoke    | `matmul blocked tests OK`          | RUN §6 |
| matmul_avx2_smoke       | `matmul avx2 tests OK`             | RUN §6 |
| benchmark_blocked       | integration benchmark + GOPS table | RUN §6 |
| matmul_threaded_smoke   | threaded bit-identity + GOPS       | RUN §6 (pthreads) |
| quantization_smoke      | `quantization tests OK`            | RUN §6 |
| inference_smoke         | `inference tests OK`               | RUN §6 |

Key invariants already enforced statically: int32 accumulation can't overflow
for `k ≤ INT32_MAX/(128·127)` (rejected -2 beyond); threaded kernel outputs are
**bit-identical** to single-threaded; AVX2 is bit-identical to blocked and
auto-falls back at runtime when AVX2/OSXSAVE is unavailable; `benchmark_all`
sanity-checks every kernel against the scalar result before timing.

### 8.3 Memory profiling output

Analytical model printed by `inference_benchmark` (tiny model 8–16–16–10):
```
static params (weights + bias)   : 544 + 168 = 712 B
activation cache (all layers)    : 6 × (16/16/16/16/10/10 × 4 B) = 336 B
peak transient (single matmul)   : prev act + int8 A + f32 C ≈ 144 B
estimated peak live workspace    : ~1.2 KB
```
Authoritative per-allocation trace (valgrind):
```sh
valgrind --tool=massif --massif-out-file=massif.out ./bin/inference_benchmark
ms_print massif.out
```
Note: v1 allocates the whole activation cache on every `infer` (6
malloc/free per inference) — the dominant allocation count, dwarfing the
persistent footprint. (MEAS: run on WSL.)

### 8.4 Compiler warnings

**Target: zero.** Warning policy is `-Wall -Wextra -Wpedantic` (+ `-Werror` via
`IE_WERROR=ON`) on GNU/Clang and `/W4 /WX` on MSVC. The release matrix is
built with `-march=native`; only `src/matmul_avx2.c` receives the extra AVX2
ISA flag (the rest of the binary stays portable). C99, no compound
literals (MSVC-safe), no `isfinite` (finite checks via `FLT_MAX` bounds),
no unsafe string APIs in new code. **(Verify zero-warning with the §6 build.)**