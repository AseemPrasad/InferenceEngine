# 06 — Platform / CPU Detection / SIMD Gating

## Design rule

**No OS-specific code in the core.** The only file that touches platform APIs
is `src/ie_cpu.c`. Everything else is plain C99 (with C99-compatible headers:
`<stdint.h>`, `<float.h>`, `<string.h>`, `<stdlib.h>`, `<stdio.h>`,
`<pthread.h>` on threaded builds).

Three headers expose the portable surfaces:

## `include/inference.h` — the umbrella public API

```c
#define IE_VERSION_MAJOR 0
#define IE_VERSION_MINOR 1

typedef struct {
    char vendor[16];         /* "AuthenticAMD", "GenuineIntel", ... */
    int  is_x86;             /* 1 when running on x86/x86-64        */
    int  has_avx;            /* CPUID leaf 1: AVX                   */
    int  has_avx2;           /* CPUID leaf 7: AVX2                  */
    int  has_fma;            /* CPUID leaf 1: FMA3                  */
    int  os_supports_avx;    /* OSXSAVE+XCR0: OS saves AVX state    */
} ie_cpu_features_t;

typedef struct {
    int  physical_cores;
    int  logical_processors;
    long l1_bytes;           /* 0 = unknown */
    long l2_bytes;
    long l3_bytes;
} ie_cpu_topo_t;

int ie_detect_cpu_features(ie_cpu_features_t *feats);
int ie_detect_cpu_topo(ie_cpu_topo_t *topo);
int ie_cpu_brand(char brand[49]);          /* x86 model string; -1 on failure */
int ie_has_avx2(void);                     /* cached; works on every platform */
void ie_add_epi8(const int8_t *a, const int8_t *b, int8_t *out, size_t n);
```

`ie_add_epi8` is the core element-wise int8 add (modulo-256 wraparound).
AVX2 path compiled in only when `IE_HAVE_AVX2`, runtime-gated by
`ie_has_avx2()`; portable scalar loop otherwise.

## `include/cpu_features.h` — high-level runtime detection

```c
typedef struct {
    int logical_cores;   /* online logical processors; 0 = unknown   */
    int physical_cores;  /* physical cores; 0 = unknown              */
    int has_avx2;        /* 1 = CPU AND OS both support AVX2         */
    int l1_cache_kb, l2_cache_kb, l3_cache_kb;  /* 0 = unknown       */
    char cpu_brand[64];  /* NUL-terminated model string              */
} cpu_features_t;

cpu_features_t detect_cpu_features(void);
int get_max_threads(void);
```

Detection sources (all **runtime**, nothing compile-time baked):
- **x86-64 CPUID**: leaf 0 → vendor; leaf 1 ECX bits 28 (AVX), 27 (OSXSAVE),
  12 (FMA3); leaf 7 subleaf 0 EBX bit 5 (AVX2); XGETBV XCR0 bits 1:2 == 11b
  required before AVX2 may execute; leaves 0x80000002..04 → 48-byte brand.
- **Linux**: `sysconf(_SC_NPROCESSORS_ONLN)`, `/proc/cpuinfo` (physical/core),
  `/sys/devices/system/cpu/cpu0/cache` levels+sizes.
- **macOS/BSD**: `sysctlbyname("hw.ncpu"|"hw.physicalcpu"|"hw.l1il1dcachesize"|
  "hw.l2cachesize"|"hw.l3cachesize")`.
- **Windows**: `GetActiveProcessorCount()` + `GetLogicalProcessorInformationEx`.

Graceful degradation: any undetermined field → 0 (`cpu_brand` = "unknown").
Never aborts, even on unknown CPUs/hypervisors/architectures.

`get_max_threads()` priority: `OMP_NUM_THREADS` (positive first field) →
logical cores → 1 (never 0).

## `src/ie_cpu.c` — the OS-specific implementation

Implements `ie_detect_cpu_features`, `ie_detect_cpu_topo`, `ie_cpu_brand`,
and `ie_has_avx2` (cached). Key point: `ie_has_avx2()` gates the AVX2 GEMM
path:

```c
int ie_has_avx2(void) {
    static int cached = -1;
    if (cached < 0) cached = (ie_detect_cpu_features(&f) == 0)
                                ? (f.has_avx2 && f.os_supports_avx) : 0;
    return cached;
}
```

## `include/ie_timer.h` — header-only monotonic ns timer

- POSIX: `clock_gettime(CLOCK_MONOTONIC)` (defines `_POSIX_C_SOURCE 200809L`
  if not already defined).
- Windows: `QueryPerformanceCounter`/`QueryPerformanceFrequency`.
- Fallback: `clock()` (coarse, process CPU time).
- Single function: `uint64_t ie_now_ns(void)`.
- Used by the `-DIE_BLOCKED_PROFILE` / `-DIE_AVX2_PROFILE` debug hooks and by
  `benchmark_blocked.c` / `benchmark.c` / `benchmark_inference.c`.

## SIMD gating summary

| Layer | Gate | Effect |
|-------|------|--------|
| Compile | `-mavx2` (GNU/Clang) / `/arch:AVX2` (MSVC Release) applied **only to `src/matmul_avx2.c`** | AVX2 intructions only in that TU |
| Compile | `#if defined(__AVX2__)` inside the source | code only compiled when compiler really emits AVX2 |
| Runtime | `ie_has_avx2()` (CPUID + XCR0, cached) | decides whether the SIMD compute runs |
| Runtime | one-time `avx2_selftest()` | hsum correctness sanity check before the fast path is trusted |
| Runtime | fallback to `matmul_int8_blocked()` | bit-identical output, invisible except by timing |

## `src/ie_simd.c`

The core-kernels compilation unit. `ie_add_epi8` lives here; compiled with
`IE_HAVE_AVX2` so the AVX2 path is only present when the flag is set, and
guarded at runtime by `ie_has_avx2()`.

## Notes on platform support

- **Threads**: only pthreads in v1 (`CMAKE_USE_PTHREADS_INIT`). On non-pthread
  platforms `ie_matmul_threaded` and `matmul_threaded_probe` are skipped and
  `IE_HAVE_THREADED` is `0` for consumers; `model_infer` silently runs the
  1-thread path (identical results).
- **Compiler detection** in CMake supports MSVC, GCC, Clang, AppleClang;
  anything else gets a warning and no flag mangling (`IE_WARN_FLAGS` empty).
- **Win32 thread backend**: CMake sets `IE_THREAD_BACKEND=win32` when `WIN32`
  but not pthreads; currently the engine only *reports* it (no win32 thread
  pool shipped in v1). The threading column of the benchmarks is then skipped.
- **C99 strictness caveats** recorded in `RESULTS.md` §8.4: no compound
  literals (MSVC-safe), no `isfinite` (finite checks via `FLT_MAX` bounds),
  no unsafe string APIs in new code.