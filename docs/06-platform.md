# 06 — Platform & CPU Feature Diagnostics

## 1. Design Rule: Isolation of OS APIs

**The core inference kernels contain zero OS-specific code.**  
All operating system and CPU architecture queries are strictly isolated to `src/ie_cpu.c`. The rest of the engine consists of pure C99 (with standard C headers `<stdint.h>`, `<float.h>`, `<string.h>`, `<stdlib.h>`, `<stdio.h>`, and `<pthread.h>`).

---

## 2. Runtime Hardware Detection (No Compile-Time Assumptions)

All hardware capabilities are determined dynamically at runtime on the executing machine. Nothing is hardcoded at compile time, guaranteeing identical behavior when binaries are distributed across diverse machines or cross-compiled:

```c
typedef struct {
    int  logical_cores;   /* Online logical processors (threads) */
    int  physical_cores;  /* Physical CPU cores */
    int  has_avx2;        /* 1 = CPU and OS both support AVX2 */
    int  l1_cache_kb;     /* Combined L1 Data cache in KiB */
    int  l2_cache_kb;     /* Per-core L2 cache in KiB */
    int  l3_cache_kb;     /* Shared L3 cache in KiB */
    char cpu_brand[64];   /* Model string, e.g. "AMD Ryzen 3 5300U" */
} cpu_features_t;
```

---

## 3. Platform Detection Sources

### x86-64 Architecture
- **CPUID Leaf 0**: Vendor string (`GenuineIntel`, `AuthenticAMD`).
- **CPUID Leaf 1**: AVX (ECX bit 28), OSXSAVE (ECX bit 27), FMA3 (ECX bit 12).
- **CPUID Leaf 7, Subleaf 0**: AVX2 (EBX bit 5).
- **OSXSAVE State Verification (`_xgetbv`)**:
  Before executing 256-bit AVX2 instructions, the runtime verifies XCR0 register bits `1:2 == 11b` to confirm the host operating system saves and restores YMM register state during thread context switches.
- **Extended Leaves 0x80000002..04**: Extracts the 48-byte human-readable CPU brand string.

### ARM64 Architecture
- **Linux**: Queries `getauxval(AT_HWCAP)` for `HWCAP_ASIMD` and `HWCAP_ASIMDDP` (Dot Product support).
- **Apple Silicon / macOS**: Queries `sysctlbyname("hw.optional.arm.FEAT_DotProd", ...)` to identify hardware dot-product availability.

### Operating System Topology & Cache Queries
- **Linux**: Reads `/sys/devices/system/cpu/cpu0/cache/` levels and sizes, `/proc/cpuinfo`, and `sysconf(_SC_NPROCESSORS_ONLN)`.
- **macOS / BSD**: Reads `sysctlbyname` (`hw.ncpu`, `hw.physicalcpu`, `hw.l1dcachesize`, `hw.l2cachesize`, `hw.l3cachesize`).
- **Windows**: Calls `GetActiveProcessorCount()` and iterates `GetLogicalProcessorInformationEx(RelationAll)`.

---

## 4. Sub-Microsecond Monotonic Timer (`ie_timer.h`)

Header-only monotonic nanosecond timer providing precise profiling across platforms:
- **POSIX**: `clock_gettime(CLOCK_MONOTONIC)`
- **Windows**: `QueryPerformanceCounter()` and `QueryPerformanceFrequency()`
- **Fallback**: `clock()` (standard process time)
