#ifndef CPU_FEATURES_H_INCLUDED
#define CPU_FEATURES_H_INCLUDED

/*
 * Portable CPU feature detection for the INT8 inference engine.
 *
 * All values are derived at RUNTIME on the machine the binary executes on
 * (CPUID, sysfs, sysconf, sysctl). Nothing is baked in at compile time, so
 * native and cross-compiled builds behave identically.
 */

typedef struct {
    int  logical_cores;   /* online logical processors (threads); 0 if unknown */
    int  physical_cores;  /* physical cores; 0 if unknown */
    int  has_avx2;        /* 1 = CPU and OS both support AVX2, 0 = not usable */
    int  l1_cache_kb;     /* combined L1 in KiB; 0 if unknown */
    int  l2_cache_kb;     /* L2 in KiB; 0 if unknown */
    int  l3_cache_kb;     /* L3 in KiB; 0 if unknown */
    char cpu_brand[64];   /* NUL-terminated model string */
} cpu_features_t;

/*
 * detect_cpu_features() - query the running CPU.
 *
 * x86-64 CPUID usage (leaves / bit positions):
 *   leaf 0x00000000        -> vendor string (EBX:EDX:ECX, 12 raw bytes)
 *   leaf 0x00000001 (ECX)  -> AVX      = bit 28
 *                              OSXSAVE  = bit 27  (XCR0 is readable)
 *                              FMA3     = bit 12
 *   leaf 0x00000007, subleaf 0 (EBX)
 *                          -> AVX2     = bit 5
 *   XGETBV (XCR0)          -> bits 1:2 == 11b  (OS saves XMM/YMM state),
 *                             required before AVX2 can be executed safely
 *   leaf 0x80000000        -> max extended leaf
 *   leaves 0x80000002..04  -> 48-byte brand string (little-endian)
 *
 * Portable paths:
 *   Linux     : sysconf(_SC_NPROCESSORS_ONLN)           -> logical cores
 *               /proc/cpuinfo (physical id / core id)    -> physical cores
 *               /sys/devices/system/cpu/cpu0/cache dirs (level + size files)
 *                                                        -> L1/L2/L3 sizes
 *   macOS/BSD : sysctlbyname("hw.ncpu", "hw.physicalcpu",
 *               "hw.l1[di]cachesize", "hw.l2cachesize", "hw.l3cachesize")
 *   Windows   : GetActiveProcessorCount() +
 *               GetLogicalProcessorInformationEx(RelationAll)
 *
 * Graceful degradation: every field that cannot be determined is set to 0
 * (cpu_brand becomes "unknown"). The function never aborts, even on CPUs,
 * hypervisors or architectures it has never seen.
 */
cpu_features_t detect_cpu_features(void);

/*
 * get_max_threads() - recommended worker-thread / pool size.
 *
 * Priority:
 *   1. OMP_NUM_THREADS, when set to a positive integer (the first
 *      comma-separated field, per the OpenMP "levels" syntax).
 *   2. logical core count from detect_cpu_features().
 * Never returns 0; returns 1 when nothing can be detected safely.
 */
int get_max_threads(void);

#endif /* CPU_FEATURES_H_INCLUDED */