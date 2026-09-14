/*
 * main.c - environment report for the INT8 inference engine.
 *
 * Reports CPU topology, cache sizes, AVX2 status (runtime CPUID + whether
 * the engine's SIMD kernels were compiled with AVX2), and the compiler /
 * optimization flags used to build the project.
 */

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "inference.h"

#include <stdio.h>
#include <string.h>

#ifndef IE_BUILD_TYPE
#define IE_BUILD_TYPE "unknown"
#endif
#ifndef IE_OPT_FLAGS
#define IE_OPT_FLAGS ""
#endif
#ifndef IE_THREAD_BACKEND
#define IE_THREAD_BACKEND "unknown"
#endif
#ifndef IE_COMPILER
#define IE_COMPILER ""
#endif
#ifndef IE_AVX2_BUILD
#define IE_AVX2_BUILD 0
#endif

static void print_compiler(void)
{
#if defined(__clang__)
    printf("%s", __clang_version__);
#elif defined(__GNUC__)
    printf("GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
    printf("MSVC %d (full %d)", _MSC_VER, _MSC_FULL_VER);
#else
    printf("unknown C compiler");
#endif
}

static void print_yesno(const char *label, int value)
{
    printf("  %-18s: %s\n", label, value ? "yes" : "no");
}

static void print_cache(const char *label, long bytes)
{
    if (bytes > 0) {
        printf("  %-18s: %ld bytes\n", label, bytes);
    } else {
        printf("  %-18s: n/a\n", label);
    }
}

int main(void)
{
    ie_cpu_features_t feats;
    ie_cpu_topo_t topo;
    char brand[49] = "n/a";
    int topo_warn = 0;

    if (ie_detect_cpu_features(&feats) != 0) {
        fputs("error: CPU feature detection failed\n", stderr);
        return 1;
    }
    if (ie_detect_cpu_topo(&topo) != 0) {
        topo_warn = 1;
    }
    if (ie_cpu_brand(brand) != 0) {
        strcpy(brand, "n/a");
    }

    puts("============================================================");
    printf("InferenceEngine v%d.%d - environment report (%s build)\n",
           IE_VERSION_MAJOR, IE_VERSION_MINOR, IE_BUILD_TYPE);
    puts("============================================================");

    puts("\n[CPU]");
    printf("  vendor           : %s\n", feats.vendor);
    printf("  model            : %s\n", brand);
    if (topo.physical_cores > 0) {
        printf("  physical cores   : %d\n", topo.physical_cores);
    } else {
        printf("  physical cores   : n/a\n");
    }
    if (topo.logical_processors > 0) {
        printf("  logical threads  : %d\n", topo.logical_processors);
    } else {
        printf("  logical threads  : n/a\n");
    }
    print_cache("L1 cache", topo.l1_bytes);
    print_cache("L2 cache", topo.l2_bytes);
    print_cache("L3 cache", topo.l3_bytes);

    puts("\n[SIMD] (runtime CPUID)");
    print_yesno("AVX", feats.has_avx);
    print_yesno("AVX2", feats.has_avx2);
    print_yesno("FMA3", feats.has_fma);
    print_yesno("OS saves AVX state", feats.os_supports_avx);
    printf("  %-18s: %s\n", "AVX2 path usable", ie_has_avx2() ? "yes" : "no");
    printf("  %-18s: %s\n", "AVX2 kernels compiled",
           (IE_AVX2_BUILD != 0) ? "yes" : "no");

    puts("\n[Toolchain]");
    printf("  compiler         : ");
    print_compiler();
    printf(" (%s)\n", IE_COMPILER);
    printf("  C standard       : C99\n");
    printf("  flags            : %s\n", IE_OPT_FLAGS);
    printf("  thread backend   : %s\n", IE_THREAD_BACKEND);

    if (topo_warn) {
        puts("\nwarning: CPU topology detection failed; only partial report shown");
    }

    puts("\nEnvironment ready");
    return 0;
}