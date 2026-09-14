/*
 * cpu_features.c - runtime CPU feature detection.
 *
 * Detection is performed against the executing machine at runtime (never at
 * compile time), so a single binary yields correct numbers on other hardware
 * and the code also works when cross-compiled. The x86-64 CPUID / OS-state
 * checks and the OS topology queries live in ie_cpu.c (the OS-specific
 * module); this file assembles them into the portable cpu_features_t API and
 * adds the sysctl (macOS/BSD) and sysconf fallbacks plus OMP env handling.
 */

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "cpu_features.h"

#include "inference.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#if defined(__APPLE__) || defined(__FreeBSD__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

static int kb_from_bytes(long bytes)
{
    if (bytes <= 0) {
        return 0;
    }
    return (int)(bytes / 1024);
}

#if defined(__APPLE__) || defined(__FreeBSD__)

static long sysctl_val(const char *name)
{
    long v = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname(name, &v, &sz, NULL, 0) == 0 && sz == sizeof(v)) {
        return v;
    }
    return 0;
}

static void sysctl_fallback(cpu_features_t *cf)
{
    long n;

    if (cf->logical_cores <= 0) {
        n = sysctl_val("hw.ncpu");
        if (n > 0) {
            cf->logical_cores = (int)n;
        }
    }
    if (cf->physical_cores <= 0) {
        n = sysctl_val("hw.physicalcpu");
        if (n > 0) {
            cf->physical_cores = (int)n;
        }
    }
    if (cf->l1_cache_kb <= 0) {
        n = sysctl_val("hw.l1dcachesize") + sysctl_val("hw.l1icachesize");
        if (n > 0) {
            cf->l1_cache_kb = (int)(n / 1024);
        }
    }
    if (cf->l2_cache_kb <= 0) {
        n = sysctl_val("hw.l2cachesize");
        if (n > 0) {
            cf->l2_cache_kb = (int)(n / 1024);
        }
    }
    if (cf->l3_cache_kb <= 0) {
        n = sysctl_val("hw.l3cachesize");
        if (n > 0) {
            cf->l3_cache_kb = (int)(n / 1024);
        }
    }
}

#pragma GCC diagnostic pop
#endif /* __APPLE__ || __FreeBSD__ */

cpu_features_t detect_cpu_features(void)
{
    cpu_features_t cf;
    ie_cpu_features_t feats;
    ie_cpu_topo_t topo;

    memset(&cf, 0, sizeof(cf));
    strcpy(cf.cpu_brand, "unknown");

    /* All runtime: CPUID leaf 1/7 + XCR0, see cpu_features.h / ie_cpu.c. */
    if (ie_detect_cpu_features(&feats) == 0) {
        cf.has_avx2 = (feats.has_avx2 && feats.os_supports_avx) ? 1 : 0;
    }
    if (ie_cpu_brand(cf.cpu_brand) != 0) {
        strcpy(cf.cpu_brand, "unknown");
    }

    /* Topology + caches (Linux sysfs, Windows API); 0 == unavailable. */
    if (ie_detect_cpu_topo(&topo) == 0) {
        cf.logical_cores = topo.logical_processors;
        cf.physical_cores = topo.physical_cores;
        cf.l1_cache_kb = kb_from_bytes(topo.l1_bytes);
        cf.l2_cache_kb = kb_from_bytes(topo.l2_bytes);
        cf.l3_cache_kb = kb_from_bytes(topo.l3_bytes);
    }

#if defined(__APPLE__) || defined(__FreeBSD__)
    sysctl_fallback(&cf);
#endif
#if !defined(_WIN32)
    if (cf.logical_cores <= 0) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n > 0) {
            cf.logical_cores = (int)n;
        }
    }
#endif

    return cf;
}

int get_max_threads(void)
{
    const char *env = getenv("OMP_NUM_THREADS");

    if (env != NULL && *env != '\0') {
        char buf[64];
        size_t len = strcspn(env, ",");
        char *end = NULL;
        long val;

        if (len >= sizeof(buf)) {
            len = sizeof(buf) - 1;
        }
        memcpy(buf, env, len);
        buf[len] = '\0';

        val = strtol(buf, &end, 10);
        if (end != buf && val > 0) {
            if (val > INT_MAX) {
                val = INT_MAX;
            }
            return (int)val;
        }
    }

    {
        cpu_features_t cf = detect_cpu_features();
        return (cf.logical_cores > 0) ? cf.logical_cores : 1;
    }
}