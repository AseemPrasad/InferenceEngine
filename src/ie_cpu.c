/*
 * ie_cpu.c - CPU diagnostics (CPUID, topology, cache sizes).
 *
 * This is the ONLY module with OS-specific code. It is compiled into the
 * environment tool, not into the core inference path.
 */

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "inference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#define IE_X86 1
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#if defined(IE_X86)
#include <intrin.h>
#endif
#else
#include <unistd.h>
#if defined(IE_X86)
#include <cpuid.h>
#endif
#endif

#if defined(IE_X86)

static void x86_cpuid(unsigned int leaf, unsigned int subleaf, unsigned int regs[4])
{
#if defined(_MSC_VER)
    int info[4];
    __cpuidex(info, (int)leaf, (int)subleaf);
    regs[0] = (unsigned int)info[0];
    regs[1] = (unsigned int)info[1];
    regs[2] = (unsigned int)info[2];
    regs[3] = (unsigned int)info[3];
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

static unsigned long long x86_xcr0(void)
{
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned int lo;
    unsigned int hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
#endif
}

#endif /* IE_X86 */

int ie_detect_cpu_features(ie_cpu_features_t *feats)
{
    unsigned int r[4] = {0U, 0U, 0U, 0U};

    if (feats == NULL) {
        return -1;
    }
    memset(feats, 0, sizeof(*feats));

#if defined(IE_X86)
    unsigned int max_basic_leaf;
    x86_cpuid(0U, 0U, r);
    max_basic_leaf = r[0];
    /* CPUID vendor string is returned as 12 raw bytes in EBX:EDX:ECX. */
    memcpy(feats->vendor, &r[1], 12);
    feats->vendor[12] = '\0';
    feats->is_x86 = 1;

    if (max_basic_leaf >= 1U) {
        unsigned int ecx;
        x86_cpuid(1U, 0U, r);
        ecx = r[2];
        feats->has_avx = (int)((ecx >> 28U) & 1U);
        feats->has_fma = (int)((ecx >> 12U) & 1U);
        feats->os_supports_avx =
            (int)(((ecx >> 27U) & 1U) && ((x86_xcr0() & 0x06ULL) == 0x06ULL));
    }
    if (max_basic_leaf >= 7U) {
        x86_cpuid(7U, 0U, r);
        feats->has_avx2 = (int)((r[1] >> 5U) & 1U);
    }
#else
    strcpy(feats->vendor, "non-x86");
#endif

    return 0;
}

int ie_has_avx2(void)
{
    static int cached = -1;
    ie_cpu_features_t f;

    if (cached < 0) {
        if (ie_detect_cpu_features(&f) == 0) {
            cached = f.has_avx2 && f.os_supports_avx;
        } else {
            cached = 0;
        }
    }
    return cached;
}

int ie_cpu_brand(char brand[49])
{
#if defined(IE_X86)
    unsigned int r[4] = {0U, 0U, 0U, 0U};
    unsigned int max_ext_leaf;

    x86_cpuid(0x80000000U, 0U, r);
    max_ext_leaf = r[0];
    if (max_ext_leaf < 0x80000004U) {
        return -1;
    }

    x86_cpuid(0x80000002U, 0U, r);
    memcpy(brand, r, 16);
    x86_cpuid(0x80000003U, 0U, r);
    memcpy(brand + 16, r, 16);
    x86_cpuid(0x80000004U, 0U, r);
    memcpy(brand + 32, r, 16);
    brand[48] = '\0';
    return 0;
#else
    (void)brand;
    return -1;
#endif
}

/* ----------------------------------------------------------------------- */
/* CPU topology (cores/threads + cache sizes)                              */
/* ----------------------------------------------------------------------- */

#if defined(_WIN32)

static void win_topo(ie_cpu_topo_t *topo)
{
    DWORD size = 0;
    BYTE *raw = NULL;
    ULONG active;

    active = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (active > 0) {
        topo->logical_processors = (int)active;
    }

    if (!GetLogicalProcessorInformationEx(RelationAll, NULL, &size) &&
        GetLastError() == ERROR_INSUFFICIENT_BUFFER && size > 0) {
        raw = (BYTE *)malloc((size_t)size);
    }
    if (raw != NULL && GetLogicalProcessorInformationEx(RelationAll,
                                                       (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)raw,
                                                       &size)) {
        BYTE *p = raw;
        BYTE *end = raw + size;
        while (p < end) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX item =
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p;
            DWORD step = item->Header.Size;
            if (step == 0U) {
                break;
            }
            if (item->Header.Relationship == RelationProcessorCore) {
                topo->physical_cores++;
            } else if (item->Header.Relationship == RelationCache) {
                CACHE_DESCRIPTOR *c = &item->Cache.Cache;
                long bytes = (long)c->Size;
                if (c->Level == 1 && bytes > topo->l1_bytes) {
                    topo->l1_bytes = bytes;
                } else if (c->Level == 2 && bytes > topo->l2_bytes) {
                    topo->l2_bytes = bytes;
                } else if (c->Level == 3 && bytes > topo->l3_bytes) {
                    topo->l3_bytes = bytes;
                }
            }
            p += step;
        }
    }
    free(raw);
}

#else /* POSIX */

typedef struct {
    int physical;
    int core;
} ie_core_pair;

static void ie_topo_add_pair(ie_core_pair *pairs, int *count, int phys, int core)
{
    int i;
    for (i = 0; i < *count; i++) {
        if (pairs[i].physical == phys && pairs[i].core == core) {
            return;
        }
    }
    if (*count < 64) {
        pairs[*count].physical = phys;
        pairs[*count].core = core;
        (*count)++;
    }
}

static void linux_core_count(ie_cpu_topo_t *topo)
{
    ie_core_pair pairs[64];
    int npairs = 0;
    int phys = -1;
    int core = -1;
    char line[256];
    FILE *fp = fopen("/proc/cpuinfo", "r");

    if (fp == NULL) {
        return;
    }
    while (fgets(line, sizeof(line), fp) != NULL) {
        int id = 0;
        if (strncmp(line, "processor", 9) == 0) {
            ie_topo_add_pair(pairs, &npairs, phys, core);
            phys = -1;
            core = -1;
        } else if (sscanf(line, "physical id : %d", &id) == 1) {
            phys = id;
        } else if (sscanf(line, "core id : %d", &id) == 1) {
            core = id;
        }
    }
    ie_topo_add_pair(pairs, &npairs, phys, core);
    fclose(fp);
    topo->physical_cores = npairs;
}

static void linux_logical_count(ie_cpu_topo_t *topo)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) {
        topo->logical_processors = (int)n;
    }
}

static void linux_cache_sizes(ie_cpu_topo_t *topo)
{
    const char *base = "/sys/devices/system/cpu/cpu0/cache";
    char path[256];
    int index;

    for (index = 0; index < 32; index++) {
        int level = 0;
        long size = 0;
        FILE *fp;

        snprintf(path, sizeof(path), "%s/index%d/level", base, index);
        fp = fopen(path, "r");
        if (fp == NULL) {
            break;
        }
        if (fscanf(fp, "%d", &level) != 1) {
            fclose(fp);
            break;
        }
        fclose(fp);

        snprintf(path, sizeof(path), "%s/index%d/size", base, index);
        fp = fopen(path, "r");
        if (fp == NULL) {
            break;
        }
        if (fscanf(fp, "%ld", &size) != 1) {
            fclose(fp);
            break;
        }
        fclose(fp);

        if (size <= 0) {
            continue;
        }
        if (level == 1 && size > topo->l1_bytes) {
            topo->l1_bytes = size;
        } else if (level == 2 && size > topo->l2_bytes) {
            topo->l2_bytes = size;
        } else if (level == 3 && size > topo->l3_bytes) {
            topo->l3_bytes = size;
        }
    }
}

static void posix_topo(ie_cpu_topo_t *topo)
{
    linux_logical_count(topo);
    linux_core_count(topo);
    linux_cache_sizes(topo);
}

#endif /* _WIN32 */

int ie_detect_cpu_topo(ie_cpu_topo_t *topo)
{
    if (topo == NULL) {
        return -1;
    }
    memset(topo, 0, sizeof(*topo));

#if defined(_WIN32)
    win_topo(topo);
#else
    posix_topo(topo);
#endif
    return 0;
}