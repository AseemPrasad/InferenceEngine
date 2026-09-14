#ifndef INFERENCE_H_INCLUDED
#define INFERENCE_H_INCLUDED

/*
 * Portable INT8 inference engine - public API.
 *
 * The core inference path (ie_simd.c) contains no OS-specific code;
 * platform details live only in the diagnostics module (ie_cpu.c).
 */

#include <stddef.h>
#include <stdint.h>

#define IE_VERSION_MAJOR 0
#define IE_VERSION_MINOR 1

typedef struct {
    char vendor[16];      /* CPUID vendor string, e.g. "AuthenticAMD" */
    int  is_x86;          /* 1 when running on an x86/x86-64 CPU */
    int  has_avx;         /* CPUID leaf 1  : AVX */
    int  has_avx2;        /* CPUID leaf 7  : AVX2 */
    int  has_fma;         /* CPUID leaf 1  : FMA3 */
    int  os_supports_avx; /* OSXSAVE+XCR0: OS actually saves AVX state */
} ie_cpu_features_t;

typedef struct {
    int  physical_cores;
    int  logical_processors;
    long l1_bytes;        /* 0 when unknown */
    long l2_bytes;
    long l3_bytes;
} ie_cpu_topo_t;

/* Diagnostics (OS-specific code is confined to this module). */
int ie_detect_cpu_features(ie_cpu_features_t *feats);
int ie_detect_cpu_topo(ie_cpu_topo_t *topo);
int ie_cpu_brand(char brand[49]);   /* x86 model string; -1 if unavailable */

/* Runtime-gated AVX2 query (cached CPUID). Works on every platform. */
int ie_has_avx2(void);

/* Core kernel: element-wise int8 add. AVX2 path compiled in, guarded at
 * runtime; scalar fallback otherwise. Well-defined modulo-256 wraparound. */
void ie_add_epi8(const int8_t *a, const int8_t *b, int8_t *out, size_t n);

#endif /* INFERENCE_H_INCLUDED */