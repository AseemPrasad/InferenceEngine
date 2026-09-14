/*
 * ie_simd.c - core INT8 inference kernels.
 *
 * No OS-specific code lives here. The AVX2 kernel is compiled only when the
 * CMake flag IE_HAVE_AVX2 is set; whether it is actually used is decided at
 * runtime by ie_has_avx2() (CPUID + OS XCR0). A portable scalar fallback is
 * always available.
 */

#include "inference.h"

#if defined(IE_HAVE_AVX2) && IE_HAVE_AVX2
#include <immintrin.h>
#endif

void ie_add_epi8(const int8_t *a, const int8_t *b, int8_t *out, size_t n)
{
#if defined(IE_HAVE_AVX2) && IE_HAVE_AVX2
    if (ie_has_avx2()) {
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m256i va = _mm256_loadu_si256((const __m256i *)&a[i]);
            __m256i vb = _mm256_loadu_si256((const __m256i *)&b[i]);
            __m256i vr = _mm256_add_epi8(va, vb);
            _mm256_storeu_si256((__m256i *)&out[i], vr);
        }
        for (; i < n; i++) {
            out[i] = (int8_t)((uint8_t)a[i] + (uint8_t)b[i]);
        }
        return;
    }
#endif
    {
        size_t i;
        for (i = 0; i < n; i++) {
            out[i] = (int8_t)((uint8_t)a[i] + (uint8_t)b[i]);
        }
    }
}