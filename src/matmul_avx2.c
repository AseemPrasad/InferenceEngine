/*
 * matmul_avx2.c - AVX2 SIMD INT8 GEMM kernel.
 *
 * Implements matmul_int8_avx2() declared in include/matmul.h (the
 * GEMM_AVX2_INT8 variant). Same v1 contract and numerics as
 * matmul_int8_scalar() / matmul_int8_blocked(); output is BIT-IDENTICAL to
 * both because the int32 accumulator is exact and the guarded k bound
 * (k <= INT32_MAX/(128*127)) rules out overflow, so no summation order --
 * tiles, k-chunks, or SIMD lanes -- can change a single output element.
 *
 * ---- strategy -----------------------------------------------------------
 * The k-accumulation is the only loop that touches all the FLOPs, and it is
 * vectorized along the STORE (j) dimension, one output row at a time:
 *
 *   for each tile  [i_block, i_max) x [j_block, j_max):
 *     zero c_accum (int32, MC x NC)          -- like matmul_blocked
 *     for each k chunk [k_block, k_max):
 *       copy A chunk (i_span x p_span) and B chunk (p_span x j_span)
 *         into 64-byte-aligned scratch       -- like matmul_blocked
 *       for each row i of the tile:
 *         acc[0..7] = c_accum row segments   (8 x 8 int32 lanes)
 *         for p in the chunk:                (the vectorized inner loop)
 *           vav = broadcast A[i][p]          (one int16 scalar)
 *           load VWIDTH=32 B bytes at B[p][j0..j0+32)
 *           vblo = cvtepi8_epi16(bytes[0:16])      -> 16 int16 lanes
 *           vbhi = cvtepi8_epi16(bytes[16:32])     -> 16 int16 lanes
 *           prod_lo = mullo_epi16(vav, vblo)        (|prod| <= 16256)
 *           prod_hi = mullo_epi16(vav, vbhi)        (exact in int16)
 *           acc[0]  += cvtepi16_epi32(prod_lo)      lanes j0+ 0..7
 *           acc[1]  += cvtepi16_epi32(srl(prod_lo)) lanes j0+ 8..15
 *           acc[2]  += cvtepi16_epi32(prod_hi)      lanes j0+16..23
 *           acc[3]  += cvtepi16_epi32(srl(prod_hi)) lanes j0+24..31
 *         fold acc[0..3] back into the c_accum row (int32, exact)
 *     store the finished tile (FP32 dequant or INT8 requant)
 *
 * WHY NOT VECTORIZE ALONG K FOR ONE OUTPUT ELEMENT?
 * The classic sketch loads 32 A bytes (A[i][p..p+32)) and 32 B bytes
 * (B[p..p+32][j]) and reduces 4 x 8-lane int32 products with a horizontal
 * sum. In row-major storage a B COLUMN is strided -- B[p][j] sits one full
 * row width from B[p+1][j] -- so "load 32 contiguous B bytes down the
 * column" is not expressible with one _mm256_loadu. Making it work means
 * transposing the B chunk into a second scratch buffer (an extra pass over
 * B), and it still produces ONE output element per 32-element k-vector vs
 * the j-vectorized form's 32 output columns per k-vector (64 outputs for
 * the two 32-byte halves of an NC=64 row). The register chain is identical:
 * cvtepi8_epi16 -> mullo_epi16 -> cvtepi16_epi32 + add_epi32. Only the
 * reduction is dropped, because with lane-wise accumulation the 8 int32
 * lanes ARE already 8 separate output columns -- no horizontal sum needed.
 * hsum_epi32_avx2() still exists and is exercised once per process by the
 * AVX2 self-check before the fast path is trusted.
 *
 * ---- SIMD lane layout (little-endian, 256-bit YMM) -----------------------
 * A YMM register is 32 bytes: lane L (0..7) of an int32 vector holds bytes
 * [4*L .. 4*L+4) little-endian. _mm256_cvtepi8_epi16(__m128i) sign-extends
 * the 16 int8 bytes of the 128-bit argument into 16 int16 lanes [0..15].
 * _mm256_extracti128_si256(v,1) pulls the upper 16 bytes into a __m128i,
 * moving int16 lanes [8..15] into [0..7] so the following cvtepi16_epi32
 * sign-extends exactly the high half. Column mapping for acc[4*q + k]:
 *   acc[4*q+0] lane L -> C[j0 + q*32 + L],         L in [0..7]
 *   acc[4*q+1] lane L -> C[j0 + q*32 + 8 + L],
 *   acc[4*q+2] lane L -> C[j0 + q*32 + 16 + L],
 *   acc[4*q+3] lane L -> C[j0 + q*32 + 24 + L].
 * A tile row is j_span <= NC = 64 columns, so exactly 2 q-iterations of
 * VWIDTH=32 cover a full row and 8 int32 accumulators (acc[0..7]).
 *
 * ---- VWIDTH / remainder handling ----------------------------------------
 * VWIDTH = 32 (int8 elements per SIMD step; one 256-bit B load). A 32-wide
 * unit is only issued when the whole 32-byte chunk is inside the tile
 * (j0 = q*32 with q*32 + 32 <= j_span), so the B reads never leave the
 * preloaded b_block rows. The tile tail -- up to 31 columns when
 * j_span % 32 != 0 -- is accumulated with a plain scalar loop (int32,
 * exact, still bit-identical). k-remainders (p_span < KC) are handled by
 * the plain bounds of the p loop: the A factor enters as a broadcast
 * scalar, so there is no vector "K tail" to clean up, unlike the
 * element-wise design. m/n remainders use the same tile_end() bounds as
 * matmul_blocked.
 *
 * ---- alignment ----------------------------------------------------------
 * _mm256_loadu_si256 is an UNALIGNED load, so A and B tensor storage never
 * needs 32-byte alignment (the container walk in matmul_blocked.c has the
 * same property). The hot B reads come from the scratch allocated by
 * aligned_scratch(), which is 64-byte aligned (two 256-bit lines); the B
 * rows inside it are j_span bytes apart and therefore not necessarily
 * 32-aligned, hence aligned loads are deliberately not used. c_accum is a
 * plain stack array, so its 8-lane int32 folds are loadu/storeu too.
 *
 * ---- feature check ------------------------------------------------------
 * The SIMD code is guarded by #if defined(__AVX2__), which the compiler
 * defines only when AVX2 is actually enabled for this translation unit
 * (CMake passes -mavx2 for GCC/Clang, /arch:AVX2 in Release for MSVC --
 * see the per-source COMPILE_FLAGS in CMakeLists.txt). At runtime the
 * public entry additionally checks ie_has_avx2() (CPUID + OS XCR0, cached)
 * and runs a one-time hsum self-check; if AVX2 is unavailable or the check
 * fails, the kernel degrades to matmul_int8_blocked() (bit-identical, so
 * the fallback is invisible to callers except for speed).
 *
 * ---- profiling ----------------------------------------------------------
 * Building src/matmul_avx2.c with -DIE_AVX2_PROFILE adds a monotonic
 * wall-clock measurement around the compute loop and prints time + GOPS to
 * stderr once per call (same interface as -DIE_BLOCKED_PROFILE).
 */

#include "inference.h"
#include "matmul.h"

#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(IE_AVX2_PROFILE)
#include "ie_timer.h"
#endif

/* AVX2 processes 32 int8 elements per SIMD step (one 256-bit B load). */
#ifndef VWIDTH
#define VWIDTH 32
#endif

#if defined(__AVX2__)
#if VWIDTH != 32
#error "VWIDTH must be 32: one 256-bit load covers exactly 32 int8 elements"
#endif
#endif

/* ---- tunables: identical defaults/shared semantics with matmul_blocked --- */
#ifndef MC
#define MC 64
#endif
#ifndef KC
#define KC 512
#endif
#ifndef NC
#define NC 64
#endif

#ifndef IE_BLOCKED_L1_BYTES
#define IE_BLOCKED_L1_BYTES (32 * 1024)
#endif
#ifndef IE_BLOCKED_L2_BYTES
#define IE_BLOCKED_L2_BYTES (512 * 1024)
#endif

#if (MC < 1) || (KC < 1) || (NC < 1)
#error "MC, KC and NC must each be >= 1"
#endif

#define IE_BLOCKED_CACCUM_BYTES ((MC) * (NC) * 4)
#define IE_BLOCKED_TILE_BYTES   ((MC) * (KC) + (KC) * (NC) + IE_BLOCKED_CACCUM_BYTES)

#if IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES
#error "C_accum (MC*NC*4) exceeds documented L1 budget (IE_BLOCKED_L1_BYTES)"
#endif
#if IE_BLOCKED_CACCUM_BYTES > (32 * 1024)
#error "C_accum (MC*NC*4) exceeds the 32 KB stack-safety budget"
#endif
#if IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES
#error "tile working set ((MC+NC)*KC + MC*NC*4) exceeds documented L2 budget (IE_BLOCKED_L2_BYTES)"
#endif

#define I8_WARN(...) fprintf(stderr, "[matmul_avx2] " __VA_ARGS__)

/* round half away from zero; caller guarantees |x| < 2^31 */
static int round_away(float x)
{
    int f = (int)x;
    float frac = x - (float)f;
    if (frac < 0.0f) {
        frac = -frac;
    }
    if (frac >= 0.5f) {
        return f + (x < 0.0f ? -1 : 1);
    }
    return f;
}

/*
 * requantize a real value to int8 via `scale`: q = round(value / scale),
 * clamped to [-128, 127]. `clipped` counts every out-of-range rounded
 * value. Mirrors matmul_int8_scalar.c / matmul_blocked.c so all kernels
 * agree bit-for-bit.
 */
static int requant_int8(float value, float scale, int *clipped)
{
    float q = value / scale;
    if (q >= 127.5f) {
        *clipped += 1;
        return 127;
    }
    if (q <= -128.5f) {
        *clipped += 1;
        return -128;
    }
    return round_away(q);
}

/*
 * tile_end(start, step, limit) = min(start + step, limit), computed in
 * int64 so start + step can never overflow int when limit is near INT_MAX.
 * The result is <= limit <= INT_MAX, so the (int) cast is safe.
 */
static int tile_end(int start, int step, int limit)
{
    int64_t end = (int64_t)start + (int64_t)step;
    return (int)(end < (int64_t)limit ? end : limit);
}

/*
 * Allocate `bytes` and return a pointer aligned to 64 bytes (the cache
 * line assumption) in *out. Returns the original malloc'd pointer (which
 * must be passed to free()) or NULL on failure.
 */
static unsigned char *aligned_scratch(size_t bytes, int8_t **out)
{
    size_t total = bytes + 63;
    unsigned char *raw = (unsigned char *)malloc(total);
    if (raw == NULL) {
        *out = NULL;
        return NULL;
    }
    *out = (int8_t *)(void *)(raw + ((64 - ((size_t)(uintptr_t)raw & 63u)) & 63u));
    return raw;
}

#if defined(__AVX2__)

/* horizontal reduction: sum all 8 int32 lanes of v, returned as a scalar */
static int32_t hsum_epi32_avx2(__m256i v)
{
    __m128i v128 = _mm256_extracti128_si256(v, 1);
    v128 = _mm_add_epi32(v128, _mm256_castsi256_si128(v));
    v128 = _mm_hadd_epi32(v128, v128);
    v128 = _mm_hadd_epi32(v128, v128);
    return _mm_cvtsi128_si32(v128);
}

/*
 * One-time per-process check that this AVX2 build actually reduces a known
 * vector correctly before we trust it with real GEMM data. Guard against
 * (extremely rare) CPUs or compiler flags whose CPUID disagrees with
 * reality. Runs on the first call to matmul_int8_avx2().
 */
static int avx2_selftest(void)
{
    static int state = 0; /* 0 = unchecked, 1 = pass, -1 = fail */
    if (state == 0) {
        int32_t v[8];
        int32_t expected = 0;
        int i;
        for (i = 0; i < 8; i++) {
            v[i] = (int32_t)(i * 7 - 20); /* deliberately not a trivial sum */
            expected += v[i];
        }
        state = (hsum_epi32_avx2(_mm256_loadu_si256((const __m256i *)v)) ==
                 expected)
                    ? 1
                    : -1;
        if (state == -1) {
            I8_WARN("AVX2 self-check failed; using the blocked fallback\n");
        }
    }
    return state == 1;
}

/*
 * matmul_avx2_compute - SIMD core. Caller must have already validated the
 * config, tensor, and quantization parameters (ie_validate_blocked_gemm)
 * and confirmed ie_has_avx2() + avx2_selftest(). Same tiling and scratch
 * strategy as matmul_blocked.c, with the per-row inner loop replaced by the
 * VWIDTH=32 j-vectorized accumulation described in the file header.
 */
static int matmul_avx2_compute(tensor_t *A, tensor_t *B, tensor_t *C_out,
                               quantization_params_t *qA,
                               quantization_params_t *qB,
                               quantization_params_t *qC_out,
                               gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;
    int out_is_int8;
    int i, j, p, tail;
    int idx_c[2];
    int i_block, j_block, k_block;
    int i_span, j_span, p_span;
    int n_vec, tail0;
    unsigned char *raw_scratch = NULL;
    int8_t *a_block = NULL;
    int8_t *b_block = NULL;
    const int8_t *Ad, *Bd;
#if defined(IE_AVX2_PROFILE)
    uint64_t t0;
#endif

    /* defensive duplicate of the compile-time cache-budget checks */
    if (IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES ||
        IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES) {
        return -2;
    }

    out_is_int8 = (C_out->dtype == DTYPE_INT8);

    /* ---- allocate scratch and begin computation ---------------------- */
    raw_scratch = aligned_scratch((size_t)MC * (size_t)KC +
                                  (size_t)KC * (size_t)NC, &a_block);
    if (raw_scratch == NULL) {
        I8_WARN("out of memory for scratch (%d*%d + %d*%d bytes)\n",
                (int)MC, (int)KC, (int)KC, (int)NC);
        return -3;
    }
    b_block = a_block + (size_t)MC * (size_t)KC;

    Ad = (const int8_t *)A->data;
    Bd = (const int8_t *)B->data;

#if defined(IE_AVX2_PROFILE)
    t0 = ie_now_ns();
#endif

    for (i_block = 0; i_block < m; i_block += MC) {
        i_span = tile_end(i_block, MC, m) - i_block;
        for (j_block = 0; j_block < n; j_block += NC) {
            int32_t c_accum[MC][NC];

            j_span = tile_end(j_block, NC, n) - j_block;
            n_vec = j_span / VWIDTH;   /* full 32-column SIMD units      */
            tail0 = n_vec * VWIDTH;    /* first column of the scalar tail */

            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    c_accum[i][j] = 0;
                }
            }

            for (k_block = 0; k_block < k; k_block += KC) {
                p_span = tile_end(k_block, KC, k) - k_block;

                for (i = 0; i < i_span; i++) {
                    memcpy(&a_block[i * p_span],
                           &Ad[(i_block + i) * k + k_block], (size_t)p_span);
                }
                for (p = 0; p < p_span; p++) {
                    memcpy(&b_block[p * (size_t)j_span],
                           &Bd[(k_block + p) * (size_t)n + j_block],
                           (size_t)j_span);
                }

                /* j-vectorized k-accumulation over the preloaded chunk */
                for (i = 0; i < i_span; i++) {
                    int32_t *crow = &c_accum[i][0];
                    const int8_t *arow = &a_block[i * p_span];
                    __m256i acc[8];
                    int q;

                    /* seed the accumulators with the tile's partials */
                    for (q = 0; q < 4 * n_vec; q++) {
                        acc[q] = _mm256_loadu_si256(
                            (const __m256i *)&crow[q * 8]);
                    }

                    for (p = 0; p < p_span; p++) {
                        __m256i vav = _mm256_set1_epi16((short)arow[p]);
                        for (q = 0; q < n_vec; q++) {
                            const int8_t *brow =
                                &b_block[p * (size_t)j_span + q * VWIDTH];
                            __m256i vb = _mm256_loadu_si256(
                                (const __m256i *)brow);
                            __m256i vblo =
                                _mm256_cvtepi8_epi16(
                                    _mm256_castsi256_si128(vb));
                            __m256i vbhi =
                                _mm256_cvtepi8_epi16(
                                    _mm256_extracti128_si256(vb, 1));
                            __m256i plo = _mm256_mullo_epi16(vav, vblo);
                            __m256i phi = _mm256_mullo_epi16(vav, vbhi);

                            acc[4 * q + 0] = _mm256_add_epi32(
                                acc[4 * q + 0],
                                _mm256_cvtepi16_epi32(
                                    _mm256_castsi256_si128(plo)));
                            acc[4 * q + 1] = _mm256_add_epi32(
                                acc[4 * q + 1],
                                _mm256_cvtepi16_epi32(
                                    _mm256_extracti128_si256(plo, 1)));
                            acc[4 * q + 2] = _mm256_add_epi32(
                                acc[4 * q + 2],
                                _mm256_cvtepi16_epi32(
                                    _mm256_castsi256_si128(phi)));
                            acc[4 * q + 3] = _mm256_add_epi32(
                                acc[4 * q + 3],
                                _mm256_cvtepi16_epi32(
                                    _mm256_extracti128_si256(phi, 1)));
                        }
                        /* scalar tail: up to 31 int8 elements, exact */
                        for (tail = tail0; tail < j_span; tail++) {
                            crow[tail] += (int)arow[p] *
                                          (int)b_block[p * (size_t)j_span +
                                                       tail];
                        }
                    }

                    /* fold the 8-lane partials back into the tile */
                    for (q = 0; q < 4 * n_vec; q++) {
                        _mm256_storeu_si256((__m256i *)&crow[q * 8], acc[q]);
                    }
                }
            }

            /* store the finished tile: FP32 dequant or INT8 requant */
            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    float real = (float)c_accum[i][j] * qA->scale *
                                 qB->scale;

                    idx_c[0] = i_block + i;
                    idx_c[1] = j_block + j;
                    if (out_is_int8) {
                        int clipped = 0;
                        int q = requant_int8(real, qC_out->scale, &clipped);
                        if (clipped != 0) {
                            I8_WARN("C[%d][%d] = %.9g requantized to %d\n",
                                    idx_c[0], idx_c[1], real, q);
                        }
                        tensor_set_i8(C_out, idx_c, (int8_t)q);
                    } else {
                        tensor_set_f32(C_out, idx_c, real);
                    }
                }
            }
        }
    }

#if defined(IE_AVX2_PROFILE)
    {
        double sec = (double)(ie_now_ns() - t0) * 1e-9;
        double gops = (2.0 * (double)m * (double)n * (double)k) /
                      (sec * 1e9);
        fprintf(stderr,
                "[matmul_avx2] %d x %d x %d: %.3f ms, %.3f GOPS\n",
                m, n, k, sec * 1e3, gops);
    }
#endif

    free(raw_scratch);
    return 0;
}

#endif /* __AVX2__ */

/* ---- public API (features -> SIMD or fallback) --------------------------- */
int matmul_int8_avx2(tensor_t *A, tensor_t *B, tensor_t *C_out,
                     quantization_params_t *qA, quantization_params_t *qB,
                     quantization_params_t *qC_in,
                     quantization_params_t *qC_out,
                     gemm_config_t config)
{
    int rc;

    if (config.transposeA != 0 || config.transposeB != 0) {
        return matmul_int8_scalar(A, B, C_out, qA, qB, qC_in, qC_out, config);
    }

    rc = ie_validate_blocked_gemm(A, B, C_out, qA, qB, qC_in, qC_out, config);
    if (rc != 0) {
        return rc;
    }

#if defined(__AVX2__)
    if (ie_has_avx2() && avx2_selftest()) {
        return matmul_avx2_compute(A, B, C_out, qA, qB, qC_out, config);
    }
#endif

    /* portable fallback: bit-identical, just slower (see file header) */
    return matmul_int8_blocked(A, B, C_out, qA, qB, qC_in, qC_out, config);
}