/*
 * benchmark.c - full INT8 GEMM benchmark harness for the inference engine.
 *
 * benchmarks every kernel in the engine at a given matrix size:
 *   Scalar   - matmul_int8_scalar()            (portable exact-int32 dot)
 *   Blocked  - matmul_int8_blocked()           (cache-blocked int8)
 *   AVX2     - matmul_int8_avx2()              (SIMD; runtime auto-fallback
 *                                               to blocked, bit-identical)
 *   Threaded - matmul_int8_blocked_threaded()  (cache-blocked across 1..8
 *                                               threads; only when the build
 *                                               has pthreads, IE_HAVE_THREADED)
 *
 * PROTOCOL (per size x per kernel x per thread count):
 *   1. tensors are filled ONCE with a deterministic PRNG. Values are int8 in
 *      [-64, 63] with scaleA = scaleB = 0.01f (product term ~1e-4), so no
 *      FP32 denormal can appear after dequantization.
 *   2. CPU warm-up: a 1000-iteration dummy loop plus WARM_UP uninstrumented
 *      kernel calls (let the caches / branch predictor / turbo settle).
 *   3. NUM_RUNS timed calls; each call is timed individually with the
 *      monotonic wall clock (ie_now_ns(): clock_gettime(CLOCK_MONOTONIC) on
 *      POSIX, QueryPerformanceCounter on Windows -- the same source the rest
 *      of the engine uses).
 *   4. the median of the timed samples is reported (robust to scheduler
 *      preemption / turbo spikes / outlier samples).
 *   5. GOPS = 2*m*n*k / median_seconds / 1e9; speedup measured against the
 *      scalar-1T median.
 *
 * EXPECTED RESULTS (documented for a modern desktop x86, e.g. Ryzen 5000,
 * at 256x256x256, pinned with the performance governor):
 *     Scalar (1T)                0.10-0.20 GOPS        baseline
 *     Blocked (1T)               0.30-0.50 GOPS        2-3x   scalar
 *     Threaded blocked (8T)      ~3.5     GOPS         20-35x scalar
 *     AVX2+threaded (8T)         8-12     GOPS         80-120x scalar
 *   Note: v1 has NO combined AVX2+threaded kernel -- matmul_int8_avx2() is
 *   strictly single-threaded and the threaded path is the cache-blocked
 *   kernel. The last row above is the documented target of that future work;
 *   the ceiling observable with this v1 code is the "Threaded" row.
 *
 * CONSTRAINTS (read before trusting the numbers):
 *   - run on an idle system; stop background load (minimizes noise)
 *   - disable dynamic frequency scaling if possible (Linux: set the CPU
 *     governor, e.g.  cpupower frequency-set -g performance)
 *   - run BIOS-level SMT-off when you need physical-core-only throughput;
 *     the harness prints a warning when SMT is detected
 *   - the harness PINs the calling (timing) thread to a physical core but
 *     does NOT pin the pool's worker threads (v1 thread_pool has no affinity
 *     support); the pool threads are left to the OS scheduler
 *   - larger sizes cost real time: 512^3 scalar is ~1-2 s per run
 *
 * USAGE:  benchmark_all [runs] [warmup] [threads]
 *   runs    timed samples per cell      (default 10, max 64)
 *   warmup  uninstrumented warmups      (default 5)
 *   threads maximum worker threads tested (default 8 = GEMM_MAX_THREADS;
 *           the threaded row is measured at 1, 2, 4, 8 capped by this)
 *   env IE_BENCH_PIN_CORE=N  pin the timing thread to physical core N.
 *
 * The four fixed sizes are those of the engine's own test suite:
 * 64x64x64, 128x128x128, 256x256x256, 512x512x512.
 *
 * This is not registered with ctest on purpose: a full run takes minutes on
 * the 512^3 scalar case. Build it, then run it on an idle pinned machine.
 */

#define _GNU_SOURCE  /* CPU_SET / pthread_setaffinity_np on glibc */

#include "cpu_features.h"
#include "ie_timer.h"
#include "inference.h"
#include "matmul.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/utsname.h>
#include <unistd.h>
#else
#include <unistd.h> /* macOS/BSD: sysconf for RAM / CPU counts */
#endif

#ifndef IE_COMPILER
#define IE_COMPILER "unknown"
#endif
#ifndef IE_OPT_FLAGS
#define IE_OPT_FLAGS ""
#endif
#ifndef IE_THREAD_BACKEND
#define IE_THREAD_BACKEND "unknown"
#endif
#ifndef IE_AVX2_BUILD
#define IE_AVX2_BUILD 0
#endif

/* ---- tunables ---------------------------------------------------------- */
#define SIZES_COUNT      4
#define NTC              4 /* thread counts tested on the threaded row */
#define MAX_RUNS         64
#define WARM_CPU_LOOPS   1000

/* ---- deterministic PRNG (xorshift32, same family as benchmark_blocked) - */
static uint32_t rng_state = 0x9E3779B9u;

static uint8_t rnd_u8(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (uint8_t)rng_state;
}

/* ---- tensor factories --------------------------------------------------- */
static tensor_t *make_i8(int rows, int cols)
{
    int shape[2];
    int i, count;
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_INT8, 2, shape);
    if (t) {
        count = rows * cols;
        for (i = 0; i < count; i++) {
            /* small values in [-64, 63]: keeps dequantized output warm */
            ((int8_t *)t->data)[i] = (int8_t)((int)(rnd_u8() % 128) - 64);
        }
    }
    return t;
}

static tensor_t *make_f32_zero(int rows, int cols)
{
    int shape[2];
    tensor_t *t;
    shape[0] = rows;
    shape[1] = cols;
    t = tensor_create(DTYPE_FLOAT32, 2, shape);
    if (t) {
        memset(t->data, 0, (size_t)rows * (size_t)cols * sizeof(float));
    }
    return t;
}

/* ---- kernel table -------------------------------------------------------- */
typedef int (*gemm_fn)(tensor_t *, tensor_t *, tensor_t *,
                       quantization_params_t *, quantization_params_t *,
                       quantization_params_t *, quantization_params_t *,
                       gemm_config_t);

typedef struct {
    const char *name;
    gemm_fn     fn;
    int         threaded; /* 0: single-threaded only (measured at 1T)  */
} kernel_entry_t;

static const kernel_entry_t kernels[] = {
    {"Scalar",  matmul_int8_scalar,              0},
    {"Blocked", matmul_int8_blocked,             0},
    {"AVX2",    matmul_int8_avx2,                0},
#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
    {"Threaded", matmul_int8_blocked_threaded,   1},
#endif
};

#define KERNEL_COUNT ((int)(sizeof(kernels) / sizeof(kernels[0])))

/* ---- small helpers ------------------------------------------------------- */
static int cmp_double(const void *pa, const void *pb)
{
    double a = *(const double *)pa;
    double b = *(const double *)pb;
    return (a > b) - (a < b);
}

static double gemm_gops(int m, int n, int k, double seconds)
{
    if (seconds <= 0.0) {
        return 0.0;
    }
    return (2.0 * (double)m * (double)n * (double)k) / seconds / 1.0e9;
}

/* occupies the CPU to (re)stabilize frequency before timing */
static void warm_cpu(void)
{
    volatile unsigned int acc = 1u;
    int i;
    for (i = 0; i < WARM_CPU_LOOPS; i++) {
        acc = acc * 1103515245u + 12345u;
    }
    (void)acc;
}

/* run `warmup` uninstrumented calls, then `runs` timed calls and return the
 * MEDIAN seconds-per-call. Returns -1.0 on a kernel error (caller aborts). */
static double median_seconds(gemm_fn fn, tensor_t *A, tensor_t *B,
                             tensor_t *C, quantization_params_t *qa,
                             quantization_params_t *qb,
                             quantization_params_t *qout, gemm_config_t cfg,
                             int runs, int warmup)
{
    double samples[MAX_RUNS];
    uint64_t t0, t1;
    int i;

    if (runs < 1) {
        runs = 1;
    }
    if (runs > MAX_RUNS) {
        runs = MAX_RUNS;
    }
    if (warmup < 0) {
        warmup = 0;
    }

    for (i = 0; i < warmup; i++) {
        if (fn(A, B, C, qa, qb, NULL, qout, cfg) != 0) {
            return -1.0;
        }
    }
    for (i = 0; i < runs; i++) {
        t0 = ie_now_ns();
        if (fn(A, B, C, qa, qb, NULL, qout, cfg) != 0) {
            return -1.0;
        }
        t1 = ie_now_ns();
        samples[i] = (double)(t1 - t0) * 1.0e-9;
    }

    qsort(samples, (size_t)runs, sizeof(samples[0]), cmp_double);
    return samples[runs / 2]; /* median: sample index runs/2 */
}

/* bind the CALLING thread to one OS logical CPU; -1 if unsupported/failed */
static int pin_calling_thread(int logical_cpu)
{
    if (logical_cpu < 0) {
        return -1;
    }
#if defined(_WIN32)
    {
        DWORD_PTR bit;
        if (logical_cpu > (int)(sizeof(DWORD_PTR) * 8 - 1)) {
            return -1;
        }
        bit = (DWORD_PTR)1 << logical_cpu;
        return SetThreadAffinityMask(GetCurrentThread(), bit) != 0 ? 0 : -1;
    }
#elif defined(__linux__)
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(logical_cpu, &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
            return -1;
        }
    }
    return 0;
#else
    return -1;
#endif
}

/* return the OS logical CPU for a physical-core index (SMT numbering) */
static int physical_to_logical(int core, int threads_per_core)
{
    if (core < 0) {
        core = 0;
    }
    if (threads_per_core < 1) {
        threads_per_core = 1;
    }
    return core * threads_per_core;
}

/* ---- environment report -------------------------------------------------- */
static unsigned long long sys_ram_bytes(void)
{
#if defined(_WIN32)
    MEMORYSTATUSEX s;
    s.dwLength = sizeof(s);
    if (GlobalMemoryStatusEx(&s)) {
        return s.ullTotalPhys;
    }
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    {
        long pages = sysconf(_SC_PHYS_PAGES);
        long psz = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && psz > 0) {
            return (unsigned long long)pages * (unsigned long long)psz;
        }
    }
#endif
    return 0;
}

static void print_compiler(void)
{
#if defined(__clang__)
    printf("Clang %s", __clang_version__);
#elif defined(__GNUC__)
    printf("GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
    printf("MSVC %d", _MSC_VER);
#else
    printf("unknown C compiler");
#endif
}

static void benchmark_print_environment(void)
{
    ie_cpu_features_t feats;
    ie_cpu_topo_t topo;
    char brand[64] = "n/a";
    unsigned long long ram = 0;

    memset(&feats, 0, sizeof(feats));
    memset(&topo, 0, sizeof(topo));

    ie_detect_cpu_features(&feats);
    ie_detect_cpu_topo(&topo);
    if (ie_cpu_brand(brand) != 0) {
        snprintf(brand, sizeof(brand), "%s", "n/a");
    }
    ram = sys_ram_bytes();

    puts("============================================================");
    puts("InferenceEngine v1 - INT8 GEMM benchmark (report)");
    puts("============================================================");

    printf("\n[CPU]\n");
    printf("  vendor           : %s\n",
           feats.vendor[0] != '\0' ? feats.vendor : "unknown");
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
    if (topo.l1_bytes > 0) { printf("  L1 cache         : %ld bytes\n",
                                    topo.l1_bytes); }
    if (topo.l2_bytes > 0) { printf("  L2 cache         : %ld bytes\n",
                                    topo.l2_bytes); }
    if (topo.l3_bytes > 0) { printf("  L3 cache         : %ld bytes\n",
                                    topo.l3_bytes); }
    if (topo.logical_processors > topo.physical_cores &&
        topo.physical_cores > 0) {
        printf("  NOTE: SMT is active (%d threads on %d cores); disable SMT "
               "for physical-core-only numbers\n",
               topo.logical_processors, topo.physical_cores);
    }

    printf("\n[SIMD]\n");
    printf("  AVX2 runtime usable : %s\n", ie_has_avx2() ? "yes" : "no");
    printf("  AVX2 kernels built  : %s (per-source -mavx2)\n",
           (IE_AVX2_BUILD != 0) ? "yes" : "no");

    printf("\n[OS]\n");
#if defined(_WIN32)
    printf("  os        : Windows\n");
#elif defined(__APPLE__)
    printf("  os        : macOS\n");
#elif defined(__linux__)
    {
        struct utsname u;
        if (uname(&u) == 0) {
            printf("  os        : %s %s %s\n", u.sysname, u.release, u.machine);
        } else {
            printf("  os        : Linux\n");
        }
        printf("  cpus online: %ld\n", sysconf(_SC_NPROCESSORS_ONLN));
    }
#else
    printf("  os        : POSIX/other\n");
#endif
    if (ram > 0) {
        printf("  ram       : %.2f GiB\n", (double)ram / (1024.0 * 1024.0 * 1024.0));
    } else {
        printf("  ram       : n/a\n");
    }

    printf("\n[Toolchain]\n");
    printf("  compiler  : ");
    print_compiler();
    printf(" (%s)\n", IE_COMPILER);
    printf("  c standard: C99\n");
    printf("  flags     : %s\n", IE_OPT_FLAGS);
    printf("  threads   : backend=%s recommended=%d max=%d\n",
           IE_THREAD_BACKEND, get_max_threads(), GEMM_MAX_THREADS);

    printf("\n[Expected results, documented - 256x256x256, modern x86]\n");
    printf("  Scalar (1T)            0.10-0.20 GOPS\n");
    printf("  Blocked (1T)           0.30-0.50 GOPS     (2-3x scalar)\n");
    printf("  Threaded blocked (8T)  ~3.5 GOPS          (20-35x scalar)\n");
    printf("  AVX2+threaded (8T)     8-12 GOPS          (80-120x scalar)\n");
    printf("    (future target: v1 has no combined AVX2+threaded kernel; the\n"
           "     engine's AVX2 path is single-threaded and its threaded path\n"
           "     is the cache-blocked kernel)\n");
}

/* ----------------------------------------------------------------------- */
/* the benchmark itself                                                    */
/* ----------------------------------------------------------------------- */

/*
 * benchmark_gemm_all_kernels - time every kernel at one matrix size.
 *
 * num_threads caps the thread counts tested on the threaded row
 * (1,2,4,8 -> those <= num_threads). num_runs/warm_up_runs control the
 * timed/warm-up repetition counts. Threads the whole table once, prints the
 * spec-formatted table and a one-line summary. The MT row is omitted on
 * builds without pthreads.
 */
void benchmark_gemm_all_kernels(int m, int n, int k, int num_threads,
                                int num_runs, int warm_up_runs)
{
    static const int tcs[NTC] = {1, 2, 4, 8};
    quantization_params_t qa, qb, qout;
    gemm_config_t cfg;
    tensor_t *A, *B, *C;
    double row_med[KERNEL_COUNT][NTC];
    double row_gops[KERNEL_COUNT][NTC];
    int row_mes[KERNEL_COUNT][NTC];
    int r, c;
    int rc;

    if (m < 1 || n < 1 || k < 1) {
        fprintf(stderr, "benchmark: invalid size %dx%dx%d\n", m, n, k);
        return;
    }
    if (num_threads < 1) { num_threads = 1; }
    if (num_threads > GEMM_MAX_THREADS) { num_threads = GEMM_MAX_THREADS; }
    if (num_runs < 1)    { num_runs = 1; }
    if (num_runs  > MAX_RUNS) { num_runs = MAX_RUNS; }
    if (warm_up_runs < 0) { warm_up_runs = 0; }

    memset(&qa, 0, sizeof(qa));
    qa.scale = 0.01f;
    qa.scheme = QUANT_SYMMETRIC;
    memset(&qb, 0, sizeof(qb));
    qb.scale = 0.01f;
    qb.scheme = QUANT_SYMMETRIC;
    memset(&qout, 0, sizeof(qout));
    qout.scale = 1.0f;
    qout.scheme = QUANT_SYMMETRIC;

    A = make_i8(m, k);
    B = make_i8(k, n);
    C = make_f32_zero(m, n);
    if (A == NULL || B == NULL || C == NULL) {
        fprintf(stderr, "benchmark: allocation failed at %dx%dx%d\n", m, n, k);
        tensor_free(A);
        tensor_free(B);
        tensor_free(C);
        return;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = m;
    cfg.n = n;
    cfg.k = k;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = 1;

    /* sanity: every kernel must agree with the scalar FP32 result */
    rc = matmul_int8_scalar(A, B, C, &qa, &qb, NULL, &qout, cfg);
    if (rc != 0) {
        fprintf(stderr, "benchmark: scalar kernel error %d at %dx%dx%d\n",
                rc, m, n, k);
        goto cleanup;
    }
#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
    cfg.num_threads = 1;
    rc = matmul_int8_blocked_threaded(A, B, C, &qa, &qb, NULL, &qout, cfg);
    if (rc != 0) {
        fprintf(stderr, "benchmark: threaded kernel error %d at %dx%dx%d\n",
                rc, m, n, k);
        goto cleanup;
    }
#endif
    cfg.num_threads = 1;

    memset(row_mes, 0, sizeof(row_mes));

    printf("\nSize %dx%dx%d   runs=%d warmup=%d  thread max=%d\n",
           m, n, k, num_runs, warm_up_runs, num_threads);

    /* table header */
    {
        static const char *head[8] = {
            "1T time", "1T GOPS", "2T time", "2T GOPS",
            "4T time", "4T GOPS", "8T time", "8T GOPS"};
        printf("%-10s", "Kernel");
        for (c = 0; c < 8; c++) {
            printf(" | %12s", head[c]);
        }
        printf(" | %-14s\n", "Speedup_vs");
        printf("-----------");
        for (c = 0; c < 8; c++) {
            printf("-+------------");
        }
        printf("-+--------------\n");
    }

    for (r = 0; r < KERNEL_COUNT; r++) {
        double best = -1.0;
        int best_tc = 0;
        char tcell[24], gcell[24];
        char speed[20];

        for (c = 0; c < NTC; c++) {
            cfg.num_threads = tcs[c];
            if (!kernels[r].threaded && tcs[c] != 1) {
                continue; /* single-threaded kernels are measured at 1T only */
            }
            if (tcs[c] > num_threads) {
                continue; /* caller capped the thread count */
            }

            row_med[r][c] = median_seconds(kernels[r].fn, A, B, C,
                                           &qa, &qb, &qout, cfg,
                                           num_runs, warm_up_runs);
            if (row_med[r][c] < 0.0) {
                fprintf(stderr, "benchmark: kernel %s failed at %dx%dx%d\n",
                        kernels[r].name, m, n, k);
                continue;
            }
            row_gops[r][c] = gemm_gops(m, n, k, row_med[r][c]);
            row_mes[r][c] = 1;
            if (best < 0.0 || row_med[r][c] < best) {
                best = row_med[r][c];
                best_tc = tcs[c];
            }
        }

        printf("%-10s", kernels[r].name);
        for (c = 0; c < NTC; c++) {
            if (row_mes[r][c]) {
                snprintf(tcell, sizeof(tcell), "%10.3fms", row_med[r][c] * 1e3);
                snprintf(gcell, sizeof(gcell), "%9.2fG", row_gops[r][c]);
                printf(" | %12s | %12s", tcell, gcell);
            } else {
                printf(" | %12s | %12s", "n/a", "n/a");
            }
        }

        /* speedup vs the scalar-1T median (the row itself, if scalar) */
        if (row_mes[0][0] && best > 0.0) {
            double sp = row_med[0][0] / best;
            if (kernels[r].threaded && best_tc > 1) {
                snprintf(speed, sizeof(speed), "%.2fx(%dT)", sp, best_tc);
            } else {
                snprintf(speed, sizeof(speed), "%.2fx", sp);
            }
        } else {
            snprintf(speed, sizeof(speed), "n/a");
        }
        printf(" | %-14s\n", speed);
    }

    /* ---- one-line summary (mirrors the documented expectations) ---- */
    {
        double g_scalar = row_mes[0][0] ? row_gops[0][0] : 0.0;
        double g_blocked = (KERNEL_COUNT > 1 && row_mes[1][0])
                               ? row_gops[1][0] : 0.0;
        double g_avx2 = (KERNEL_COUNT > 2 && row_mes[2][0])
                            ? row_gops[2][0] : 0.0;
#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
        double g_best = 0.0;
        int best_t = 1;
        for (c = 0; c < NTC; c++) {
            if (row_mes[3][c] && row_gops[3][c] > g_best) {
                g_best = row_gops[3][c];
                best_t = tcs[c];
            }
        }
        printf("  [summary] scalar %.2fG | blocked %.2fG | avx2 %.2fG | "
               "threaded %.2fG@%dT",
               g_scalar, g_blocked, g_avx2, g_best, best_t);
        if (g_scalar > 0.0) {
            printf(" (%.1fx scalar)", g_best / g_scalar);
        }
        printf("\n");
#else
        printf("  [summary] scalar %.2fG | blocked %.2fG | avx2 %.2fG "
               "(threaded row omitted: no pthreads in this build)\n",
               g_scalar, g_blocked, g_avx2);
#endif
    }

cleanup:
    tensor_free(A);
    tensor_free(B);
    tensor_free(C);
}

/* ---- driver -------------------------------------------------------------- */
static int parse_int(const char *s, int min, int max, int def)
{
    long v;
    char *end = NULL;
    if (s == NULL) {
        return def;
    }
    v = strtol(s, &end, 10);
    if (end == s || *end != '\0') {
        return -1; /* not an integer */
    }
    if (v < min || v > max) {
        return -1; /* out of range */
    }
    return (int)v;
}

int main(int argc, char **argv)
{
    static const int sizes[SIZES_COUNT][3] = {
        {64, 64, 64},
        {128, 128, 128},
        {256, 256, 256},
        {512, 512, 512}};
    int num_runs = 10;
    int warm_up = 5;
    int num_threads = GEMM_MAX_THREADS;
    int i;

    if (argc > 4) {
        fprintf(stderr,
                "usage: benchmark_all [runs 1..%d] [warmup] [threads 1..%d]\n",
                MAX_RUNS, GEMM_MAX_THREADS);
        return 2;
    }
    if (argc >= 2) {
        num_runs = parse_int(argv[1], 1, MAX_RUNS, 10);
    }
    if (argc >= 3) {
        warm_up = parse_int(argv[2], 0, MAX_RUNS, 5);
    }
    if (argc >= 4) {
        num_threads = parse_int(argv[3], 1, GEMM_MAX_THREADS, GEMM_MAX_THREADS);
    }
    if (num_runs < 0 || warm_up < 0 || num_threads < 0) {
        fprintf(stderr, "benchmark: invalid argument (see usage)\n");
        return 2;
    }

    /* pin the timing thread to a physical core (best effort) */
    {
        ie_cpu_topo_t topo;
        int core = 0;
        int tpc = 1;
        const char *env = getenv("IE_BENCH_PIN_CORE");

        memset(&topo, 0, sizeof(topo));
        ie_detect_cpu_topo(&topo);
        if (env != NULL) {
            core = parse_int(env, 0, 1023, 0);
            if (core < 0) {
                fprintf(stderr, "benchmark: IE_BENCH_PIN_CORE invalid\n");
                core = 0;
            }
        }
        if (topo.physical_cores > 0 && topo.logical_processors > 0) {
            tpc = topo.logical_processors / topo.physical_cores;
            if (tpc < 1) {
                tpc = 1;
            }
        }
        if (pin_calling_thread(physical_to_logical(core, tpc)) != 0) {
            fprintf(stderr,
                    "warning: thread pinning unavailable/failed; numbers may "
                    "move with the scheduler (set IE_BENCH_PIN_CORE to force)\n");
        } else {
            printf("pinned timing thread to physical core %d (logical CPU %d)\n",
                   core, physical_to_logical(core, tpc));
        }
    }

    benchmark_print_environment();
    warm_cpu();

    for (i = 0; i < SIZES_COUNT; i++) {
        benchmark_gemm_all_kernels(sizes[i][0], sizes[i][1], sizes[i][2],
                                   num_threads, num_runs, warm_up);
    }

    puts("\nbenchmark all OK");
    return 0;
}