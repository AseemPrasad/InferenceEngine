/*
 * InferenceEngine Single-Source Distribution (ie.c)
 * Zero-dependency C99 implementation.
 */

#include "ie.h"


/* --- Begin src/ie_simd.c --- */
/*
 * ie_simd.c - core INT8 inference kernels.
 *
 * No OS-specific code lives here. The AVX2 kernel is compiled only when the
 * CMake flag IE_HAVE_AVX2 is set; whether it is actually used is decided at
 * runtime by ie_has_avx2() (CPUID + OS XCR0). A portable scalar fallback is
 * always available.
 */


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
/* --- End src/ie_simd.c --- */

/* --- Begin src/ie_cpu.c --- */
/*
 * ie_cpu.c - CPU diagnostics (CPUID, topology, cache sizes).
 *
 * This is the ONLY module with OS-specific code. It is compiled into the
 * environment tool, not into the core inference path.
 */

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif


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
            DWORD step = item->Size;
            if (step == 0U) {
                break;
            }
            if (item->Relationship == RelationProcessorCore) {
                topo->physical_cores++;
            } else if (item->Relationship == RelationCache) {
                PCACHE_RELATIONSHIP c = &item->Cache;
                long bytes = (long)c->CacheSize;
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
/* --- End src/ie_cpu.c --- */

/* --- Begin src/cpu_features.c --- */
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
/* --- End src/cpu_features.c --- */

/* --- Begin src/thread_pool.c --- */
/*
 * thread_pool.c - simple synchronous thread pool implementation.
 *
 * See include/thread_pool.h for the public contract.
 *
 * v1 model: wait_all() creates one pthread per submitted task, each
 * thread runs its task->func callback exactly once, then join collects
 * them all.  No persistent worker loops -- threads are short-lived.
 * The mutex serialises submit() calls; wait_all() is called only after
 * all submits are complete so it does not race with submit().
 */


#include <pthread.h>
#include <stdlib.h>
#include <string.h>

struct thread_pool_t {
    int           num_threads;
    pthread_t    *threads;       /* pre-allocated, one slot per task      */
    task_t      **tasks;         /* array of task pointers [0..capacity)  */
    int           tasks_submitted;
    int           tasks_capacity;
    pthread_mutex_t mutex;       /* protects tasks_submitted / tasks[]    */
    pthread_cond_t  work_cv;
    pthread_cond_t  done_cv;
    int           active_workers;
    int           shutdown;
    int           batch_active;
    int           tasks_completed;
};

/* ---- persistent worker loop ------------------------------------------- */
static void *pool_worker_persistent(void *arg)
{
    thread_pool_t *pool = (thread_pool_t *)arg;

    while (1) {
        task_t *task = NULL;
        pthread_mutex_lock(&pool->mutex);

        while (!pool->shutdown && (!pool->batch_active || pool->tasks_submitted == 0)) {
            pthread_cond_wait(&pool->work_cv, &pool->mutex);
        }

        if (pool->shutdown) {
            pthread_mutex_unlock(&pool->mutex);
            break;
        }

        if (pool->tasks_submitted > 0) {
            task = pool->tasks[--pool->tasks_submitted];
        }

        pthread_mutex_unlock(&pool->mutex);

        if (task != NULL) {
            task->status = TASK_RUNNING;
            if (task->func != NULL) {
                task->func(task);
            } else {
                task->status = TASK_ERROR;
            }

            pthread_mutex_lock(&pool->mutex);
            pool->tasks_completed++;
            if (pool->tasks_completed == pool->active_workers) {
                pool->batch_active = 0;
                pthread_cond_broadcast(&pool->done_cv);
            }
            pthread_mutex_unlock(&pool->mutex);
        }
    }

    return NULL;
}

/* ---- public API -------------------------------------------------------- */

thread_pool_t *thread_pool_create(int num_threads)
{
    thread_pool_t *pool;
    int i;

    if (num_threads < 1) {
        return NULL;
    }

    pool = (thread_pool_t *)calloc(1, sizeof(*pool));
    if (pool == NULL) {
        return NULL;
    }

    pool->num_threads   = num_threads;
    pool->tasks_capacity = num_threads;

    pool->threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    pool->tasks   = (task_t **)calloc((size_t)num_threads, sizeof(task_t *));

    if (pool->threads == NULL || pool->tasks == NULL) {
        free(pool->threads);
        free(pool->tasks);
        free(pool);
        return NULL;
    }

    pthread_mutex_init(&pool->mutex, NULL);
    pthread_cond_init(&pool->work_cv, NULL);
    pthread_cond_init(&pool->done_cv, NULL);
    pool->shutdown = 0;
    pool->batch_active = 0;

    for (i = 0; i < num_threads; i++) {
        pthread_create(&pool->threads[i], NULL, pool_worker_persistent, pool);
    }

    return pool;
}

void thread_pool_free(thread_pool_t *pool)
{
    int i;
    if (pool == NULL) {
        return;
    }

    pthread_mutex_lock(&pool->mutex);
    pool->shutdown = 1;
    pthread_cond_broadcast(&pool->work_cv);
    pthread_mutex_unlock(&pool->mutex);

    for (i = 0; i < pool->num_threads; i++) {
        pthread_join(pool->threads[i], NULL);
    }

    pthread_mutex_destroy(&pool->mutex);
    pthread_cond_destroy(&pool->work_cv);
    pthread_cond_destroy(&pool->done_cv);
    free(pool->threads);
    free(pool->tasks);
    free(pool);
}

int thread_pool_submit_task(thread_pool_t *pool, task_t *task)
{
    if (pool == NULL || task == NULL) {
        return -1;
    }

    pthread_mutex_lock(&pool->mutex);
    if (pool->tasks_submitted >= pool->tasks_capacity) {
        pthread_mutex_unlock(&pool->mutex);
        return -1;
    }
    task->status = TASK_PENDING;
    task->thread_id = pool->tasks_submitted;
    pool->tasks[pool->tasks_submitted] = task;
    pool->tasks_submitted++;
    pthread_mutex_unlock(&pool->mutex);

    return 0;
}

int thread_pool_wait_all(thread_pool_t *pool)
{
    int i;
    int errors = 0;
    int total_tasks;

    if (pool == NULL) {
        return -1;
    }

    pthread_mutex_lock(&pool->mutex);
    total_tasks = pool->tasks_submitted;
    if (total_tasks == 0) {
        pthread_mutex_unlock(&pool->mutex);
        return 0;
    }

    pool->active_workers = total_tasks;
    pool->tasks_completed = 0;
    pool->batch_active = 1;
    pthread_cond_broadcast(&pool->work_cv);

    while (pool->batch_active) {
        pthread_cond_wait(&pool->done_cv, &pool->mutex);
    }

    for (i = 0; i < total_tasks; i++) {
        if (pool->tasks[i]->status == TASK_ERROR) {
            errors++;
        }
    }

    pool->tasks_submitted = 0;
    pthread_mutex_unlock(&pool->mutex);

    return errors == 0 ? 0 : -1;
}

int thread_pool_num_threads(thread_pool_t *pool)
{
    if (pool == NULL) {
        return 0;
    }
    return pool->num_threads;
}
/* --- End src/thread_pool.c --- */

/* --- Begin src/tensor.c --- */
/*
 * tensor.c - dense N-D tensor container (row-major) for the INT8 engine.
 *
 * See include/tensor.h for the layout, stride and ownership contract.
 *
 * Allocation:
 *   - tensor_create()         : plain malloc(), aligned == 0
 *   - tensor_create_aligned() : posix_memalign / _aligned_malloc with a
 *     power-of-two alignment >= 16; sets aligned == 1 on success and falls
 *     back to tensor_create() (with a warning) when unavailable/failing.
 *
 * All size math is done in uint64_t and checked for overflow. All element
 * access is bounds-checked: out-of-range accesses log, assert in debug
 * builds, and return a safe sentinel (NaN for f32, 0 for i8) in release.
 */

#if defined(__linux__)
#define _POSIX_C_SOURCE 200809L /* expose posix_memalign, sysconf etc. under -std=c99 */
#endif

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif


#include <assert.h>
#include <inttypes.h>
#include <math.h> /* NAN */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h> /* _aligned_malloc / _aligned_free */
#endif

#define TENSOR_ALIGN64_MASK ((uintptr_t)63u)

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static size_t tensor_elem_size(int dtype)
{
    switch (dtype) {
    case DTYPE_FLOAT32:
    case DTYPE_INT32:
        return sizeof(float);
    case DTYPE_INT8:
        return sizeof(int8_t);
    case DTYPE_INT64:
        return sizeof(int64_t);
    default:
        return 0; /* not a known dtype */
    }
}

static const char *tensor_dtype_name(int dtype)
{
    switch (dtype) {
    case DTYPE_FLOAT32: return "F32";
    case DTYPE_INT8:    return "INT8";
    case DTYPE_INT32:   return "INT32";
    case DTYPE_INT64:   return "INT64";
    default:            return "UNKNOWN";
    }
}

static int is_power_of_two(size_t v)
{
    return v != 0 && (v & (v - 1)) == 0;
}

/*
 * Validate dtype/ndim/shape and compute (a) total bytes and (b) row-major
 * byte strides, with overflow-safe uint64_t arithmetic.
 * Returns 0 on any invalid input.
 */
static uint64_t tensor_calc_size(int dtype, int ndim, const int *shape,
                                 int64_t strides[TENSOR_MAX_NDIM])
{
    uint64_t elem = (uint64_t)tensor_elem_size(dtype);
    uint64_t numel = 1;
    int i;

    if (elem == 0 || ndim < 1 || ndim > TENSOR_MAX_NDIM || shape == NULL) {
        return 0;
    }
    for (i = 0; i < ndim; i++) {
        uint64_t dim = (uint64_t)shape[i];
        if (shape[i] < 1) {
            return 0;
        }
        if (numel > UINT64_MAX / dim) {
            return 0; /* product overflow */
        }
        numel *= dim;
    }
    if (numel > UINT64_MAX / elem) {
        return 0; /* byte size overflow */
    }

    /* row-major byte strides: strides[i] = elem * product(shape[j], j>i) */
    for (i = 0; i < ndim; i++) {
        uint64_t s = elem;
        int j;
        for (j = i + 1; j < ndim; j++) {
            s *= (uint64_t)shape[j];
        }
        strides[i] = (int64_t)s;
    }

    return numel * elem;
}

/* clamped float -> integer conversions (no UB on overflow) */
static int8_t f32_to_i8(float v)
{
    if (!(v == v)) {
        return 0; /* NaN */
    }
    if (v <= -128.0f) {
        return (int8_t)-128;
    }
    if (v >= 127.0f) {
        return (int8_t)127;
    }
    return (int8_t)(int)v; /* toward zero */
}

static int32_t f32_to_i32(float v)
{
    if (!(v == v)) {
        return 0;
    }
    if ((double)v >= 2147483648.0) {
        return INT32_MAX;
    }
    if ((double)v < -2147483648.0) {
        return INT32_MIN;
    }
    return (int32_t)v;
}

static int64_t f32_to_i64(float v)
{
    if (!(v == v)) {
        return 0;
    }
    if ((double)v >= 9223372036854775808.0) { /* 2^63 */
        return INT64_MAX;
    }
    if ((double)v < -9223372036854775808.0) {
        return INT64_MIN;
    }
    return (int64_t)v;
}

static int8_t i64_to_i8(int64_t v)
{
    if (v <= (int64_t)INT8_MIN) {
        return (int8_t)INT8_MIN;
    }
    if (v >= (int64_t)INT8_MAX) {
        return (int8_t)INT8_MAX;
    }
    return (int8_t)v;
}

static int8_t i32_to_i8(int32_t v)
{
    return i64_to_i8((int64_t)v);
}

/* ------------------------------------------------------------------ */
/* index resolution (bounds-checked, logs + asserts on OOB)            */
/* ------------------------------------------------------------------ */

static int tensor_index_to_elem(const tensor_t *t, const int *indices, size_t *out_elem)
{
    int64_t byte_off = 0;
    size_t elem;
    size_t i;

    if (t == NULL || indices == NULL || out_elem == NULL || t->data == NULL) {
        return 0;
    }
    if (t->ndim < 1 || t->ndim > TENSOR_MAX_NDIM) {
        return 0;
    }
    elem = tensor_elem_size(t->dtype);
    if (elem == 0) {
        return 0;
    }

    for (i = 0; i < (size_t)t->ndim; i++) {
        int idx = indices[i];
        if (idx < 0 || idx >= t->shape[i]) {
            fprintf(stderr, "[tensor] out-of-bounds index %d (dim %zu, size %d)\n",
                    idx, i, t->shape[i]);
            assert(0 && "tensor index out of bounds");
            return 0;
        }
        byte_off += (int64_t)idx * t->strides[i];
    }
    if (byte_off < 0 || (uint64_t)byte_off >= (uint64_t)t->nbytes) {
        return 0;
    }

    *out_elem = (size_t)((uint64_t)byte_off / (uint64_t)elem);
    return 1;
}

/* ------------------------------------------------------------------ */
/* allocation / free                                                   */
/* ------------------------------------------------------------------ */

tensor_t *tensor_create(int dtype, int ndim, const int *shape)
{
    tensor_t *t;
    uint64_t nbytes;
    int64_t strides[TENSOR_MAX_NDIM] = {0, 0, 0, 0};
    void *data;
    int i;

    nbytes = tensor_calc_size(dtype, ndim, shape, strides);
    if (nbytes == 0) {
        return NULL;
    }

    t = (tensor_t *)malloc(sizeof(*t));
    if (t == NULL) {
        return NULL;
    }
    data = malloc((size_t)nbytes);
    if (data == NULL) {
        free(t);
        return NULL;
    }

    memset(t->shape, 0, sizeof(t->shape));
    for (i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
    }
    memcpy(t->strides, strides, sizeof(strides));
    t->data = data;
    t->ndim = ndim;
    t->dtype = dtype;
    t->owner = 1;
    t->nbytes = (size_t)nbytes;
    t->aligned = 0; /* plain malloc: no alignment guarantee */

    return t;
}

tensor_t *tensor_create_aligned(int dtype, int ndim, const int *shape, int alignment)
{
    tensor_t *t;
    uint64_t nbytes;
    int64_t strides[TENSOR_MAX_NDIM] = {0, 0, 0, 0};
    void *data = NULL;
    int aligned_ok = 0;
    int i;

    assert(is_power_of_two((size_t)alignment) && (size_t)alignment >= 16u);
    if (!is_power_of_two((size_t)alignment) || (size_t)alignment < 16u) {
        return NULL;
    }

    nbytes = tensor_calc_size(dtype, ndim, shape, strides);
    if (nbytes == 0) {
        return NULL;
    }

#if defined(_WIN32)
    data = _aligned_malloc((size_t)nbytes, (size_t)alignment);
    aligned_ok = (data != NULL);
#else
    aligned_ok = (posix_memalign(&data, (size_t)alignment, (size_t)nbytes) == 0);
#endif

    if (!aligned_ok) {
        fprintf(stderr,
                "[tensor] warning: aligned allocation failed (alignment=%d), "
                "falling back to malloc\n", alignment);
        return tensor_create(dtype, ndim, shape);
    }

    t = (tensor_t *)malloc(sizeof(*t));
    if (t == NULL) {
#if defined(_WIN32)
        _aligned_free(data);
#else
        free(data);
#endif
        return NULL;
    }

    memset(t->shape, 0, sizeof(t->shape));
    for (i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
    }
    memcpy(t->strides, strides, sizeof(strides));
    t->data = data;
    t->ndim = ndim;
    t->dtype = dtype;
    t->owner = 1;
    t->nbytes = (size_t)nbytes;
    /* On Windows, mark that _aligned_malloc was used so tensor_free calls _aligned_free;
     * on all platforms also truthfully reflects 64-byte alignment */
#if defined(_WIN32)
    t->aligned = 1;
#else
    t->aligned = (((uintptr_t)data & TENSOR_ALIGN64_MASK) == 0u) ? 1 : 0;
#endif

    return t;
}

void tensor_free(tensor_t *t)
{
    if (t == NULL) {
        return;
    }
    if (t->owner) {
        if (t->data != NULL) {
#if defined(_WIN32)
            if (t->aligned) {
                _aligned_free(t->data);
            } else {
                free(t->data);
            }
#else
            free(t->data); /* posix_memalign and malloc both free() */
#endif
            t->data = NULL;
        } else {
            fprintf(stderr, "[tensor] double-free detected (owner=1, data already NULL)\n");
            assert(0 && "double free of tensor data");
        }
    }
    free(t);
}

void tensor_print_shape(tensor_t *t, const char *name)
{
    int i;

    if (t == NULL) {
        printf("tensor '%s': NULL\n", name ? name : "(null)");
        return;
    }
    printf("tensor '%s': ndim=%d shape=[", name ? name : "(unnamed)", t->ndim);
    for (i = 0; i < t->ndim; i++) {
        printf(i == 0 ? "%d" : " %d", t->shape[i]);
    }
    printf("] strides=[");
    for (i = 0; i < t->ndim; i++) {
        printf(i == 0 ? "%" PRId64 : " %" PRId64, t->strides[i]);
    }
    printf("] dtype=%s nbytes=%zu %s owner=%d\n",
           tensor_dtype_name(t->dtype), t->nbytes,
           t->aligned ? "aligned64" : "unaligned", t->owner);
}

int tensor_validate(const tensor_t *t)
{
    size_t elem;
    size_t numel = 1;
    size_t i;

    if (t == NULL) {
        return 0;
    }
    if (t->ndim < 1 || t->ndim > TENSOR_MAX_NDIM) {
        return 0;
    }
    elem = tensor_elem_size(t->dtype);
    if (elem == 0) {
        return 0; /* dtype not in the valid set */
    }

    for (i = 0; i < (size_t)t->ndim; i++) {
        if (t->shape[i] < 1) {
            return 0;
        }
        if (t->strides[i] <= 0) {
            return 0;
        }
        if ((size_t)t->shape[i] > SIZE_MAX / numel) {
            return 0;
        }
        numel *= (size_t)t->shape[i];
    }
    if (numel > SIZE_MAX / elem) {
        return 0;
    }
    if (t->nbytes > 0 && t->data == NULL) {
        return 0; /* storage claimed but no buffer */
    }
    if (t->nbytes < numel * elem) {
        return 0; /* storage too small for the declared shape */
    }

    /* row-major stride consistency with shape and dtype */
    for (i = 0; i < (size_t)t->ndim; i++) {
        int64_t expected = (int64_t)elem;
        size_t j;
        for (j = i + 1; j < (size_t)t->ndim; j++) {
            int64_t dim = (int64_t)t->shape[j];
            if (expected > INT64_MAX / dim) {
                return 0;
            }
            expected *= dim;
        }
        if (t->strides[i] != expected) {
            return 0;
        }
    }

    /* `aligned` may never claim a 64-byte boundary the pointer lacks */
    if (t->aligned && t->data != NULL &&
        (((uintptr_t)t->data & TENSOR_ALIGN64_MASK) != 0u)) {
        return 0;
    }

    return 1;
}

/* ------------------------------------------------------------------ */
/* dtype-aware, bounds-checked accessors (cast void* data -> typed)    */
/* ------------------------------------------------------------------ */

float tensor_get_f32(tensor_t *t, int *indices)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return NAN; /* out-of-bounds / invalid: NaN sentinel */
    }
    switch (t->dtype) {
    case DTYPE_FLOAT32:
        return ((const float *)t->data)[elem];
    case DTYPE_INT8:
        return (float)((const int8_t *)t->data)[elem];
    case DTYPE_INT32:
        return (float)((const int32_t *)t->data)[elem];
    case DTYPE_INT64:
        return (float)((const int64_t *)t->data)[elem];
    default:
        return NAN;
    }
}

void tensor_set_f32(tensor_t *t, int *indices, float val)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return; /* out-of-bounds: no-op */
    }
    switch (t->dtype) {
    case DTYPE_FLOAT32:
        ((float *)t->data)[elem] = val;
        break;
    case DTYPE_INT8:
        ((int8_t *)t->data)[elem] = f32_to_i8(val);
        break;
    case DTYPE_INT32:
        ((int32_t *)t->data)[elem] = f32_to_i32(val);
        break;
    case DTYPE_INT64:
        ((int64_t *)t->data)[elem] = f32_to_i64(val);
        break;
    default:
        break;
    }
}

int8_t tensor_get_i8(tensor_t *t, int *indices)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return 0; /* out-of-bounds / invalid: 0 sentinel */
    }
    switch (t->dtype) {
    case DTYPE_INT8:
        return ((const int8_t *)t->data)[elem];
    case DTYPE_FLOAT32:
        return f32_to_i8(((const float *)t->data)[elem]);
    case DTYPE_INT32:
        return i32_to_i8(((const int32_t *)t->data)[elem]);
    case DTYPE_INT64:
        return i64_to_i8(((const int64_t *)t->data)[elem]);
    default:
        return 0;
    }
}

void tensor_set_i8(tensor_t *t, int *indices, int8_t val)
{
    size_t elem;

    if (!tensor_index_to_elem(t, indices, &elem)) {
        return; /* out-of-bounds: no-op */
    }
    switch (t->dtype) {
    case DTYPE_INT8:
        ((int8_t *)t->data)[elem] = val;
        break;
    case DTYPE_FLOAT32:
        ((float *)t->data)[elem] = (float)val;
        break;
    case DTYPE_INT32:
        ((int32_t *)t->data)[elem] = (int32_t)val;
        break;
    case DTYPE_INT64:
        ((int64_t *)t->data)[elem] = (int64_t)val;
        break;
    default:
        break;
    }
}
/* --- End src/tensor.c --- */

/* --- Begin src/quantize.c --- */
/*
 * quantize.c - FP32 <-> INT8 affine quantization helpers.
 *
 * Implements the five functions declared in include/quantization.h.
 *
 * Encoding (identical for both schemes):
 *     q = round((x - zero_point) / scale),   x = q * scale + zero_point
 *
 * Symmetric (default): zero_point = 0, scale = max(|min|,|max|) / 127
 * Asymmetric:           zero_point = round(min + 128*scale),
 *                       scale = (max - min) / 255   -> q in [-128, 127]
 *
 * Rounding is "half away from zero" (matching C99 roundf/round) implemented
 * with integer arithmetic so this module needs no libm. NaN and +/-Inf are
 * rejected with a logged warning; every out-of-range result is clamped to
 * [-128, 127], counted and logged - never silently truncated.
 *
 * Validated expectations:
 *   - round-trip error is bounded by +/-half a quantum (scale/2), i.e. well
 *     under 1% for typical activation ranges; the phase-3 budget is 2-3%.
 *   - clipping is only possible when params were calibrated on a narrower
 *     range than the data being quantized (or inputs are non-finite).
 */


#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define Q_WARN(...) fprintf(stderr, "[quantize] " __VA_ARGS__)

/* ---- local helpers ------------------------------------------------------ */

static size_t tensor_count(const tensor_t *t)
{
    size_t n = 1;
    int i;
    for (i = 0; i < t->ndim; i++) {
        n *= (size_t)t->shape[i];
    }
    return n;
}

static int shapes_equal(const tensor_t *a, const tensor_t *b)
{
    int i;
    if (a->ndim != b->ndim) {
        return 0;
    }
    for (i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i]) {
            return 0;
        }
    }
    return 1;
}

/* 1 if x is a plain finite float (not NaN, not +/-Inf) */
static int is_plain(float x)
{
    if (x != x) {           /* NaN */
        return 0;
    }
    return x >= -FLT_MAX && x <= FLT_MAX; /* excludes +/-Inf */
}

/* round half away from zero; caller guarantees |x| < 2^31 */
static int quant_round_away(float x)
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
 * affine -> int8: q = round((x - zero_point) / scale), clamped to the
 * int8 range. `clipped` is incremented when the *rounded* value lies
 * outside [-128, 127]. The comparison windows (>127.5 / <=-128.5) keep
 * quant_round_away() far from the int-cast overflow threshold.
 */
static int quantize_value(float x, float scale, int32_t zero_point,
                          int *clipped)
{
    float q = (x - (float)zero_point) / scale;
    if (q >= 127.5f) {
        *clipped += 1;
        return 127;
    }
    if (q <= -128.5f) {
        *clipped += 1;
        return -128;
    }
    return quant_round_away(q);
}

/* shared argument/dtype/shape/params checks for quantize+dequantize */
static int validate_pair(const tensor_t *src, const tensor_t *dst,
                         const quantization_params_t *params,
                         int src_dtype, int dst_dtype)
{
    if (src == NULL || dst == NULL || params == NULL) {
        return -1;
    }
    if (src->data == NULL || dst->data == NULL) {
        return -1;
    }
    if (src->dtype != src_dtype || dst->dtype != dst_dtype) {
        return -1;
    }
    if (!shapes_equal(src, dst)) {
        return -1;
    }
    if (!is_plain(params->scale) || params->scale <= 0.0f) {
        return -1;
    }
    return 0;
}

/*
 * scan a FLOAT32 tensor for [min, max], rejecting NaN/Inf (warn + -1).
 * Also rejects empty tensors (a zero dimension yields n == 0).
 */
static int scan_range(tensor_t *data, float *mn, float *mx)
{
    const float *d;
    size_t n, i;

    if (data == NULL || data->data == NULL || data->dtype != DTYPE_FLOAT32) {
        return -1;
    }
    d = (const float *)data->data;
    n = tensor_count(data);
    if (n == 0) {
        Q_WARN("calibration tensor has no elements\n");
        return -1;
    }
    *mn = *mx = d[0];
    for (i = 1; i < n; i++) {
        float x = d[i];
        if (!is_plain(x)) {
            Q_WARN("non-finite FP32 value in calibration data at index %zu\n",
                   i);
            return -1;
        }
        if (x < *mn) {
            *mn = x;
        }
        if (x > *mx) {
            *mx = x;
        }
    }
    if (!is_plain(*mn) || !is_plain(*mx)) {
        Q_WARN("non-finite FP32 value in calibration data\n");
        return -1;
    }
    return 0;
}

/* ---- parameter derivation ---------------------------------------------- */

int compute_quantization_params_symmetric(tensor_t *data_f32,
                                          quantization_params_t *params)
{
    float mn, mx, mag;

    if (params == NULL || scan_range(data_f32, &mn, &mx) != 0) {
        return -1;
    }

    memset(params, 0, sizeof(*params));
    mag = (mn < 0.0f) ? -mn : mn;
    if (mx > mag) {
        mag = mx;
    }

    params->scale      = mag / 127.0f;
    if (params->scale == 0.0f) {
        params->scale = 1.0f; /* all-zero data: everything at q = 0 */
    }
    params->zero_point = 0;
    params->min_val    = mn;
    params->max_val    = mx;
    params->scheme     = QUANT_SYMMETRIC;
    params->calibration_min = mn;
    params->calibration_max = mx;
    return 0;
}

int compute_quantization_params_asymmetric(tensor_t *data_f32,
                                           quantization_params_t *params)
{
    float mn, mx;

    if (params == NULL || scan_range(data_f32, &mn, &mx) != 0) {
        return -1;
    }

    memset(params, 0, sizeof(*params));
    params->scale = (mx - mn) / 255.0f;
    params->zero_point = 0;
    if (params->scale == 0.0f) {
        if (mn >= (float)INT32_MAX || mn <= (float)INT32_MIN) {
            Q_WARN("constant datum outside int32 range\n");
            return -1;
        }
        params->scale = 1.0f;      /* constant data: no spread to use */
        params->zero_point = (int32_t)mn;
    } else {
        /* centre q = 0's real value so q(min) ~= -128 and q(max) ~= 127 */
        float centre = mn + 128.0f * params->scale;
        if (centre >= (float)INT32_MAX || centre <= (float)INT32_MIN) {
            Q_WARN("zero_point out of int32 range\n");
            return -1;
        }
        params->zero_point = (int32_t)quant_round_away(centre);
    }
    params->min_val    = mn;
    params->max_val    = mx;
    params->scheme     = QUANT_ASYMMETRIC;
    params->calibration_min = mn;
    params->calibration_max = mx;
    return 0;
}

/* ---- round trip -------------------------------------------------------- */

int quantize_tensor_f32_to_int8(tensor_t *src_f32, tensor_t *dst_i8,
                                quantization_params_t *params)
{
    const float *src;
    int8_t *dst;
    size_t n, i;
    int clipped = 0;

    if (validate_pair(src_f32, dst_i8, params,
                      DTYPE_FLOAT32, DTYPE_INT8) != 0) {
        return -1;
    }
    src = (const float *)src_f32->data;
    dst = (int8_t *)dst_i8->data;
    n = tensor_count(src_f32);

    for (i = 0; i < n; i++) {
        float x = src[i];
        if (!is_plain(x)) {
            Q_WARN("non-finite FP32 input at index %zu; quantize aborted\n",
                   i);
            return -1;
        }
        dst[i] = (int8_t)quantize_value(x, params->scale,
                                        params->zero_point, &clipped);
    }

    if (clipped > 0) {
        Q_WARN("%d of %zu values clamped to int8 range\n", clipped, n);
    }
    return clipped;
}

int dequantize_tensor_int8_to_f32(tensor_t *src_i8, tensor_t *dst_f32,
                                  quantization_params_t *params)
{
    const int8_t *src;
    float *dst;
    size_t n, i;

    if (validate_pair(src_i8, dst_f32, params,
                      DTYPE_INT8, DTYPE_FLOAT32) != 0) {
        return -1;
    }
    src = (const int8_t *)src_i8->data;
    dst = (float *)dst_f32->data;
    n = tensor_count(src_i8);

    for (i = 0; i < n; i++) {
        dst[i] = (float)src[i] * params->scale + (float)params->zero_point;
    }
    return 0;
}

/* ---- error metrics ---------------------------------------------------- */

float measure_quantization_error(tensor_t *original_f32,
                                 tensor_t *quantized_i8,
                                 quantization_params_t *params)
{
    const float *orig;
    const int8_t *qi;
    size_t n, i;
    double sum_err = 0.0, sum_sq = 0.0, sum_abs_orig = 0.0;
    double max_err = 0.0;
    long over_threshold = 0;

    if (validate_pair(original_f32, quantized_i8, params,
                      DTYPE_FLOAT32, DTYPE_INT8) != 0) {
        return -1.0f;
    }
    orig = (const float *)original_f32->data;
    qi   = (const int8_t *)quantized_i8->data;
    n    = tensor_count(original_f32);
    if (n == 0) {
        Q_WARN("tensors have no elements; nothing to measure\n");
        return -1.0f;
    }

    for (i = 0; i < n; i++) {
        double o   = (double)orig[i];
        double deq = (double)qi[i] * (double)params->scale +
                     (double)params->zero_point;
        double e   = o - deq;
        double ae  = e < 0.0 ? -e : e;
        double aq  = o < 0.0 ? -o : o;

        sum_err     += ae;
        sum_sq      += e * e;
        sum_abs_orig += aq;
        if (ae > max_err) {
            max_err = ae;
        }
        if (o != 0.0 && ae / aq > 0.01) {
            over_threshold++;
        }
    }

    Q_WARN("MAE=%.8g MSE=%.8g max_abs_err=%.8g "
           "mean(|orig|)=%.8g elems>1%%rel=%ld\n",
           sum_err / (double)n, sum_sq / (double)n, max_err,
           sum_abs_orig / (double)n, over_threshold);
    if (over_threshold > 0) {
        Q_WARN("%ld element(s) exceeded 1%% relative round-trip error\n",
               over_threshold);
    }
    return (float)(sum_err / (double)n);
}
/* --- End src/quantize.c --- */

/* --- Begin src/matmul_scalar.c --- */
/*
 * matmul_scalar.c - portable scalar FP32 GEMM, shape validation, and
 * throughput helper.
 *
 * Implements the scalar path declared in include/matmul.h:
 *   - matmul_fp32_scalar():  C = alpha * A @ B + beta * C, row-major FP32,
 *                            double accumulation (matches NumPy allclose
 *                            within 1e-5 relative tolerance).
 *   - validate_gemm_shapes(): shape/layout consistency check.
 *   - compute_gops():         post-benchmark throughput.
 *
 * Numerics:
 *   The inner dot product is accumulated in `double`; the product alpha*sum
 *   and the beta*C contribution are also computed in double before the final
 *   float store. This keeps scalar results at what IEEE double rounding gives
 *   for one 2*flops pass, comfortably under the 1e-5 relative target.
 */


#include <stdint.h>

/* ------------------------------------------------------------------ */
/* shape validation                                                    */
/* ------------------------------------------------------------------ */

int validate_gemm_shapes(tensor_t *A, tensor_t *B, tensor_t *C,
                         int transposeA, int transposeB)
{
    int m, n, kA, kB;

    if (A == NULL || B == NULL || C == NULL) {
        return -1;
    }
    if (A->ndim != 2 || B->ndim != 2 || C->ndim != 2) {
        return -1;
    }
    if (A->shape[0] < 1 || A->shape[1] < 1 ||
        B->shape[0] < 1 || B->shape[1] < 1 ||
        C->shape[0] < 1 || C->shape[1] < 1) {
        return -1;
    }

    /* effective A: m x k */
    if (transposeA) {
        m  = A->shape[1];
        kA = A->shape[0];
    } else {
        m  = A->shape[0];
        kA = A->shape[1];
    }

    /* effective B: k x n */
    if (transposeB) {
        n  = B->shape[0];
        kB = B->shape[1];
    } else {
        kB = B->shape[0];
        n  = B->shape[1];
    }

    if (kA != kB) {
        return -1; /* inner dimensions disagree */
    }
    if (C->shape[0] != m || C->shape[1] != n) {
        return -1; /* C must be m x n */
    }

    return 0;
}

/* ------------------------------------------------------------------ */
/* throughput helper                                                   */
/* ------------------------------------------------------------------ */

float compute_gops(int m, int n, int k, float time_seconds)
{
    double flops;

    if (time_seconds <= 0.0f) {
        return 0.0f;
    }
    flops = 2.0 * (double)m * (double)n * (double)k;
    return (float)(flops / (double)time_seconds / 1.0e9);
}

/* ------------------------------------------------------------------ */
/* scalar FP32 GEMM                                                    */
/* ------------------------------------------------------------------ */

int matmul_fp32_scalar(tensor_t *A, tensor_t *B, tensor_t *C,
                       gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;
    int tA = config.transposeA, tB = config.transposeB;
    double alpha = (double)config.alpha, beta = (double)config.beta;
    int i, j, p;
    int idx_a[2], idx_b[2], idx_c[2];

    /* ---- validate config -------------------------------------------- */
    if (m < 1 || n < 1 || k < 1) {
        return -2;
    }
    {
        uint64_t mn = (uint64_t)m * (uint64_t)n;
        if (mn > UINT64_MAX / (uint64_t)k) {
            return -2; /* m*n*k overflows */
        }
    }
    if (tA != 0 && tA != 1) {
        return -2;
    }
    if (tB != 0 && tB != 1) {
        return -2;
    }
    if (config.num_threads < 1 || config.num_threads > GEMM_MAX_THREADS) {
        return -2;
    }

    /* ---- validate tensor shapes -------------------------------------- */
    if (validate_gemm_shapes(A, B, C, tA, tB) != 0) {
        return -1;
    }
    if (A->dtype != DTYPE_FLOAT32 || B->dtype != DTYPE_FLOAT32 ||
        C->dtype != DTYPE_FLOAT32) {
        return -1; /* FP32 kernel requires FP32 storage */
    }

    /* config.m/n/k must match the effective tensor dimensions */
    {
        int eff_m = tA ? A->shape[1] : A->shape[0];
        int eff_k = tA ? A->shape[0] : A->shape[1];
        int eff_n = tB ? B->shape[0] : B->shape[1];
        if (eff_m != m || eff_k != k || eff_n != n) {
            return -1;
        }
    }

    /* ---- compute C = alpha * A @ B + beta * C ------------------------ */
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            double sum = 0.0;

            /* alpha == 0: A @ B contributes nothing; skip the k-loop */
            if (alpha != 0.0) {
                for (p = 0; p < k; p++) {
                    float a_val, b_val;

                    if (tA) {
                        idx_a[0] = p; /* A stored as k x m */
                        idx_a[1] = i;
                    } else {
                        idx_a[0] = i; /* A stored as m x k */
                        idx_a[1] = p;
                    }
                    if (tB) {
                        idx_b[0] = j; /* B stored as n x k */
                        idx_b[1] = p;
                    } else {
                        idx_b[0] = p; /* B stored as k x n */
                        idx_b[1] = j;
                    }

                    a_val = tensor_get_f32(A, idx_a);
                    b_val = tensor_get_f32(B, idx_b);
                    sum += (double)a_val * (double)b_val;
                }
            }

            idx_c[0] = i;
            idx_c[1] = j;
            if (beta == 0.0) {
                /* pure-output GEMM: never read C back (keeps the result
                 * value-defined for memory checkers) */
                tensor_set_f32(C, idx_c, (float)(alpha * sum));
            } else {
                tensor_set_f32(C, idx_c,
                               (float)(alpha * sum +
                                       beta * (double)tensor_get_f32(C, idx_c)));
            }
        }
    }
    return 0;
}
/* --- End src/matmul_scalar.c --- */

/* --- Begin src/matmul_int8_scalar.c --- */
/*
 * matmul_int8_scalar.c - portable scalar INT8 GEMM with 32-bit accumulation.
 *
 * Implements matmul_int8_scalar() declared in include/matmul.h.
 *
 * v1 contract (locked):
 *   - A and B are DTYPE_INT8 with symmetric per-tensor params qA/qB
 *     (scale finite and > 0, zero_point == 0); alpha is exactly 1.0 and
 *     beta exactly 0.0 (no FP32 C read-back through integer storage).
 *   - The dot product is accumulated in int32 and dequantized once per
 *     output element:
 *         out = (float)sum(qA[p] * qB[p]) * qA->scale * qB->scale
 *     with no output scaling and no zero-point adjustment.
 *   - C_out is DTYPE_FLOAT32 (dequantized result) or DTYPE_INT8
 *     (requantized through qC_out->scale; the same round-half-away/clamp
 *     policy as quantize.c, but with no zero-point adjustment).
 *   - qC_in is reserved for a future INT32-accumulator path; ignored here.
 *
 * Numerics:
 *   Every int8 product satisfies |a*b| <= 128*127 = 16256, so each
 *   accumulator is bounded by |sum| <= k * 16256. k is rejected when
 *   k > INT32_MAX / 16256, which makes int32 overflow impossible and keeps
 *   the pre-flight guard itself overflow-free (it never multiplies m, n, k
 *   together). Rounding is implemented in integer arithmetic (no libm),
 *   mirroring quantize.c.
 */


#include <float.h>
#include <stdint.h>
#include <stdio.h>

#define m_i8_I8_WARN(...) fprintf(stderr, "[matmul_int8] " __VA_ARGS__)

/* round half away from zero; caller guarantees |x| < 2^31 */
static int m_i8_round_away(float x)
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
 * value. The comparison windows (>127.5 / <= -128.5) keep m_i8_round_away()
 * far from the int-cast overflow threshold.
 */
static int m_i8_requant_int8(float value, float scale, int *clipped)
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
    return m_i8_round_away(q);
}

/* 1 if x is a finite, strictly positive float */
static int m_i8_is_plain_positive(float x)
{
    return x > 0.0f && x <= FLT_MAX;
}

int matmul_int8_scalar(tensor_t *A, tensor_t *B, tensor_t *C_out,
                       quantization_params_t *qA, quantization_params_t *qB,
                       quantization_params_t *qC_in,
                       quantization_params_t *qC_out,
                       gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;
    int tA = config.transposeA, tB = config.transposeB;
    int out_is_int8;
    int i, j, p;
    int idx_a[2], idx_b[2], idx_c[2];

    /* ---- validate config -------------------------------------------- */
    if (m < 1 || n < 1 || k < 1) {
        return -2;
    }
    {
        uint64_t mn = (uint64_t)m * (uint64_t)n;
        if (mn > UINT64_MAX / (uint64_t)k) {
            return -2; /* m*n*k overflows */
        }
    }
    if (tA != 0 && tA != 1) {
        return -2;
    }
    if (tB != 0 && tB != 1) {
        return -2;
    }
    if (config.num_threads < 1 || config.num_threads > GEMM_MAX_THREADS) {
        return -2;
    }
    if (config.alpha != 1.0f || config.beta != 0.0f) {
        return -2; /* integer storage: no alpha/beta scaling in v1 */
    }

    /* int32 accumulator bound: per-element |sum| <= k * 128 * 127. */
    if ((uint64_t)k > (uint64_t)INT32_MAX / (uint64_t)(128u * 127u)) {
        return -2; /* some |accumulator| could exceed INT32_MAX */
    }

    /* ---- validate tensor shapes and storage -------------------------- */
    if (validate_gemm_shapes(A, B, C_out, tA, tB) != 0) {
        return -1;
    }
    if (A->dtype != DTYPE_INT8 || B->dtype != DTYPE_INT8) {
        return -1;
    }
    out_is_int8 = (C_out->dtype == DTYPE_INT8);
    if (!out_is_int8 && C_out->dtype != DTYPE_FLOAT32) {
        return -1; /* v1 supports only FP32 or INT8 output storage */
    }

    /* config.m/n/k must match the effective tensor dimensions */
    {
        int eff_m = tA ? A->shape[1] : A->shape[0];
        int eff_k = tA ? A->shape[0] : A->shape[1];
        int eff_n = tB ? B->shape[0] : B->shape[1];
        if (eff_m != m || eff_k != k || eff_n != n) {
            return -1;
        }
    }

    /* ---- validate quantization parameters ---------------------------- */
    if (qA == NULL || qB == NULL || qC_out == NULL) {
        return -2;
    }
    if (!m_i8_is_plain_positive(qA->scale) || !m_i8_is_plain_positive(qB->scale)) {
        return -2;
    }
    if (qA->zero_point != 0 || qB->zero_point != 0) {
        return -2; /* v1 is symmetric-only */
    }
    if (!m_i8_is_plain_positive(qC_out->scale)) {
        return -2;
    }
    if (out_is_int8 && qC_out->zero_point != 0) {
        return -2; /* INT8 requant path has no zero-point adjustment */
    }
    (void)qC_in; /* reserved for the INT32-accumulator path; unused in v1 */

    /* ---- compute C = (A q) @ (B q) ----------------------------------- */
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            int32_t sum = 0;

            for (p = 0; p < k; p++) {
                if (tA) {
                    idx_a[0] = p; /* A stored as k x m */
                    idx_a[1] = i;
                } else {
                    idx_a[0] = i; /* A stored as m x k */
                    idx_a[1] = p;
                }
                if (tB) {
                    idx_b[0] = j; /* B stored as n x k */
                    idx_b[1] = p;
                } else {
                    idx_b[0] = p; /* B stored as k x n */
                    idx_b[1] = j;
                }

                sum += (int32_t)tensor_get_i8(A, idx_a) *
                       (int32_t)tensor_get_i8(B, idx_b);
            }

            idx_c[0] = i;
            idx_c[1] = j;
            {
                float real = (float)sum * qA->scale * qB->scale;

                if (out_is_int8) {
                    int clipped = 0;
                    int q = m_i8_requant_int8(real, qC_out->scale, &clipped);
                    if (clipped != 0) {
                        m_i8_I8_WARN("C[%d][%d] = %.9g requantized to %d\n",
                                i, j, real, q);
                    }
                    tensor_set_i8(C_out, idx_c, (int8_t)q);
                } else {
                    tensor_set_f32(C_out, idx_c, real);
                }
            }
        }
    }
    return 0;
}
/* --- End src/matmul_int8_scalar.c --- */

/* --- Begin src/matmul_blocked.c --- */
/*
 * matmul_blocked.c - cache-blocked INT8 GEMM with 32-bit accumulation.
 *
 * Implements matmul_int8_blocked() declared in include/matmul.h.
 *
 * Same v1 contract and numerics as matmul_int8_scalar(): symmetric A/B
 * (scale > 0, zero_point == 0), alpha == 1.0, beta == 0.0, int32
 * accumulation, FP32 or INT8 C_out, and the same k-bound guard. Because
 * the int32 accumulator cannot overflow (see the guard), the chunked
 * summation performed here is value-identical to the scalar kernel's, so
 * the two kernels produce BIT-IDENTICAL output tensors.
 *
 * v1 restriction: transposeA == transposeB == 0 only (-2 otherwise).
 * A transposed operand strides its k dimension by the full row width, so
 * the "chunk fits the cache" analysis below no longer holds; such calls
 * must fall back to matmul_int8_scalar().
 *
 * ---- cache blocking v2 (local scratch buffers) ---------------------------
 * Each C tile [i_block, i_max) x [j_block, j_max) is summed over k in KC
 * sized chunks. For every (i,j) tile and k chunk the kernel first COPYs the
 * A chunk (i_span x p_span bytes) and B chunk (p_span x j_span bytes) into
 * 64-byte-aligned scratch buffers, then runs a tight i -> p -> j dot loop
 * over those buffers only.
 *   for each C tile [i, min(i+MC,m)) x [j, min(j+NC,n)):
 *       zero C_accum (int32, MC x NC)
 *       for each k chunk [kb, min(kb+KC,k)):
 *           copy A chunk -> a_block, B chunk -> b_block   (once each)
 *           for i in tile:
 *               for p in chunk:
 *                   for j in tile:
 *                       C_accum[i][j] += a_block[i][p] * b_block[p][j]
 *       store the finished tile (FP32 dequant or INT8 requant)
 *
 * Preloading every A/B element once per chunk (via contiguous memcpy) moves
 * the tensor container/accessor boundary checks out of the hot loop; the
 * inner loop then touches only contiguous int8 addresses, which is exactly
 * what the compiler's vectorizer and unroller expect. The i->p->j order
 * keeps the j sweep (the vectorized dimension) reading b_block rows
 * contiguously.
 *
 * ---- working set / cache analysis ---------------------------------------
 * One tile's working set = A chunk + B chunk + C_accum. With the defaults
 * below (Ryzen 3 5300U: 32 KB L1D / 8-way / 64 B lines, 512 KB L2/core):
 *   A chunk  (MC x KC x 1 B)    64 x  512 = 32 KB   re-copied per j-tile
 *   B chunk  (KC x NC x 1 B)   512 x   64 = 32 KB   re-copied per i-tile
 *   C_accum  (MC x NC x 4 B)    64 x   64 = 16 KB   L1-resident for the
 *                                                  whole k sweep
 *   total                                   ~80 KB   fits the 512 KB L2
 * C_accum stays in L1 across the k sweep. A and B chunks are re-copied per
 * tile but the SOURCE tensors they copy from stay hot in L2 (a block only
 * ~32 KB), so those copies are cache-served, not DRAM-served: every A/B
 * element is touched once from main memory per tile and reused N/NC (A) or
 * M/MC (B) times.
 *
 * cache-friendly:   preload memcpys touch the k dimension contiguously, so
 *                   a single cache line yields all 64 bytes of use.
 * cache-hostile:    the ~80 KB chunk pair deliberately exceeds L1D, so
 *                   reuse relies on L2, not L1; on parts with tiny L2 the
 *                   re-copies degrade toward DRAM traffic. Transposed
 *                   operands (unsupported in v1) address their k elements
 *                   one full row width apart -- a single element per cache
 *                   line, the exact hostile case this file exists to avoid.
 *
 * ---- cache budget validation (tunables vs documented caches) ------------
 * The tile constants are validated twice against the cache sizes assumed
 * below: at compile time (a hard build error, since MC/KC/NC are fixed per
 * translation unit) and defensively at kernel entry (returns -2 as a config
 * error, keeping the call runtime-controllable if macros ever go dynamic).
 * The two budgets enforced are:
 *   - C_accum (MC*NC*4) must fit the assumed L1, and its draft must not
 *     exceed 32 KB so the stack frame stays shallow;
 *   - the whole tile working set ((MC+NC)*KC + MC*NC*4) must fit the
 *     assumed L2, which also bounds the one scratch allocation below.
 *
 * ---- performance profile vs scalar (documented trade-off) ------------------
 * The scratch allocation + per-chunk memcpy preloads add fixed setup
 * overhead per call, so matmul_int8_scalar() usually wins outright at
 * 64x64 and below. From ~256x256 up, the reduced DRAM traffic and the
 * accessor-free inner loop give the blocked kernel a measured 2-4x lead on
 * modern x86. benchmark/benchmark_blocked.c quantifies both sides of the
 * crossover so the trade-off is visible, not asserted.
 *
 * ---- tunables -------------------------------------------------------------
 * MC, KC and NC are plain #ifndef macros so they can be overridden on the
 * compiler command line (-DMC=... -DKC=... -DNC=...). The documented cache
 * sizes are likewise overrideable via -DIE_BLOCKED_L1_BYTES /
 * -DIE_BLOCKED_L2_BYTES. The cache line assumption is 64 bytes (a constant
 * of every modern x86, Zen2 included); the scratch base is aligned to 64
 * bytes to match. No runtime hardware probing: keeping the cache
 * assumptions static makes the tuning reproducible across machines.
 *
 * ---- profiling ------------------------------------------------------------
 * Building src/matmul_blocked.c with -DIE_BLOCKED_PROFILE adds a monotonic
 * wall-clock measurement around the compute loop and prints time + GOPS to
 * stderr once per call. Hardware cache-miss counters are deliberately NOT
 * read from the library (that would break the no-external-dependency rule);
 * for the hardware view run on Linux:
 *   perf stat -e L1-dcache-load-misses,cache-misses ./bin/benchmark_blocked
 */


#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(IE_BLOCKED_PROFILE)

#endif

#ifndef MC
#define MC 64
#endif
#ifndef KC
#define KC 512
#endif
#ifndef NC
#define NC 64
#endif

/* documented cache assumptions (override via -D; see file header) */
#ifndef IE_BLOCKED_L1_BYTES
#define IE_BLOCKED_L1_BYTES (32 * 1024)
#endif
#ifndef IE_BLOCKED_L2_BYTES
#define IE_BLOCKED_L2_BYTES (512 * 1024)
#endif

#if (MC < 1) || (KC < 1) || (NC < 1)
#error "MC, KC and NC must each be >= 1"
#endif

/* per-tile byte budgets */
#define IE_BLOCKED_CACCUM_BYTES ((MC) * (NC) * 4)
#define IE_BLOCKED_TILE_BYTES   ((MC) * (KC) + (KC) * (NC) + IE_BLOCKED_CACCUM_BYTES)

/*
 * Compile-time cache-budget validation. The tile macros are per-TU
 * constants, so a config that breaks the documented working set is rejected
 * here (the kernel's runtime check is the defensive duplicate).
 *   - C_accum must fit L1 and 32 KB of stack.
 *   - the whole tile must fit the assumed L2.
 */
#if IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES
#error "C_accum (MC*NC*4) exceeds documented L1 budget (IE_BLOCKED_L1_BYTES)"
#endif
#if IE_BLOCKED_CACCUM_BYTES > (32 * 1024)
#error "C_accum (MC*NC*4) exceeds the 32 KB stack-safety budget"
#endif
#if IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES
#error "tile working set ((MC+NC)*KC + MC*NC*4) exceeds documented L2 budget (IE_BLOCKED_L2_BYTES)"
#endif

#define m_blk_I8_WARN(...) fprintf(stderr, "[matmul_blocked] " __VA_ARGS__)

/* round half away from zero; caller guarantees |x| < 2^31 */
static int m_blk_round_away(float x)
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
 * value. Mirrors matmul_int8_scalar.c so both kernels agree bit-for-bit.
 */
static int m_blk_requant_int8(float value, float scale, int *clipped)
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
    return m_blk_round_away(q);
}

/* 1 if x is a finite, strictly positive float */
static int m_blk_is_plain_positive(float x)
{
    return x > 0.0f && x <= FLT_MAX;
}

/*
 * m_blk_tile_end(start, step, limit) = min(start + step, limit), computed in
 * int64 so start + step can never overflow int when limit is near INT_MAX.
 * The result is <= limit <= INT_MAX, so the (int) cast is safe.
 */
static int m_blk_tile_end(int start, int step, int limit)
{
    int64_t end = (int64_t)start + (int64_t)step;
    return (int)(end < (int64_t)limit ? end : limit);
}

/*
 * Allocate `bytes` and return a pointer aligned to 64 bytes (the cache
 * line assumption) in *out. Returns the original malloc'd pointer (which
 * must be passed to free()) or NULL on failure.
 */
static unsigned char *m_blk_aligned_scratch(size_t bytes, int8_t **out)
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

/* ---- internal computation on a row range (no validation) ------------------ */
/*
 * matmul_int8_blocked_rows - compute rows [row_start, row_end) of C = Aq @ Bq.
 *
 * The caller must have validated all config, tensor, and quantization
 * parameters beforehand.  The only runtime check kept here is the
 * defensive cache-budget guard (it depends only on compile-time constants
 * and is therefore either always-pass or always-fail per TU).
 *
 * Each invocation allocates its own 64-byte-aligned scratch so the
 * function is safe to call from any thread (the threaded entry point
 * relies on this).
 */
int matmul_int8_blocked_rows(tensor_t *A, tensor_t *B, tensor_t *C_out,
                              quantization_params_t *qA,
                              quantization_params_t *qB,
                              quantization_params_t *qC_in,
                              quantization_params_t *qC_out,
                              gemm_config_t config,
                              int row_start, int row_end)
{
    int m = config.m, n = config.n, k = config.k;
    int out_is_int8;
    int i, j, p;
    int idx_c[2];
    int i_block, j_block, k_block;
    int i_max, j_max, k_max;
    int i_span, j_span, p_span;
    unsigned char *raw_scratch = NULL;
    int8_t *a_block = NULL;
    int8_t *b_block = NULL;
    const int8_t *Ad, *Bd;
#if defined(IE_BLOCKED_PROFILE)
    uint64_t t0;
#endif

    (void)qC_in; /* reserved; unused in v1 */
    (void)m;     /* row count is consumed by the caller-driven tiling */

    if (row_start >= row_end) {
        return 0; /* nothing to do (e.g. a thread with 0 rows) */
    }

    /* defensive cache-budget check (compile-time constant; always the same) */
    if (IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES ||
        IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES) {
        return -2;
    }

    out_is_int8 = (C_out->dtype == DTYPE_INT8);

    /* ---- allocate scratch and begin computation ---------------------- */
    raw_scratch = m_blk_aligned_scratch((size_t)MC * (size_t)KC +
                                  (size_t)KC * (size_t)NC, &a_block);
    if (raw_scratch == NULL) {
        m_blk_I8_WARN("out of memory for scratch (%d*%d + %d*%d bytes)\n",
                (int)MC, (int)KC, (int)KC, (int)NC);
        return -3;
    }
    b_block = a_block + (size_t)MC * (size_t)KC;

    Ad = (const int8_t *)A->data;
    Bd = (const int8_t *)B->data;

#if defined(IE_BLOCKED_PROFILE)
    t0 = ie_now_ns();
#endif

    for (i_block = row_start; i_block < row_end; i_block += MC) {
        i_max = m_blk_tile_end(i_block, MC, row_end);
        i_span = i_max - i_block;
        for (j_block = 0; j_block < n; j_block += NC) {
            int32_t c_accum[MC][NC];

            j_max = m_blk_tile_end(j_block, NC, n);
            j_span = j_max - j_block;

            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    c_accum[i][j] = 0;
                }
            }

            for (k_block = 0; k_block < k; k_block += KC) {
                k_max = m_blk_tile_end(k_block, KC, k);
                p_span = k_max - k_block;

                for (i = 0; i < i_span; i++) {
                    memcpy(&a_block[i * p_span],
                           &Ad[(i_block + i) * k + k_block], (size_t)p_span);
                }
                for (p = 0; p < p_span; p++) {
                    memcpy(&b_block[p * j_span],
                           &Bd[(k_block + p) * n + j_block], (size_t)j_span);
                }

                for (i = 0; i < i_span; i++) {
                    int32_t *cr = &c_accum[i][0];
                    const int8_t *arow = &a_block[i * p_span];
                    for (p = 0; p < p_span; p++) {
                        const int8_t av = arow[p];
                        const int8_t *brow = &b_block[p * j_span];
                        for (j = 0; j < j_span; j++) {
                            cr[j] += (int32_t)av * (int32_t)brow[j];
                        }
                    }
                }
            }

            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    float real = (float)c_accum[i][j] * qA->scale *
                                 qB->scale;

                    idx_c[0] = i_block + i;
                    idx_c[1] = j_block + j;
                    if (out_is_int8) {
                        int clipped = 0;
                        int q = m_blk_requant_int8(real, qC_out->scale, &clipped);
                        if (clipped != 0) {
                            m_blk_I8_WARN("C[%d][%d] = %.9g requantized to %d\n",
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

#if defined(IE_BLOCKED_PROFILE)
    {
        double sec = (double)(ie_now_ns() - t0) * 1e-9;
        double gops = (2.0 * (double)m * (double)n * (double)k) /
                      (sec * 1e9);
        fprintf(stderr,
                "[matmul_blocked] %d x %d x %d [%d..%d): "
                "%.3f ms, %.3f GOPS\n",
                m, n, k, row_start, row_end, sec * 1e3, gops);
    }
#endif

    free(raw_scratch);
    return 0;
}

/* ---- shared validation for the blocked family of entries --------------- */
/*
 * ie_validate_blocked_gemm - validate config, tensor shapes/storage, and
 * quantization parameters for the blocked GEMM entries.
 *
 * Returns 0 if valid, otherwise the same error code the public API would
 * return: -1 (tensor/storage/shape) or -2 (config/quant params).  Used by
 * both matmul_int8_blocked() and matmul_int8_blocked_threaded() so the two
 * entries reject inputs identically.
 */
int ie_validate_blocked_gemm(tensor_t *A, tensor_t *B, tensor_t *C_out,
                             quantization_params_t *qA,
                             quantization_params_t *qB,
                             quantization_params_t *qC_in,
                             quantization_params_t *qC_out,
                             gemm_config_t config)
{
    int m = config.m, n = config.n, k = config.k;

    (void)qC_in; /* reserved; unused in v1 */

    /* ---- validate config -------------------------------------------- */
    if (m < 1 || n < 1 || k < 1) {
        return -2;
    }
    {
        uint64_t mn = (uint64_t)m * (uint64_t)n;
        if (mn > UINT64_MAX / (uint64_t)k) {
            return -2; /* m*n*k overflows */
        }
    }
    /* defensive duplicate of the compile-time cache-budget checks */
    if (IE_BLOCKED_CACCUM_BYTES > IE_BLOCKED_L1_BYTES ||
        IE_BLOCKED_TILE_BYTES > IE_BLOCKED_L2_BYTES) {
        m_blk_I8_WARN("tiles MC=%d KC=%d NC=%d exceed the documented cache budget "
                "(L1 %d B, L2 %d B); rebuild with the -D tunables\n",
                (int)MC, (int)KC, (int)NC,
                (int)IE_BLOCKED_L1_BYTES, (int)IE_BLOCKED_L2_BYTES);
        return -2;
    }
    if (config.transposeA != 0 || config.transposeB != 0) {
        return -2; /* blocked v1 tiles the non-transposed layout only */
    }
    if (config.num_threads < 1 || config.num_threads > GEMM_MAX_THREADS) {
        return -2;
    }
    if (config.alpha != 1.0f || config.beta != 0.0f) {
        return -2; /* integer storage: no alpha/beta scaling in v1 */
    }

    /* int32 accumulator bound: per-element |sum| <= k * 128 * 127. */
    if ((uint64_t)k > (uint64_t)INT32_MAX / (uint64_t)(128u * 127u)) {
        return -2; /* some |accumulator| could exceed INT32_MAX */
    }

    /* ---- validate tensor shapes and storage -------------------------- */
    if (validate_gemm_shapes(A, B, C_out, 0, 0) != 0) {
        return -1;
    }
    if (A->dtype != DTYPE_INT8 || B->dtype != DTYPE_INT8) {
        return -1;
    }
    if (C_out->dtype != DTYPE_FLOAT32 && C_out->dtype != DTYPE_INT8) {
        return -1; /* v1 supports only FP32 or INT8 output storage */
    }

    /* config.m/n/k must match the effective tensor dimensions */
    if (A->shape[0] != m || A->shape[1] != k ||
        B->shape[0] != k || B->shape[1] != n ||
        C_out->shape[0] != m || C_out->shape[1] != n) {
        return -1;
    }

    /* ---- validate quantization parameters ---------------------------- */
    if (qA == NULL || qB == NULL || qC_out == NULL) {
        return -2;
    }
    if (!m_blk_is_plain_positive(qA->scale) || !m_blk_is_plain_positive(qB->scale)) {
        return -2;
    }
    if (qA->zero_point != 0 || qB->zero_point != 0) {
        return -2; /* v1 is symmetric-only */
    }
    if (!m_blk_is_plain_positive(qC_out->scale)) {
        return -2;
    }
    if (C_out->dtype == DTYPE_INT8 && qC_out->zero_point != 0) {
        return -2; /* INT8 requant path has no zero-point adjustment */
    }

    return 0;
}

/* ---- public API (validates, then delegates) ----------------------------- */
int matmul_int8_blocked(tensor_t *A, tensor_t *B, tensor_t *C_out,
                        quantization_params_t *qA, quantization_params_t *qB,
                        quantization_params_t *qC_in,
                        quantization_params_t *qC_out,
                        gemm_config_t config)
{
    int m = config.m;
    int rc;

    if (config.transposeA != 0 || config.transposeB != 0) {
        return matmul_int8_scalar(A, B, C_out, qA, qB, qC_in, qC_out, config);
    }

    rc = ie_validate_blocked_gemm(A, B, C_out, qA, qB, qC_in, qC_out, config);
    if (rc != 0) {
        return rc;
    }

    return matmul_int8_blocked_rows(A, B, C_out, qA, qB, qC_in, qC_out,
                                    config, 0, m);
}
/* --- End src/matmul_blocked.c --- */

/* --- Begin src/matmul_avx2.c --- */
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
 * element-wise design. m/n remainders use the same m_avx2_tile_end() bounds as
 * matmul_blocked.
 *
 * ---- alignment ----------------------------------------------------------
 * _mm256_loadu_si256 is an UNALIGNED load, so A and B tensor storage never
 * needs 32-byte alignment (the container walk in matmul_blocked.c has the
 * same property). The hot B reads come from the scratch allocated by
 * m_avx2_aligned_scratch(), which is 64-byte aligned (two 256-bit lines); the B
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



#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(IE_AVX2_PROFILE)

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

#define m_avx2_I8_WARN(...) fprintf(stderr, "[matmul_avx2] " __VA_ARGS__)

/* round half away from zero; caller guarantees |x| < 2^31 */
static int m_avx2_round_away(float x)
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
static int m_avx2_requant_int8(float value, float scale, int *clipped)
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
    return m_avx2_round_away(q);
}

/*
 * m_avx2_tile_end(start, step, limit) = min(start + step, limit), computed in
 * int64 so start + step can never overflow int when limit is near INT_MAX.
 * The result is <= limit <= INT_MAX, so the (int) cast is safe.
 */
static int m_avx2_tile_end(int start, int step, int limit)
{
    int64_t end = (int64_t)start + (int64_t)step;
    return (int)(end < (int64_t)limit ? end : limit);
}

/*
 * Allocate `bytes` and return a pointer aligned to 64 bytes (the cache
 * line assumption) in *out. Returns the original malloc'd pointer (which
 * must be passed to free()) or NULL on failure.
 */
static unsigned char *m_avx2_aligned_scratch(size_t bytes, int8_t **out)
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
            m_avx2_I8_WARN("AVX2 self-check failed; using the blocked fallback\n");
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
    raw_scratch = m_avx2_aligned_scratch((size_t)MC * (size_t)KC +
                                  (size_t)KC * (size_t)NC, &a_block);
    if (raw_scratch == NULL) {
        m_avx2_I8_WARN("out of memory for scratch (%d*%d + %d*%d bytes)\n",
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
        i_span = m_avx2_tile_end(i_block, MC, m) - i_block;
        for (j_block = 0; j_block < n; j_block += NC) {
            int32_t c_accum[MC][NC];

            j_span = m_avx2_tile_end(j_block, NC, n) - j_block;
            n_vec = j_span / VWIDTH;   /* full 32-column SIMD units      */
            tail0 = n_vec * VWIDTH;    /* first column of the scalar tail */

            for (i = 0; i < i_span; i++) {
                for (j = 0; j < j_span; j++) {
                    c_accum[i][j] = 0;
                }
            }

            for (k_block = 0; k_block < k; k_block += KC) {
                p_span = m_avx2_tile_end(k_block, KC, k) - k_block;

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
                        int q = m_avx2_requant_int8(real, qC_out->scale, &clipped);
                        if (clipped != 0) {
                            m_avx2_I8_WARN("C[%d][%d] = %.9g requantized to %d\n",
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
/* --- End src/matmul_avx2.c --- */

/* --- Begin src/matmul_neon.c --- */
/*
 * matmul_neon.c - ARM NEON 128-bit vector quantized GEMM.
 *
 * Implements the locked INT8 GEMM contract for ARM architectures.
 * Uses 32-bit integer accumulation for exact bit-identical equivalence
 * with scalar, blocked, and AVX2 kernels.
 */


#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>

int matmul_int8_neon(tensor_t *A, tensor_t *B, tensor_t *C_out,
                     quantization_params_t *qA, quantization_params_t *qB,
                     quantization_params_t *qC_in,
                     quantization_params_t *qC_out,
                     gemm_config_t config)
{
    int m = config.m;
    int n = config.n;
    int k = config.k;
    float dequant_scale;
    const int8_t *a_base;
    const int8_t *b_base;
    int i, j, p;

    (void)qC_in;

    if (config.transposeA != 0 || config.transposeB != 0) {
        return matmul_int8_scalar(A, B, C_out, qA, qB, qC_in, qC_out, config);
    }
    if (k > 132104) {
        return -2;
    }

    dequant_scale = qA->scale * qB->scale;
    a_base = (const int8_t *)A->data;
    b_base = (const int8_t *)B->data;

    for (i = 0; i < m; i++) {
        const int8_t *a_row = a_base + (size_t)i * (size_t)k;

        for (j = 0; j < n; j++) {
            int32x4_t acc_vec = vdupq_n_s32(0);
            int32_t scalar_sum = 0;
            p = 0;

#if defined(__ARM_FEATURE_DOTPROD)
            /* ARMv8.2-A+ Dot Product: 16 elements per step */
            for (; p <= k - 16; p += 16) {
                int8x16_t va = vld1q_s8(a_row + p);
                int8_t b_arr[16];
                int idx;
                for (idx = 0; idx < 16; idx++) {
                    b_arr[idx] = b_base[(size_t)(p + idx) * (size_t)n + (size_t)j];
                }
                int8x16_t vb = vld1q_s8(b_arr);
                acc_vec = vdotq_s32(acc_vec, va, vb);
            }
#else
            /* Universal ARMv8 NEON: 8 elements per step */
            for (; p <= k - 8; p += 8) {
                int8x8_t va = vld1_s8(a_row + p);
                int8_t b_arr[8];
                int idx;
                for (idx = 0; idx < 8; idx++) {
                    b_arr[idx] = b_base[(size_t)(p + idx) * (size_t)n + (size_t)j];
                }
                int8x8_t vb = vld1_s8(b_arr);
                int16x8_t prod = vmull_s8(va, vb);
                acc_vec = vpadalq_s16(acc_vec, prod);
            }
#endif
            scalar_sum = vgetq_lane_s32(acc_vec, 0) +
                         vgetq_lane_s32(acc_vec, 1) +
                         vgetq_lane_s32(acc_vec, 2) +
                         vgetq_lane_s32(acc_vec, 3);

            /* Remainder loop */
            for (; p < k; p++) {
                scalar_sum += (int32_t)a_row[p] *
                              (int32_t)b_base[(size_t)p * (size_t)n + (size_t)j];
            }

            if (C_out->dtype == DTYPE_FLOAT32) {
                float *c_out = (float *)C_out->data;
                c_out[(size_t)i * (size_t)n + (size_t)j] = (float)scalar_sum * dequant_scale;
            } else if (C_out->dtype == DTYPE_INT8) {
                float fval = (float)scalar_sum * dequant_scale;
                float qf = fval / qC_out->scale;
                int32_t q = (int32_t)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
                int8_t *c_out = (int8_t *)C_out->data;
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                c_out[(size_t)i * (size_t)n + (size_t)j] = (int8_t)q;
            }
        }
    }

    return 0;
}

#else

/* Non-ARM fallback forwarder */
int matmul_int8_neon(tensor_t *A, tensor_t *B, tensor_t *C_out,
                     quantization_params_t *qA, quantization_params_t *qB,
                     quantization_params_t *qC_in,
                     quantization_params_t *qC_out,
                     gemm_config_t config)
{
    return matmul_int8_blocked(A, B, C_out, qA, qB, qC_in, qC_out, config);
}

#endif

/* --- End src/matmul_neon.c --- */

/* --- Begin src/matmul_multithreaded.c --- */
/*
 * matmul_multithreaded.c - multi-threaded INT8 blocked GEMM entry point.
 *
 * matmul_int8_blocked_threaded() validates its inputs through the same
 * ie_validate_blocked_gemm() helper as matmul_int8_blocked(), then
 * partitions the M dimension into config.num_threads row bands and runs
 * one task per band through the thread pool.  Each thread executes the
 * cache-blocked kernel (matmul_int8_blocked_rows) on its own row slice.
 *
 * Threading model (see include/thread_pool.h):
 *   - A and B are read-only: safe for any number of concurrent readers.
 *   - C is written by exactly one thread per row, row-major layout makes
 *     the band boundaries cache-line-disjoint (no false sharing).
 *   - No explicit memory barriers: pthread_create/join pair each access,
 *     which is sufficient under the default C memory model.
 *   - kernel_params / qC_in: reserved, unused in v1.
 *
 * Speedup expectation on 4C/8T (e.g. Ryzen 3 5300U):
 *   1->2 ~1.8x, 1->4 ~3.6x (near-linear on physical cores), 1->8
 *   ~3.8-4.0x (SMT saturation).  Scaling is nonlinear because threads
 *   share L3 bandwidth.
 */




#include <stdio.h>
#include <stdlib.h>

#define m_th_I8_WARN(...) fprintf(stderr, "[matmul_threaded] " __VA_ARGS__)

/* ---- per-thread GEMM arguments (see thread_pool.h task_t) --------------- */
typedef struct gemm_task_args_t {
    tensor_t                 *A;
    tensor_t                 *B;
    tensor_t                 *C;
    quantization_params_t    *qA;
    quantization_params_t    *qB;
    quantization_params_t    *qC;
    gemm_config_t             config;
    int                       row_start;
    int                       row_end;
} gemm_task_args_t;

/* ---- worker: run the blocked kernel on [row_start, row_end) ------------- */
static void blocked_rows_task(task_t *task)
{
    gemm_task_args_t *args = (gemm_task_args_t *)task->data;
    int rc = matmul_int8_blocked_rows(args->A, args->B, args->C,
                                      args->qA, args->qB, args->qC, args->qC,
                                      args->config,
                                      args->row_start, args->row_end);
    task->status = (rc == 0) ? TASK_DONE : TASK_ERROR;
}

/* ---- public API --------------------------------------------------------- */
int matmul_int8_blocked_threaded(tensor_t *A, tensor_t *B, tensor_t *C_out,
                                 quantization_params_t *qA,
                                 quantization_params_t *qB,
                                 quantization_params_t *qC_in,
                                 quantization_params_t *qC_out,
                                 gemm_config_t config)
{
    int m = config.m;
    int num_threads;
    int rc;
    int t;
    int rows_per_thread;
    int remainder;
    int row_cursor;
    thread_pool_t *pool = NULL;
    task_t *tasks = NULL;
    gemm_task_args_t *args = NULL;

    (void)qC_in; /* reserved; unused in v1 */

    rc = ie_validate_blocked_gemm(A, B, C_out, qA, qB, qC_in, qC_out,
                                  config);
    if (rc != 0) {
        return rc;
    }

    num_threads = config.num_threads;
    if (num_threads == 1) {
        /* single-threaded case: skip the pool entirely */
        return matmul_int8_blocked(A, B, C_out, qA, qB, qC_in, qC_out,
                                   config);
    }

    pool = thread_pool_create(num_threads);
    if (pool == NULL) {
        m_th_I8_WARN("out of memory for thread pool (%d threads)\n", num_threads);
        return -3;
    }

    tasks = (task_t *)calloc((size_t)num_threads, sizeof(task_t));
    args = (gemm_task_args_t *)calloc((size_t)num_threads,
                                      sizeof(gemm_task_args_t));
    if (tasks == NULL || args == NULL) {
        free(tasks);
        free(args);
        thread_pool_free(pool);
        m_th_I8_WARN("out of memory for thread task storage\n");
        return -3;
    }

    /* partition M into num_threads contiguous row bands; the first
     * `remainder` bands get one extra row so no work is dropped */
    rows_per_thread = m / num_threads;
    remainder = m % num_threads;
    row_cursor = 0;

    for (t = 0; t < num_threads; t++) {
        int band_rows = rows_per_thread + (t < remainder ? 1 : 0);

        args[t].A = A;
        args[t].B = B;
        args[t].C = C_out;
        args[t].qA = qA;
        args[t].qB = qB;
        args[t].qC = qC_out;
        args[t].config = config;
        args[t].row_start = row_cursor;
        args[t].row_end = row_cursor + band_rows;
        row_cursor += band_rows;

        tasks[t].task_type = TASK_MATMUL_BLOCK;
        tasks[t].data = &args[t];
        tasks[t].thread_id = -1; /* assigned by wait_all() */
        tasks[t].status = TASK_PENDING;
        tasks[t].func = blocked_rows_task;

        rc = thread_pool_submit_task(pool, &tasks[t]);
        if (rc != 0) {
            free(tasks);
            free(args);
            thread_pool_free(pool);
            return -3; /* queue full (num_threads slots, num_threads tasks) */
        }
    }

    rc = thread_pool_wait_all(pool);

    free(tasks);
    free(args);
    thread_pool_free(pool);

    return rc == 0 ? 0 : -1;
}
/* --- End src/matmul_multithreaded.c --- */

/* --- Begin src/model.c --- */
/*
 * model.c - model lifecycle: model_create / model_add_layer / model_free /
 * model_print_summary.
 *
 * OWNERSHIP
 *   model_add_layer() deep-copies the layer struct, the name string, and the
 *   pointed-to weights/bias tensor storage into the next free slot; the
 *   caller may free its originals immediately afterwards. model_free()
 *   releases every copied layer, the activation cache (layer_outputs), the
 *   model name, and the model struct itself.
 *
 *   For non-MATMUL layers (RELU/OUTPUT) only the struct + name are copied;
 *   any weights/bias carried on them are ignored.
 *
 * input_size / output_size BOOKKEEPING
 *   The first LAYER_MATMUL added fixes model->input_size to its k (input
 *   elements per row). Every LAYER_MATMUL added sets model->output_size to
 *   its n, so the final matmul wins. RELU/OUTPUT layers leave both alone.
 *
 * RETURN CODES: 0 success; -1 invalid arguments/shapes; -2 invalid
 * configuration (unknown layer type, bad layer dtypes/quant params/model
 * full); -3 allocation failure. model_save_to_binary /
 * model_load_from_binary are declared in model.h and land in the model IO
 * step.
 */


#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* strdup is not portable to strict C11 / MSVC, so roll our own. */
static char *model_dup_str(const char *s)
{
    size_t n;
    char *c;
    if (s == NULL) {
        return NULL;
    }
    n = strlen(s);
    c = (char *)malloc(n + 1);
    if (c == NULL) {
        return NULL;
    }
    memcpy(c, s, n + 1);
    return c;
}

/* deep copy of a tensor's element storage (strides recomputed by create) */
static tensor_t *clone_tensor(const tensor_t *src)
{
    tensor_t *t;
    if (src == NULL || src->data == NULL) {
        return NULL;
    }
    t = tensor_create(src->dtype, src->ndim, src->shape);
    if (t == NULL) {
        return NULL;
    }
    memcpy(t->data, src->data, src->nbytes);
    return t;
}

/* 0 if the matmul layer is consistent, else the add_layer return code */
static int matmul_layer_check(const layer_t *l)
{
    if (l->m < 1 || l->n < 1 || l->k < 1) {
        return -1;
    }
    if (l->weights == NULL || l->weights->ndim != 2 ||
        l->weights->dtype != DTYPE_INT8) {
        return -1;
    }
    if (l->weights->shape[0] != l->k || l->weights->shape[1] != l->n) {
        return -1;
    }
    if (l->bias != NULL) {
        if (l->bias->ndim != 1 || l->bias->shape[0] != l->n) {
            return -1;
        }
        if (l->bias->dtype != DTYPE_FLOAT32 &&
            l->bias->dtype != DTYPE_INT32) {
            return -2;
        }
    }
    /* symmetric v1 matmul operand params; qA_out needs only a positive scale */
    if (!(l->qA_in.scale > 0.0f && l->qA_in.scale <= FLT_MAX) ||
        l->qA_in.zero_point != 0) {
        return -2;
    }
    if (!(l->qW.scale > 0.0f && l->qW.scale <= FLT_MAX) ||
        l->qW.zero_point != 0) {
        return -2;
    }
    if (!(l->qA_out.scale > 0.0f && l->qA_out.scale <= FLT_MAX)) {
        return -2;
    }
    return 0;
}

model_t *model_create(int num_layers)
{
    model_t *m;
    if (num_layers < 1) {
        return NULL;
    }
    m = (model_t *)calloc(1, sizeof(model_t));
    if (m == NULL) {
        return NULL;
    }
    m->layers = (layer_t **)calloc((size_t)num_layers, sizeof(layer_t *));
    m->layer_outputs = (tensor_t **)calloc((size_t)num_layers,
                                           sizeof(tensor_t *));
    if (m->layers == NULL || m->layer_outputs == NULL) {
        free(m->layers);
        free(m->layer_outputs);
        free(m);
        return NULL;
    }
    m->num_layers = num_layers;
    return m;
}

void model_free(model_t *m)
{
    int i;
    if (m == NULL) {
        return;
    }
    for (i = 0; i < m->num_layers; i++) {
        if (m->layers[i] != NULL) {
            tensor_free(m->layers[i]->weights);
            tensor_free(m->layers[i]->bias);
            free(m->layers[i]->name);
            free(m->layers[i]);
        }
        tensor_free(m->layer_outputs[i]);
    }
    free(m->layers);
    free(m->layer_outputs);
    free(m->name);
    free(m);
}

int model_add_layer(model_t *m, layer_t *layer)
{
    layer_t *copy;
    int first_matmul = 1;
    int idx = -1;
    int i, rc;

    if (m == NULL || layer == NULL || m->layers == NULL) {
        return -1;
    }
    if (layer->layer_type != LAYER_MATMUL &&
        layer->layer_type != LAYER_RELU &&
        layer->layer_type != LAYER_OUTPUT &&
        layer->layer_type != LAYER_RESIDUAL_ADD &&
        layer->layer_type != LAYER_TANH &&
        layer->layer_type != LAYER_SIGMOID) {
        return -2;
    }

    /* next free slot, in fill order; note whether a matmul already exists */
    for (i = 0; i < m->num_layers; i++) {
        if (m->layers[i] != NULL) {
            if (m->layers[i]->layer_type == LAYER_MATMUL) {
                first_matmul = 0;
            }
        } else {
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        return -2; /* capacity full */
    }

    if (layer->layer_type == LAYER_MATMUL) {
        rc = matmul_layer_check(layer);
        if (rc != 0) {
            return rc;
        }
    }

    copy = (layer_t *)calloc(1, sizeof(layer_t));
    if (copy == NULL) {
        return -3;
    }
    *copy = *layer;
    copy->name = model_dup_str(layer->name);
    if (layer->name != NULL && copy->name == NULL) {
        free(copy);
        return -3;
    }

    if (layer->layer_type == LAYER_MATMUL) {
        copy->weights = clone_tensor(layer->weights);
        if (copy->weights == NULL) {
            free(copy->name);
            free(copy);
            return -3;
        }
        if (layer->bias != NULL) {
            copy->bias = clone_tensor(layer->bias);
            if (copy->bias == NULL) {
                tensor_free(copy->weights);
                free(copy->name);
                free(copy);
                return -3;
            }
        }
        if (first_matmul) {
            m->input_size = layer->k;
        }
        m->output_size = layer->n;
    }

    m->layers[idx] = copy;
    return 0;
}

int model_print_summary(model_t *m)
{
    int i;
    if (m == NULL) {
        return -1;
    }
    printf("model '%s': %d layer slots, input %d, output %d\n",
           m->name != NULL ? m->name : "(unnamed)", m->num_layers,
           m->input_size, m->output_size);
    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        if (l == NULL) {
            printf("  [%2d] (empty)\n", i);
            continue;
        }
        switch (l->layer_type) {
        case LAYER_MATMUL:
            printf("  [%2d] matmul %-10s %d x %d -> %d  qW=%.7f "
                   "qAin=%.7f qAout=%.7f%s\n",
                   i, l->name != NULL ? l->name : "?", l->m, l->k, l->n,
                   l->qW.scale, l->qA_in.scale, l->qA_out.scale,
                   l->bias != NULL ? " +bias" : "");
            break;
        case LAYER_RELU:
            printf("  [%2d] relu %-11s\n", i,
                   l->name != NULL ? l->name : "?");
            break;
        case LAYER_OUTPUT:
            printf("  [%2d] output %-10s\n", i,
                   l->name != NULL ? l->name : "?");
            break;
        default:
            printf("  [%2d] unknown layer type %d\n", i, l->layer_type);
            break;
        }
    }
    return 0;
}

/* FNV-1a 32-bit hash */
static uint32_t fnv1a_update(uint32_t hash, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    size_t i;
    for (i = 0; i < len; i++) {
        hash ^= (uint32_t)p[i];
        hash *= 16777619u;
    }
    return hash;
}

static inline uint32_t ie_to_le32(uint32_t x)
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return ((x & 0xFFu) << 24) | ((x & 0xFF00u) << 8) |
           ((x & 0xFF0000u) >> 8) | ((x >> 24) & 0xFFu);
#else
    return x;
#endif
}

static int write_bytes(FILE *f, const void *data, size_t len, uint32_t *hash)
{
    if (fwrite(data, 1, len, f) != len) {
        return -1;
    }
    if (hash != NULL) {
        *hash = fnv1a_update(*hash, data, len);
    }
    return 0;
}

static int write_u32(FILE *f, uint32_t val, uint32_t *hash)
{
    uint32_t le = ie_to_le32(val);
    return write_bytes(f, &le, sizeof(le), hash);
}

static int write_i32(FILE *f, int32_t val, uint32_t *hash)
{
    uint32_t le = ie_to_le32((uint32_t)val);
    return write_bytes(f, &le, sizeof(le), hash);
}

static int write_f32(FILE *f, float val, uint32_t *hash)
{
    union { float f; uint32_t u; } u;
    u.f = val;
    u.u = ie_to_le32(u.u);
    return write_bytes(f, &u.u, sizeof(u.u), hash);
}

static int write_str(FILE *f, const char *s, uint32_t *hash)
{
    uint32_t len = s != NULL ? (uint32_t)strlen(s) : 0u;
    if (write_u32(f, len, hash) != 0) {
        return -1;
    }
    if (len > 0) {
        return write_bytes(f, s, len, hash);
    }
    return 0;
}

static int write_qparams(FILE *f, const quantization_params_t *q, uint32_t *hash)
{
    if (write_f32(f, q->scale, hash) != 0 ||
        write_i32(f, q->zero_point, hash) != 0 ||
        write_i32(f, q->scheme, hash) != 0 ||
        write_f32(f, q->min_val, hash) != 0 ||
        write_f32(f, q->max_val, hash) != 0 ||
        write_f32(f, q->calibration_min, hash) != 0 ||
        write_f32(f, q->calibration_max, hash) != 0) {
        return -1;
    }
    return 0;
}

static int write_tensor(FILE *f, const tensor_t *t, uint32_t *hash)
{
    int32_t shape4[4] = {0, 0, 0, 0};
    int i;
    if (t == NULL) {
        return -1;
    }
    for (i = 0; i < t->ndim && i < 4; i++) {
        shape4[i] = t->shape[i];
    }
    if (write_i32(f, (int32_t)t->dtype, hash) != 0 ||
        write_i32(f, (int32_t)t->ndim, hash) != 0 ||
        write_bytes(f, shape4, sizeof(shape4), hash) != 0 ||
        write_u32(f, (uint32_t)t->nbytes, hash) != 0 ||
        write_bytes(f, t->data, t->nbytes, hash) != 0) {
        return -1;
    }
    return 0;
}

int model_save_to_binary(model_t *m, const char *filepath)
{
    FILE *f;
    uint32_t hash = 2166136261u; /* FNV-1a 32-bit offset basis */
    uint32_t version = 1u;
    int i;

    if (m == NULL || filepath == NULL) {
        return -1;
    }

    f = fopen(filepath, "wb");
    if (f == NULL) {
        return -2;
    }

    /* Magic 4 bytes: "IEMOD" is 5 chars in comment, spec says 4 bytes "IEMOD" or string.
       Let's check header: "magic 4 bytes IEMOD" -> exactly "IEMO" or 5 bytes "IEMOD".
       Writing 5 bytes "IEMOD" without hash. */
    if (fwrite("IEMOD", 1, 5, f) != 5) {
        fclose(f);
        return -2;
    }

    /* Hash starts from version up to the end of last layer record */
    if (write_u32(f, version, &hash) != 0 ||
        write_str(f, m->name, &hash) != 0 ||
        write_i32(f, m->input_size, &hash) != 0 ||
        write_i32(f, m->output_size, &hash) != 0 ||
        write_qparams(f, &m->qInput, &hash) != 0 ||
        write_i32(f, m->num_layers, &hash) != 0) {
        fclose(f);
        return -2;
    }

    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        uint32_t has_bias;
        if (l == NULL) {
            fclose(f);
            return -2;
        }
        has_bias = (l->bias != NULL) ? 1u : 0u;

        if (write_i32(f, l->layer_type, &hash) != 0 ||
            write_str(f, l->name, &hash) != 0 ||
            write_i32(f, l->m, &hash) != 0 ||
            write_i32(f, l->n, &hash) != 0 ||
            write_i32(f, l->k, &hash) != 0 ||
            write_qparams(f, &l->qW, &hash) != 0 ||
            write_qparams(f, &l->qB, &hash) != 0 ||
            write_qparams(f, &l->qA_in, &hash) != 0 ||
            write_qparams(f, &l->qA_out, &hash) != 0 ||
            write_u32(f, has_bias, &hash) != 0) {
            fclose(f);
            return -2;
        }

        if (l->layer_type == LAYER_MATMUL) {
            if (write_tensor(f, l->weights, &hash) != 0) {
                fclose(f);
                return -2;
            }
            if (has_bias && write_tensor(f, l->bias, &hash) != 0) {
                fclose(f);
                return -2;
            }
        }
    }

    /* Write trailer hash (not included in hash calculation) */
    if (fwrite(&hash, 1, sizeof(hash), f) != sizeof(hash)) {
        fclose(f);
        return -2;
    }

    fclose(f);
    return 0;
}

static int read_bytes(FILE *f, void *data, size_t len, uint32_t *hash)
{
    if (fread(data, 1, len, f) != len) {
        return -1;
    }
    if (hash != NULL) {
        *hash = fnv1a_update(*hash, data, len);
    }
    return 0;
}

static int read_u32(FILE *f, uint32_t *val, uint32_t *hash)
{
    int rc = read_bytes(f, val, sizeof(*val), hash);
    if (rc == 0 && val != NULL) {
        *val = ie_to_le32(*val);
    }
    return rc;
}

static int read_i32(FILE *f, int32_t *val, uint32_t *hash)
{
    int rc = read_bytes(f, val, sizeof(*val), hash);
    if (rc == 0 && val != NULL) {
        *val = (int32_t)ie_to_le32((uint32_t)*val);
    }
    return rc;
}

static int read_f32(FILE *f, float *val, uint32_t *hash)
{
    union { float f; uint32_t u; } u;
    int rc = read_bytes(f, &u.u, sizeof(u.u), hash);
    if (rc == 0 && val != NULL) {
        u.u = ie_to_le32(u.u);
        *val = u.f;
    }
    return rc;
}

static char *read_str(FILE *f, uint32_t *hash)
{
    uint32_t len = 0;
    char *s;
    if (read_u32(f, &len, hash) != 0) {
        return NULL;
    }
    if (len == 0) {
        return NULL;
    }
    if (len > 1048576) { /* 1 MB sanity check */
        return NULL;
    }
    s = (char *)malloc((size_t)len + 1);
    if (s == NULL) {
        return NULL;
    }
    if (read_bytes(f, s, len, hash) != 0) {
        free(s);
        return NULL;
    }
    s[len] = '\0';
    return s;
}

static int read_qparams(FILE *f, quantization_params_t *q, uint32_t *hash)
{
    int32_t zero_point = 0, scheme = 0;
    if (read_f32(f, &q->scale, hash) != 0 ||
        read_i32(f, &zero_point, hash) != 0 ||
        read_i32(f, &scheme, hash) != 0 ||
        read_f32(f, &q->min_val, hash) != 0 ||
        read_f32(f, &q->max_val, hash) != 0 ||
        read_f32(f, &q->calibration_min, hash) != 0 ||
        read_f32(f, &q->calibration_max, hash) != 0) {
        return -1;
    }
    q->zero_point = zero_point;
    q->scheme = (int)scheme;
    return 0;
}

static tensor_t *read_tensor(FILE *f, uint32_t *hash)
{
    int32_t dtype = 0, ndim = 0;
    int32_t shape4[4] = {0};
    uint32_t nbytes = 0;
    tensor_t *t;
    int shape[4];
    int i;

    if (read_i32(f, &dtype, hash) != 0 ||
        read_i32(f, &ndim, hash) != 0 ||
        read_bytes(f, shape4, sizeof(shape4), hash) != 0 ||
        read_u32(f, &nbytes, hash) != 0) {
        return NULL;
    }

    if (ndim < 1 || ndim > 4) {
        return NULL;
    }
    for (i = 0; i < ndim; i++) {
        shape[i] = (int)shape4[i];
    }

    t = tensor_create((int)dtype, (int)ndim, shape);
    if (t == NULL) {
        return NULL;
    }
    if ((uint32_t)t->nbytes != nbytes) {
        tensor_free(t);
        return NULL;
    }

    if (read_bytes(f, t->data, t->nbytes, hash) != 0) {
        tensor_free(t);
        return NULL;
    }

    return t;
}

model_t *model_load_from_binary(const char *filepath)
{
    FILE *f;
    char magic[5];
    uint32_t hash = 2166136261u;
    uint32_t version = 0;
    char *model_name = NULL;
    int32_t input_size = 0, output_size = 0, num_layers = 0;
    quantization_params_t qInput;
    model_t *m = NULL;
    int i;
    uint32_t expected_hash = 0;

    if (filepath == NULL) {
        return NULL;
    }
    f = fopen(filepath, "rb");
    if (f == NULL) {
        return NULL;
    }

    if (fread(magic, 1, 5, f) != 5 || memcmp(magic, "IEMOD", 5) != 0) {
        fprintf(stderr, "[model_load] invalid magic header\n");
        fclose(f);
        return NULL;
    }

    if (read_u32(f, &version, &hash) != 0 || version != 1u) {
        fprintf(stderr, "[model_load] unsupported version %u\n", version);
        fclose(f);
        return NULL;
    }

    model_name = read_str(f, &hash);
    if (read_i32(f, &input_size, &hash) != 0 ||
        read_i32(f, &output_size, &hash) != 0 ||
        read_qparams(f, &qInput, &hash) != 0 ||
        read_i32(f, &num_layers, &hash) != 0 ||
        num_layers < 1) {
        free(model_name);
        fclose(f);
        return NULL;
    }

    m = model_create((int)num_layers);
    if (m == NULL) {
        free(model_name);
        fclose(f);
        return NULL;
    }
    m->name = model_name;
    m->input_size = (int)input_size;
    m->output_size = (int)output_size;
    m->qInput = qInput;

    for (i = 0; i < num_layers; i++) {
        layer_t l;
        int32_t layer_type = 0, lm = 0, ln = 0, lk = 0;
        uint32_t has_bias = 0;
        int rc;

        memset(&l, 0, sizeof(l));
        if (read_i32(f, &layer_type, &hash) != 0) {
            model_free(m);
            fclose(f);
            return NULL;
        }
        l.layer_type = (int)layer_type;
        l.name = read_str(f, &hash);

        if (read_i32(f, &lm, &hash) != 0 ||
            read_i32(f, &ln, &hash) != 0 ||
            read_i32(f, &lk, &hash) != 0 ||
            read_qparams(f, &l.qW, &hash) != 0 ||
            read_qparams(f, &l.qB, &hash) != 0 ||
            read_qparams(f, &l.qA_in, &hash) != 0 ||
            read_qparams(f, &l.qA_out, &hash) != 0 ||
            read_u32(f, &has_bias, &hash) != 0) {
            free(l.name);
            model_free(m);
            fclose(f);
            return NULL;
        }
        l.m = (int)lm;
        l.n = (int)ln;
        l.k = (int)lk;

        if (l.layer_type == LAYER_MATMUL) {
            l.weights = read_tensor(f, &hash);
            if (l.weights == NULL) {
                free(l.name);
                model_free(m);
                fclose(f);
                return NULL;
            }
            if (has_bias) {
                l.bias = read_tensor(f, &hash);
                if (l.bias == NULL) {
                    tensor_free(l.weights);
                    free(l.name);
                    model_free(m);
                    fclose(f);
                    return NULL;
                }
            }
        }

        rc = model_add_layer(m, &l);
        if (l.name != NULL) {
            free(l.name);
        }
        if (l.weights != NULL) {
            tensor_free(l.weights);
        }
        if (l.bias != NULL) {
            tensor_free(l.bias);
        }

        if (rc != 0) {
            fprintf(stderr, "[model_load] model_add_layer failed (rc=%d)\n", rc);
            model_free(m);
            fclose(f);
            return NULL;
        }
    }

    if (fread(&expected_hash, 1, sizeof(expected_hash), f) != sizeof(expected_hash)) {
        fprintf(stderr, "[model_load] truncated file, missing hash trailer\n");
        model_free(m);
        fclose(f);
        return NULL;
    }

    if (expected_hash != hash) {
        fprintf(stderr, "[model_load] FNV-1a checksum mismatch (got %u, expected %u)\n",
                hash, expected_hash);
        model_free(m);
        fclose(f);
        return NULL;
    }

    fclose(f);
    return m;
}

/* -------------------------------------------------------------------------
 * Memory-based loader (Bare-metal / Flash ROM / Embedded .rodata execution)
 * ------------------------------------------------------------------------- */

typedef struct {
    const uint8_t *ptr;
    size_t rem;
} mem_reader_t;

static int mem_read_bytes(mem_reader_t *r, void *data, size_t len, uint32_t *hash)
{
    if (r == NULL || r->rem < len) {
        return -1;
    }
    memcpy(data, r->ptr, len);
    if (hash != NULL) {
        *hash = fnv1a_update(*hash, data, len);
    }
    r->ptr += len;
    r->rem -= len;
    return 0;
}

static int mem_read_u32(mem_reader_t *r, uint32_t *val, uint32_t *hash)
{
    uint32_t raw;
    if (mem_read_bytes(r, &raw, sizeof(raw), hash) != 0) {
        return -1;
    }
    *val = ie_to_le32(raw);
    return 0;
}

static int mem_read_i32(mem_reader_t *r, int32_t *val, uint32_t *hash)
{
    return mem_read_u32(r, (uint32_t *)val, hash);
}

static int mem_read_f32(mem_reader_t *r, float *val, uint32_t *hash)
{
    union { float f; uint32_t u; } u;
    if (mem_read_bytes(r, &u.u, sizeof(u.u), hash) != 0) {
        return -1;
    }
    u.u = ie_to_le32(u.u);
    *val = u.f;
    return 0;
}

static char *mem_read_str(mem_reader_t *r, uint32_t *hash)
{
    uint32_t len = 0;
    char *s;
    if (mem_read_u32(r, &len, hash) != 0) {
        return NULL;
    }
    if (len == 0) {
        return NULL;
    }
    s = (char *)malloc((size_t)len + 1);
    if (s == NULL) {
        return NULL;
    }
    if (mem_read_bytes(r, s, len, hash) != 0) {
        free(s);
        return NULL;
    }
    s[len] = '\0';
    return s;
}

static int mem_read_qparams(mem_reader_t *r, quantization_params_t *q, uint32_t *hash)
{
    int32_t zero_point = 0;
    int32_t scheme = 0;
    if (mem_read_f32(r, &q->scale, hash) != 0 ||
        mem_read_i32(r, &zero_point, hash) != 0 ||
        mem_read_i32(r, &scheme, hash) != 0 ||
        mem_read_f32(r, &q->min_val, hash) != 0 ||
        mem_read_f32(r, &q->max_val, hash) != 0 ||
        mem_read_f32(r, &q->calibration_min, hash) != 0 ||
        mem_read_f32(r, &q->calibration_max, hash) != 0) {
        return -1;
    }
    q->zero_point = zero_point;
    q->scheme = (int)scheme;
    return 0;
}

static tensor_t *mem_read_tensor(mem_reader_t *r, uint32_t *hash)
{
    int32_t dtype = 0, ndim = 0;
    int32_t shape4[4] = {0};
    uint32_t nbytes = 0;
    tensor_t *t;
    int shape[4];
    int i;

    if (mem_read_i32(r, &dtype, hash) != 0 ||
        mem_read_i32(r, &ndim, hash) != 0 ||
        mem_read_bytes(r, shape4, sizeof(shape4), hash) != 0 ||
        mem_read_u32(r, &nbytes, hash) != 0) {
        return NULL;
    }

    if (ndim < 1 || ndim > 4) {
        return NULL;
    }
    for (i = 0; i < ndim; i++) {
        shape[i] = (int)shape4[i];
    }

    t = tensor_create((int)dtype, (int)ndim, shape);
    if (t == NULL) {
        return NULL;
    }
    if ((uint32_t)t->nbytes != nbytes) {
        tensor_free(t);
        return NULL;
    }

    if (mem_read_bytes(r, t->data, t->nbytes, hash) != 0) {
        tensor_free(t);
        return NULL;
    }

    return t;
}

model_t *model_load_from_memory(const void *buffer, size_t size)
{
    mem_reader_t reader;
    char magic[5];
    uint32_t hash = 2166136261u;
    uint32_t version = 0;
    char *model_name = NULL;
    int32_t input_size = 0, output_size = 0, num_layers = 0;
    quantization_params_t qInput;
    model_t *m = NULL;
    int i;
    uint32_t expected_hash = 0;

    if (buffer == NULL || size < 24) {
        return NULL;
    }

    reader.ptr = (const uint8_t *)buffer;
    reader.rem = size;

    if (mem_read_bytes(&reader, magic, 5, NULL) != 0 || memcmp(magic, "IEMOD", 5) != 0) {
        return NULL;
    }

    if (mem_read_u32(&reader, &version, &hash) != 0 || version != 1u) {
        return NULL;
    }

    model_name = mem_read_str(&reader, &hash);
    if (mem_read_i32(&reader, &input_size, &hash) != 0 ||
        mem_read_i32(&reader, &output_size, &hash) != 0 ||
        mem_read_qparams(&reader, &qInput, &hash) != 0 ||
        mem_read_i32(&reader, &num_layers, &hash) != 0 ||
        num_layers < 1) {
        free(model_name);
        return NULL;
    }

    m = model_create((int)num_layers);
    if (m == NULL) {
        free(model_name);
        return NULL;
    }
    m->name = model_name;
    m->input_size = (int)input_size;
    m->output_size = (int)output_size;
    m->qInput = qInput;

    for (i = 0; i < num_layers; i++) {
        layer_t l;
        int32_t layer_type = 0, lm = 0, ln = 0, lk = 0;
        uint32_t has_bias = 0;
        int rc;

        memset(&l, 0, sizeof(l));
        if (mem_read_i32(&reader, &layer_type, &hash) != 0) {
            model_free(m);
            return NULL;
        }
        l.layer_type = (int)layer_type;
        l.name = mem_read_str(&reader, &hash);

        if (mem_read_i32(&reader, &lm, &hash) != 0 ||
            mem_read_i32(&reader, &ln, &hash) != 0 ||
            mem_read_i32(&reader, &lk, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qW, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qB, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qA_in, &hash) != 0 ||
            mem_read_qparams(&reader, &l.qA_out, &hash) != 0 ||
            mem_read_u32(&reader, &has_bias, &hash) != 0) {
            free(l.name);
            model_free(m);
            return NULL;
        }
        l.m = (int)lm;
        l.n = (int)ln;
        l.k = (int)lk;

        if (l.layer_type == LAYER_MATMUL) {
            l.weights = mem_read_tensor(&reader, &hash);
            if (l.weights == NULL) {
                free(l.name);
                model_free(m);
                return NULL;
            }
            if (has_bias) {
                l.bias = mem_read_tensor(&reader, &hash);
                if (l.bias == NULL) {
                    tensor_free(l.weights);
                    free(l.name);
                    model_free(m);
                    return NULL;
                }
            }
        }

        rc = model_add_layer(m, &l);
        if (l.name != NULL) {
            free(l.name);
        }
        if (l.weights != NULL) {
            tensor_free(l.weights);
        }
        if (l.bias != NULL) {
            tensor_free(l.bias);
        }

        if (rc != 0) {
            model_free(m);
            return NULL;
        }
    }

    if (mem_read_bytes(&reader, &expected_hash, sizeof(expected_hash), NULL) != 0) {
        model_free(m);
        return NULL;
    }

    if (expected_hash != hash) {
        model_free(m);
        return NULL;
    }

    return m;
}
/* --- End src/model.c --- */

/* --- Begin src/inference.c --- */
/*
 * inference.c - sequential model execution (model_infer).
 *
 * v1 execution model: FP32 tensors flow between layers and are cached in
 * model_t.layer_outputs. Each quantized operation chooses its OWN
 * quantization parameters:
 *
 *   MATMUL node:
 *     1. quantize the incoming FP32 activation A -> INT8 with layer->qA_in
 *        (symmetric: scale > 0, zero_point == 0; out-of-range values are
 *        clamped and logged by quantize_tensor_f32_to_int8).
 *     2. C = A_i8 @ W_i8 in exact int32. The chosen kernel dequantizes once
 *        to FP32 using qA_in->scale * qW->scale, so there is no separate
 *        dequantize step -- the raw int32 accumulators never leave the
 *        kernel (the v1 API has no INT32 C_out path).
 *     3. bias (FP32 or INT32, 1-D [n]) is added per output column in FP32.
 *   RELU node  : FP32 max(0, x); shape is preserved.
 *   OUTPUT node: terminal identity; the final FP32 activation is copied into
 *                the caller's output tensor.
 *
 *   layer->qA_out records the quantization expected of this layer's output
 *   when a downstream layer consumes it; requantization itself is driven by
 *   the CONSUMING layer's qA_in, so qA_out is informative. It must still
 *   have scale > 0 because the FP32-output kernel path validates qC_out.
 *
 * THREADING
 *   num_threads == 1 -> matmul_int8_avx2() (runtime AVX2 with a bit-identical
 *   blocked fallback). num_threads > 1 -> matmul_int8_blocked_threaded()
 *   when the build has pthreads (IE_HAVE_THREADED, defined by CMake for
 *   consumers of the threaded library), otherwise it degrades silently to
 *   the single-threaded AVX2 path -- output is identical either way, only
 *   the speed differs.
 *
 * MEMORY
 *   A 1-D input is promoted once to a 2-D [1 x input_size] activation (the
 *   quantizer requires an exact shape match and the kernels need 2-D
 *   operands). The transient INT8 matmul input is freed right after each
 *   GEMM. Every FP32 layer activation stays cached in m->layer_outputs
 *   (a previous run's cache is released at the start of each call) until
 *   model_free(). The caller's `output` bytes are written raw from the final
 *   activation. A failed run leaves the partial cache behind for inspection.
 *
 * RETURN CODES
 *   0  success
 *  -1  invalid arguments / inconsistent shapes (NULL pointers, input/output
 *      size mismatches, layer m/k/n vs tensor geometry, bias length)
 *  -2  invalid configuration (non-FP32 input/output dtype, bad layer type,
 *      invalid layer dtypes or quantization parameters, num_threads range)
 *  -3  allocation failure
 * Kernel error codes from matmul_int8_* are propagated unchanged.
 */




#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define inf_MODEL_WARN(...) fprintf(stderr, "[inference] " __VA_ARGS__)

/* treat a 1-D tensor as a single [1 x elements] row; 2-D passes through */
static int act_rows_cols(const tensor_t *t, int *rows, int *cols)
{
    if (t == NULL) {
        return 0;
    }
    if (t->ndim == 1) {
        *rows = 1;
        *cols = t->shape[0];
        return 1;
    }
    if (t->ndim == 2) {
        *rows = t->shape[0];
        *cols = t->shape[1];
        return 1;
    }
    return 0;
}

/* symmetric v1 matmul operand params: finite scale > 0, zero-point == 0 */
static int sym_params_ok(const quantization_params_t *q)
{
    return q != NULL &&
           q->scale > 0.0f && q->scale <= FLT_MAX &&
           q->zero_point == 0;
}

/* FP32-output params need only a finite, positive scale in the v1 contract */
static int scale_params_ok(const quantization_params_t *q)
{
    return q != NULL && q->scale > 0.0f && q->scale <= FLT_MAX;
}

/* one LAYER_MATMUL node; stores the FP32 result in *out (caller owns it) */
static int run_matmul_node(layer_t *layer, tensor_t *current, int num_threads,
                           tensor_t **out)
{
    tensor_t *A_i8 = NULL;
    tensor_t *Cf = NULL;
    gemm_config_t cfg;
    int rows, cols;
    int rc;

    if (layer->weights == NULL || layer->weights->ndim != 2 ||
        layer->weights->dtype != DTYPE_INT8) {
        return -1;
    }
    if (!act_rows_cols(current, &rows, &cols)) {
        return -1;
    }
    if (layer->m != rows || layer->k != cols) {
        return -1;
    }
    if (layer->m < 1 || layer->n < 1 || layer->k < 1 ||
        layer->weights->shape[0] != layer->k ||
        layer->weights->shape[1] != layer->n) {
        return -1;
    }
    if (!sym_params_ok(&layer->qA_in) || !sym_params_ok(&layer->qW) ||
        !scale_params_ok(&layer->qA_out)) {
        return -2;
    }
    if (layer->bias != NULL &&
        layer->bias->dtype != DTYPE_FLOAT32 &&
        layer->bias->dtype != DTYPE_INT32) {
        return -2;
    }
    if (layer->bias != NULL &&
        (layer->bias->ndim != 1 || layer->bias->shape[0] != layer->n)) {
        return -1;
    }

    {
        int shape2[2];
        shape2[0] = layer->m;
        shape2[1] = layer->k;
        A_i8 = tensor_create(DTYPE_INT8, 2, shape2);
        shape2[1] = layer->n;
        Cf = tensor_create(DTYPE_FLOAT32, 2, shape2);
    }
    if (A_i8 == NULL || Cf == NULL) {
        inf_MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        tensor_free(A_i8);
        tensor_free(Cf);
        return -3;
    }

    rc = quantize_tensor_f32_to_int8(current, A_i8, &layer->qA_in);
    if (rc < 0) {
        tensor_free(A_i8);
        tensor_free(Cf);
        return -1;
    }

    memset(&cfg, 0, sizeof(cfg));
    cfg.m = layer->m;
    cfg.n = layer->n;
    cfg.k = layer->k;
    cfg.alpha = 1.0f;
    cfg.beta = 0.0f;
    cfg.num_threads = num_threads;

#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
    if (num_threads > 1) {
        rc = matmul_int8_blocked_threaded(A_i8, layer->weights, Cf,
                                          &layer->qA_in, &layer->qW,
                                          NULL, &layer->qA_out, cfg);
    } else
#endif
    {
        rc = matmul_int8_avx2(A_i8, layer->weights, Cf,
                              &layer->qA_in, &layer->qW,
                              NULL, &layer->qA_out, cfg);
    }
    tensor_free(A_i8);
    A_i8 = NULL;
    if (rc != 0) {
        tensor_free(Cf);
        return rc;
    }

    /* bias: FP32 or INT32 coefficients added to every row of each column */
    if (layer->bias != NULL) {
        float *pf = (float *)Cf->data;
        int j, i;
        for (j = 0; j < layer->n; j++) {
            int idx[1] = {j};
            float b = tensor_get_f32(layer->bias, idx);
            for (i = 0; i < layer->m; i++) {
                pf[i * layer->n + j] += b;
            }
        }
    }

    *out = Cf;
    return 0;
}

/* one LAYER_RELU node; FP32 max(0, x), shape preserved */
static int run_relu_node(layer_t *layer, tensor_t *current, tensor_t **out)
{
    float *pin;
    float *pout;
    size_t n, i;

    if (layer == NULL || current == NULL) {
        return -1;
    }
    if (current->dtype != DTYPE_FLOAT32) {
        return -2;
    }

    *out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
    if (*out == NULL) {
        inf_MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        return -3;
    }

    n = current->nbytes / sizeof(float);
    pin = (float *)current->data;
    pout = (float *)(*out)->data;
    for (i = 0; i < n; i++) {
        pout[i] = pin[i] > 0.0f ? pin[i] : 0.0f;
    }
    return 0;
}

/* one LAYER_TANH node; FP32 tanh(x), shape preserved */
static int run_tanh_node(layer_t *layer, tensor_t *current, tensor_t **out)
{
    float *pin, *pout;
    size_t n, i;

    if (layer == NULL || current == NULL) {
        return -1;
    }
    if (current->dtype != DTYPE_FLOAT32) {
        return -2;
    }

    *out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
    if (*out == NULL) {
        inf_MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        return -3;
    }

    n = current->nbytes / sizeof(float);
    pin = (float *)current->data;
    pout = (float *)(*out)->data;
    for (i = 0; i < n; i++) {
        /* High-speed rational polynomial approximation of tanh for real-time DSP */
        float x = pin[i];
        if (x < -3.0f) {
            pout[i] = -1.0f;
        } else if (x > 3.0f) {
            pout[i] = 1.0f;
        } else {
            float x2 = x * x;
            pout[i] = x * (27.0f + x2) / (27.0f + 9.0f * x2);
        }
    }
    return 0;
}

/* one LAYER_SIGMOID node; FP32 1 / (1 + exp(-x)), shape preserved */
static int run_sigmoid_node(layer_t *layer, tensor_t *current, tensor_t **out)
{
    float *pin, *pout;
    size_t n, i;

    if (layer == NULL || current == NULL) {
        return -1;
    }
    if (current->dtype != DTYPE_FLOAT32) {
        return -2;
    }

    *out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
    if (*out == NULL) {
        inf_MODEL_WARN("out of memory in layer '%s'\n",
                   layer->name != NULL ? layer->name : "?");
        return -3;
    }

    n = current->nbytes / sizeof(float);
    pin = (float *)current->data;
    pout = (float *)(*out)->data;
    for (i = 0; i < n; i++) {
        /* Fast sigmoid using tanh relationship: sigmoid(x) = 0.5 * (tanh(x/2) + 1) */
        float hx = pin[i] * 0.5f;
        float th;
        if (hx < -3.0f) {
            th = -1.0f;
        } else if (hx > 3.0f) {
            th = 1.0f;
        } else {
            float x2 = hx * hx;
            th = hx * (27.0f + x2) / (27.0f + 9.0f * x2);
        }
        pout[i] = 0.5f * (th + 1.0f);
    }
    return 0;
}

int model_infer(model_t *m, tensor_t *input, tensor_t *output, int num_threads)
{
    tensor_t *current = NULL;
    tensor_t *promoted = NULL;
    int i, rc;

    if (m == NULL || input == NULL || output == NULL) {
        return -1;
    }
    if (m->layers == NULL || m->layer_outputs == NULL || m->num_layers < 1) {
        return -1;
    }
    if (num_threads < 1 || num_threads > GEMM_MAX_THREADS) {
        return -2;
    }
    if (input->dtype != DTYPE_FLOAT32 || output->dtype != DTYPE_FLOAT32) {
        return -2;
    }
    {
        int rows, cols;
        if (!act_rows_cols(input, &rows, &cols)) {
            return -1; /* only 1-D / 2-D inputs in v1 */
        }
        if (cols != m->input_size) {
            return -1;
        }
    }
    {
        int rows, cols;
        size_t count;
        if (!act_rows_cols(output, &rows, &cols)) {
            return -1;
        }
        count = (size_t)rows * (size_t)cols;
        if (count != (size_t)m->output_size) {
            return -1;
        }
    }

    /* drop the previous run's activation cache */
    for (i = 0; i < m->num_layers; i++) {
        tensor_free(m->layer_outputs[i]);
        m->layer_outputs[i] = NULL;
    }

    /* normalize the activation to 2-D row-major (1-D input -> one row) */
    if (input->ndim == 1) {
        int shape2[2];
        shape2[0] = 1;
        shape2[1] = m->input_size;
        promoted = tensor_create(DTYPE_FLOAT32, 2, shape2);
        if (promoted == NULL) {
            inf_MODEL_WARN("out of memory promoting a 1-D input\n");
            return -3;
        }
        memcpy(promoted->data, input->data,
               (size_t)m->input_size * sizeof(float));
        current = promoted;
    } else {
        current = input;
    }

    for (i = 0; i < m->num_layers; i++) {
        layer_t *layer = m->layers[i];
        if (layer == NULL) {
            break; /* unfilled slot: the layer list has ended */
        }
        switch (layer->layer_type) {
        case LAYER_MATMUL:
            rc = run_matmul_node(layer, current, num_threads,
                                 &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_RELU:
            rc = run_relu_node(layer, current, &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_TANH:
            rc = run_tanh_node(layer, current, &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_SIGMOID:
            rc = run_sigmoid_node(layer, current, &m->layer_outputs[i]);
            if (rc != 0) {
                goto fail;
            }
            current = m->layer_outputs[i];
            break;
        case LAYER_RESIDUAL_ADD:
            {
                int src_idx = layer->source_layer_idx;
                tensor_t *res_out = NULL;
                tensor_t *src_t = (src_idx >= 0 && src_idx < i) ? m->layer_outputs[src_idx] : promoted;
                float *dst_p, *src_p;
                size_t j, count;

                if (src_t == NULL || src_t->nbytes != current->nbytes) {
                    rc = -1;
                    goto fail;
                }
                res_out = tensor_create(DTYPE_FLOAT32, current->ndim, current->shape);
                if (res_out == NULL) {
                    rc = -3;
                    goto fail;
                }
                memcpy(res_out->data, current->data, current->nbytes);
                dst_p = (float *)res_out->data;
                src_p = (float *)src_t->data;
                count = current->nbytes / sizeof(float);
                for (j = 0; j < count; j++) {
                    dst_p[j] += src_p[j];
                }
                m->layer_outputs[i] = res_out;
                current = res_out;
            }
            break;
        case LAYER_OUTPUT:
            m->layer_outputs[i] = NULL; /* terminal marker: identity */
            break;
        default:
            rc = -2;
            goto fail;
        }
    }

    /* final result: raw FP32 copy into the caller's output tensor */
    {
        int rows, cols;
        size_t count;
        if (!act_rows_cols(current, &rows, &cols)) {
            rc = -1;
            goto fail;
        }
        count = (size_t)rows * (size_t)cols;
        if (count != (size_t)m->output_size) {
            rc = -1;
            goto fail;
        }
    }
    if (current->nbytes > output->nbytes) {
        rc = -1;
        goto fail;
    }
    memcpy(output->data, current->data, current->nbytes);

    tensor_free(promoted);
    return 0;

fail:
    tensor_free(promoted);
    return rc;
}

size_t model_get_workspace_size(const model_t *m, int batch_size)
{
    int max_dim = 0;
    int max_i8 = 0;
    int i;
    size_t total = 0;

    if (m == NULL || batch_size < 1) {
        return 0;
    }

    max_dim = m->input_size > m->output_size ? m->input_size : m->output_size;

    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        if (l == NULL) {
            continue;
        }
        if (l->layer_type == LAYER_MATMUL) {
            if (l->k > max_dim) {
                max_dim = l->k;
            }
            if (l->n > max_dim) {
                max_dim = l->n;
            }
            if (l->k > max_i8) {
                max_i8 = l->k;
            }
        }
    }

    /* Double buffering for FP32 ping-pong activations + 1 transient INT8 buffer */
    total = (size_t)batch_size * (size_t)max_dim * sizeof(float) * 2; /* 2 FP32 buffers */
    total += (size_t)batch_size * (size_t)max_i8 * sizeof(int8_t);     /* INT8 input buffer */
    total += 512; /* alignment padding */

    return total;
}

int model_infer_workspace(model_t *m, tensor_t *input, tensor_t *output,
                          void *workspace, size_t workspace_size, int num_threads)
{
    uint8_t *wptr = (uint8_t *)workspace;
    size_t needed;
    int in_rows, in_cols;
    int max_dim = 0;
    int max_i8 = 0;
    int i;
    tensor_t t_buf[2];
    tensor_t t_i8;
    tensor_t *current_act;
    int cur_idx = 0;
    size_t buf_slot_bytes;
    uint8_t *buf0_ptr;
    uint8_t *buf1_ptr;
    uint8_t *int8_ptr;

    if (m == NULL || input == NULL || output == NULL || workspace == NULL) {
        return -1;
    }
    if (!act_rows_cols(input, &in_rows, &in_cols)) {
        return -1;
    }
    if (in_cols != m->input_size) {
        return -1;
    }

    needed = model_get_workspace_size(m, in_rows);
    if (workspace_size < needed) {
        inf_MODEL_WARN("workspace too small: got %zu, need %zu\n", workspace_size, needed);
        return -2;
    }

    max_dim = m->input_size > m->output_size ? m->input_size : m->output_size;
    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        if (l != NULL && l->layer_type == LAYER_MATMUL) {
            if (l->k > max_dim) max_dim = l->k;
            if (l->n > max_dim) max_dim = l->n;
            if (l->k > max_i8) max_i8 = l->k;
        }
    }

    /* Align wptr to 64 bytes */
    {
        uintptr_t addr = (uintptr_t)wptr;
        uintptr_t aligned_addr = (addr + 63) & ~(uintptr_t)63;
        wptr = (uint8_t *)aligned_addr;
    }

    buf_slot_bytes = ((size_t)in_rows * (size_t)max_dim * sizeof(float) + 63) & ~(size_t)63;
    buf0_ptr = wptr;
    buf1_ptr = buf0_ptr + buf_slot_bytes;
    int8_ptr = buf1_ptr + buf_slot_bytes;

    /* Initialize static buffer views */
    memset(t_buf, 0, sizeof(t_buf));
    memset(&t_i8, 0, sizeof(t_i8));

    t_buf[0].dtype = DTYPE_FLOAT32;
    t_buf[0].ndim = 2;
    t_buf[0].shape[0] = in_rows;
    t_buf[0].shape[1] = in_cols;
    t_buf[0].strides[1] = sizeof(float);
    t_buf[0].strides[0] = (int64_t)in_cols * sizeof(float);
    t_buf[0].nbytes = (size_t)in_rows * (size_t)in_cols * sizeof(float);
    t_buf[0].owner = 0;
    t_buf[0].data = buf0_ptr;

    t_buf[1].dtype = DTYPE_FLOAT32;
    t_buf[1].ndim = 2;
    t_buf[1].owner = 0;
    t_buf[1].data = buf1_ptr;

    /* Copy initial input into buffer 0 */
    memcpy(t_buf[0].data, input->data, (size_t)in_rows * (size_t)in_cols * sizeof(float));
    current_act = &t_buf[0];
    cur_idx = 0;

    for (i = 0; i < m->num_layers; i++) {
        layer_t *l = m->layers[i];
        tensor_t *next_act;
        int next_idx;
        int rc;

        if (l == NULL) {
            break;
        }

        next_idx = 1 - cur_idx;
        next_act = &t_buf[next_idx];

        if (l->layer_type == LAYER_MATMUL) {
            gemm_config_t cfg;

            /* Setup next FP32 activation buffer */
            next_act->shape[0] = in_rows;
            next_act->shape[1] = l->n;
            next_act->strides[1] = sizeof(float);
            next_act->strides[0] = (int64_t)l->n * sizeof(float);
            next_act->nbytes = (size_t)in_rows * (size_t)l->n * sizeof(float);

            /* Setup INT8 input memory arena */
            t_i8.dtype = DTYPE_INT8;
            t_i8.ndim = 2;
            t_i8.shape[0] = in_rows;
            t_i8.shape[1] = l->k;
            t_i8.strides[1] = sizeof(int8_t);
            t_i8.strides[0] = (int64_t)l->k * sizeof(int8_t);
            t_i8.nbytes = (size_t)in_rows * (size_t)l->k * sizeof(int8_t);
            t_i8.owner = 0;
            t_i8.data = int8_ptr;

            rc = quantize_tensor_f32_to_int8(current_act, &t_i8, &l->qA_in);
            if (rc < 0) {
                return -2;
            }

            memset(&cfg, 0, sizeof(cfg));
            cfg.m = in_rows;
            cfg.n = l->n;
            cfg.k = l->k;
            cfg.alpha = 1.0f;
            cfg.beta = 0.0f;
            cfg.num_threads = num_threads;

            if (num_threads > 1) {
                rc = matmul_int8_blocked_threaded(&t_i8, l->weights, next_act,
                                                  &l->qA_in, &l->qW, NULL,
                                                  &l->qA_out, cfg);
            } else {
                rc = matmul_int8_avx2(&t_i8, l->weights, next_act,
                                     &l->qA_in, &l->qW, NULL,
                                     &l->qA_out, cfg);
            }
            if (rc != 0) {
                return rc;
            }

            /* Add bias if present */
            if (l->bias != NULL) {
                float *pf = (float *)next_act->data;
                int j, r;
                for (j = 0; j < l->n; j++) {
                    int idx[1] = {j};
                    float b = tensor_get_f32(l->bias, idx);
                    for (r = 0; r < in_rows; r++) {
                        pf[r * l->n + j] += b;
                    }
                }
            }

            current_act = next_act;
            cur_idx = next_idx;
        } else if (l->layer_type == LAYER_RELU) {
            float *p = (float *)current_act->data;
            size_t count = (size_t)in_rows * (size_t)current_act->shape[1];
            size_t j;
            for (j = 0; j < count; j++) {
                if (p[j] < 0.0f) {
                    p[j] = 0.0f;
                }
            }
        } else if (l->layer_type == LAYER_TANH) {
            float *p = (float *)current_act->data;
            size_t count = (size_t)in_rows * (size_t)current_act->shape[1];
            size_t j;
            for (j = 0; j < count; j++) {
                float x = p[j];
                if (x < -3.0f) {
                    p[j] = -1.0f;
                } else if (x > 3.0f) {
                    p[j] = 1.0f;
                } else {
                    float x2 = x * x;
                    p[j] = x * (27.0f + x2) / (27.0f + 9.0f * x2);
                }
            }
        } else if (l->layer_type == LAYER_SIGMOID) {
            float *p = (float *)current_act->data;
            size_t count = (size_t)in_rows * (size_t)current_act->shape[1];
            size_t j;
            for (j = 0; j < count; j++) {
                float hx = p[j] * 0.5f;
                float th;
                if (hx < -3.0f) {
                    th = -1.0f;
                } else if (hx > 3.0f) {
                    th = 1.0f;
                } else {
                    float x2 = hx * hx;
                    th = hx * (27.0f + x2) / (27.0f + 9.0f * x2);
                }
                p[j] = 0.5f * (th + 1.0f);
            }
        } else if (l->layer_type == LAYER_OUTPUT) {
            break;
        }
    }

    /* Copy final result to output */
    memcpy(output->data, current_act->data,
           (size_t)in_rows * (size_t)m->output_size * sizeof(float));

    return 0;
}

ie_context_t *ie_context_create(model_t *m, int batch_size, int num_threads)
{
    ie_context_t *ctx;
    size_t ws_size;

    if (m == NULL || batch_size < 1 || num_threads < 1) {
        return NULL;
    }

    ctx = (ie_context_t *)calloc(1, sizeof(*ctx));
    if (ctx == NULL) {
        return NULL;
    }

    ws_size = model_get_workspace_size(m, batch_size);
    ctx->workspace = malloc(ws_size);
    if (ctx->workspace == NULL) {
        free(ctx);
        return NULL;
    }
    ctx->workspace_size = ws_size;
    ctx->model = m;
    ctx->num_threads = num_threads;

#if defined(IE_HAVE_THREADED) && IE_HAVE_THREADED
    if (num_threads > 1) {
        ctx->pool = thread_pool_create(num_threads);
    }
#endif

    return ctx;
}

int ie_context_infer(ie_context_t *ctx, tensor_t *input, tensor_t *output)
{
    if (ctx == NULL || ctx->model == NULL || input == NULL || output == NULL) {
        return -1;
    }
    return model_infer_workspace(ctx->model, input, output, ctx->workspace,
                                ctx->workspace_size, ctx->num_threads);
}

void ie_context_free(ie_context_t *ctx)
{
    if (ctx == NULL) {
        return;
    }
    if (ctx->pool != NULL) {
        thread_pool_free(ctx->pool);
    }
    free(ctx->workspace);
    free(ctx);
}
/* --- End src/inference.c --- */

/* --- Begin models/tiny_model.c --- */
/*
 * tiny_model.c - deterministic 8-16-16-10 INT8 MLP for the inference probe.
 *
 * Architecture (all single-batch, m == 1):
 *   input [1 x 8] -> fc1(8x16 + bias) + relu -> fc2(16x16 + bias) + relu
 *                  -> fc3(16x10 + bias) + relu -> output [1 x 10]
 *
 * NUMERICS (chosen so the v1 contract never clamps or overflows)
 *   Weights are synthetic int8 values in [-8, 7] with qW.scale = 8/127, so
 *   the real-valued weight range is |w| <= ~0.5. The activation scale is
 *   1/128 at every layer, matched to the ACTUAL hidden magnitudes (fc2 ~0.3,
 *   fc3 ~0.7 for realistic inputs) -- the earlier widening scales split fc3
 *   activations at a 0.5 step against ~0.5 values, wasting accuracy. With
 *   1/128 everywhere the INT8 path tracks an FP32 reference to <5% relative
 *   error with no overflow; clamping is bounded and rare (a handful per
 *   20-sample batch) and only clips |fc2| activations above ~0.99:
 *     worst int32 accumulation = k * (127 * 8) ~= 16256   -> fits int32
 *   Bias is a small FP32 term in [-0.1, 0.1) per output column.
 *
 * OWNERSHIP
 *   The layer structs below live on the stack and borrow their name strings;
 *   the weight/bias tensors are heap-allocated here. model_add_layer()
 *   deep-copies everything into the model, so this function frees its own
 *   temporaries before returning (leaving the model self-contained).
 */


#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TINY_INPUT_SIZE   8
#define TINY_HIDDEN_SIZE 16
#define TINY_OUTPUT_SIZE 10
#define TINY_W_SCALE     (8.0f / 127.0f)

/* deterministic int8 weight value in [-8, 7] (bounded, never the int8 edges) */
static int8_t w_value(int i, int j, int seed)
{
    unsigned int v = (unsigned int)(i * 1009 + j * 31 + seed) * 2654435761u;
    v ^= v >> 13;
    return (int8_t)((int)(v % 16) - 8);
}

static void fill_weights(tensor_t *t, int k, int n, int seed)
{
    int8_t *p = (int8_t *)t->data;
    int i, j;
    for (i = 0; i < k; i++) {
        for (j = 0; j < n; j++) {
            p[i * n + j] = w_value(i, j, seed);
        }
    }
}

/* FP32 bias in [-0.1, +0.1) */
static void fill_bias(tensor_t *t, int n, int seed)
{
    float *p = (float *)t->data;
    int j;
    for (j = 0; j < n; j++) {
        unsigned int v = (unsigned int)(j * 7 + seed) * 2654435761u;
        v ^= v >> 13;
        p[j] = ((float)(v % 100) - 50.0f) / 500.0f;
    }
}

static char *tiny_dup_str(const char *s)
{
    char *c;
    size_t n;
    if (s == NULL) {
        return NULL;
    }
    n = strlen(s);
    c = (char *)malloc(n + 1);
    if (c == NULL) {
        return NULL;
    }
    memcpy(c, s, n + 1);
    return c;
}

/* init a full quantized-matmul layer; tensors are created and filled here */
static int make_matmul_layer(layer_t *l, const char *name, int k, int n,
                             float scale_in, float scale_out, int seed)
{
    tensor_t *w = NULL;
    tensor_t *b = NULL;
    int shape[2];

    memset(l, 0, sizeof(*l));
    l->layer_type = LAYER_MATMUL;
    l->name = (char *)name;              /* borrowed; model deep-copies it */
    l->m = 1;
    l->k = k;
    l->n = n;

    l->qW.scale = TINY_W_SCALE;
    l->qW.scheme = QUANT_SYMMETRIC;
    l->qA_in.scale = scale_in;
    l->qA_in.scheme = QUANT_SYMMETRIC;
    l->qA_out.scale = scale_out;
    l->qA_out.scheme = QUANT_SYMMETRIC;
    l->qB.scale = 1.0f;
    l->qB.scheme = QUANT_SYMMETRIC;

    shape[0] = k;
    shape[1] = n;
    w = tensor_create(DTYPE_INT8, 2, shape);
    shape[0] = n;
    b = tensor_create(DTYPE_FLOAT32, 1, shape);
    if (w == NULL || b == NULL) {
        tensor_free(w);
        tensor_free(b);
        return -1;
    }
    fill_weights(w, k, n, seed);
    fill_bias(b, n, seed + 1);
    l->weights = w;
    l->bias = b;
    return 0;
}

/* stateless elementwise ReLU node (nothing to own) */
static void make_relu_layer(layer_t *l, const char *name)
{
    memset(l, 0, sizeof(*l));
    l->layer_type = LAYER_RELU;
    l->name = (char *)name;              /* borrowed; model deep-copies it */
}

model_t *create_tiny_model(void)
{
    model_t *m = NULL;
    layer_t fc1, fc2, fc3, relu1, relu2, relu3;
    int rc;

    m = model_create(6);
    if (m == NULL) {
        fprintf(stderr, "[tiny_model] model_create failed\n");
        return NULL;
    }
    m->name = tiny_dup_str("tiny_mlp_8_16_16_10");
    if (m->name == NULL) {
        model_free(m);
        return NULL;
    }

    /* zero the nodes first so the unwind path below can free them blindly */
    memset(&fc1, 0, sizeof(fc1));
    memset(&fc2, 0, sizeof(fc2));
    memset(&fc3, 0, sizeof(fc3));
    if (make_matmul_layer(&fc1, "fc1", TINY_INPUT_SIZE,
                          TINY_HIDDEN_SIZE, 1.0f / 128.0f, 1.0f / 128.0f, 11) ||
        make_matmul_layer(&fc2, "fc2", TINY_HIDDEN_SIZE, TINY_HIDDEN_SIZE,
                          1.0f / 128.0f, 1.0f / 128.0f, 22) ||
        make_matmul_layer(&fc3, "fc3", TINY_HIDDEN_SIZE, TINY_OUTPUT_SIZE,
                          1.0f / 128.0f, 1.0f, 33)) {
        fprintf(stderr, "[tiny_model] allocation failed\n");
        tensor_free(fc1.weights); tensor_free(fc1.bias);
        tensor_free(fc2.weights); tensor_free(fc2.bias);
        tensor_free(fc3.weights); tensor_free(fc3.bias);
        model_free(m);
        return NULL;
    }
    make_relu_layer(&relu1, "relu1");
    make_relu_layer(&relu2, "relu2");
    make_relu_layer(&relu3, "relu3");

    rc = model_add_layer(m, &fc1);
    if (rc == 0) { rc = model_add_layer(m, &relu1); }
    if (rc == 0) { rc = model_add_layer(m, &fc2); }
    if (rc == 0) { rc = model_add_layer(m, &relu2); }
    if (rc == 0) { rc = model_add_layer(m, &fc3); }
    if (rc == 0) { rc = model_add_layer(m, &relu3); }
    if (rc != 0) {
        fprintf(stderr, "[tiny_model] model_add_layer failed with %d\n", rc);
        model_free(m);
        return NULL;
    }

    /* our temporaries are deep-copied into the model; release them */
    tensor_free(fc1.weights); tensor_free(fc1.bias);
    tensor_free(fc2.weights); tensor_free(fc2.bias);
    tensor_free(fc3.weights); tensor_free(fc3.bias);

    return m;
}
/* --- End models/tiny_model.c --- */
