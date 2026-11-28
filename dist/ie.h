/*
 * InferenceEngine Single-Header Distribution (ie.h)
 * Zero-dependency, bit-exact INT8 inference and GEMM engine in C99.
 */

#ifndef IE_AMALGAMATED_H
#define IE_AMALGAMATED_H


/* --- Begin include/ie_timer.h --- */
/*
 * ie_timer.h - portable monotonic nanosecond timer (header-only).
 *
 * POSIX: clock_gettime(CLOCK_MONOTONIC); Windows: QueryPerformanceCounter.
 * Fallback: clock() (coarse, process CPU time). No external dependencies.
 *
 * Used by the cache-blocked GEMM profiling hook (-DIE_BLOCKED_PROFILE in
 * src/matmul_blocked.c) and by the benchmark harness
 * (benchmark/benchmark_blocked.c).
 */
#ifndef IE_TIMER_H
#define IE_TIMER_H

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>

#if defined(_WIN32)
#include <windows.h>

static inline uint64_t ie_now_ns(void)
{
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (uint64_t)(((double)count.QuadPart * 1e9) / (double)freq.QuadPart);
}

#elif defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <time.h>

static inline uint64_t ie_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

#else
#include <time.h>

static inline uint64_t ie_now_ns(void)
{
    return (uint64_t)clock() * 1000000000ull / (uint64_t)CLOCKS_PER_SEC;
}

#endif

#endif /* IE_TIMER_H */
/* --- End include/ie_timer.h --- */

/* --- Begin include/cpu_features.h --- */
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
/* --- End include/cpu_features.h --- */

/* --- Begin include/thread_pool.h --- */
/*
 * thread_pool.h - simple synchronous thread pool for the INT8 engine.
 *
 * v1 design: the pool stores up to num_threads tasks.  wait_all() creates
 * one pthread per task, joins them all, and returns.  No persistent worker
 * loops, no task stealing, no load balancing -- intentionally minimal so
 * the GEMM row partitioning can be validated before adding complexity.
 *
 * Shared resources across threads (for the GEMM use case):
 *   - A, B tensors: read-only (safe for concurrent reads)
 *   - C tensor: each thread writes a disjoint row set (row-major layout
 *     guarantees no false sharing)
 *   - qA, qB, qC_out: read-only quantization parameters
 *
 * THREAD SAFETY:
 *   submit is protected by a mutex so concurrent calls are safe, though
 *   the intended usage pattern is single-threaded submit followed by
 *   wait_all.  wait_all blocks until every submitted task has status
 *   TASK_DONE or TASK_ERROR, then resets the submission counter.
 */
#ifndef THREAD_POOL_H_INCLUDED
#define THREAD_POOL_H_INCLUDED

/* ---- task status codes ------------------------------------------------- */
#define TASK_PENDING    0
#define TASK_RUNNING    1
#define TASK_DONE       2
#define TASK_ERROR     -1

/* ---- task type selectors (extensible for future kernels) --------------- */
#define TASK_MATMUL_BLOCK   0

/* ---- task structure ---------------------------------------------------- */
/*
 * task_t is deliberately layout-compatible with C structs passed through
 * void*: the caller owns the storage and fills every field before
 * submitting.  `func` is called by the pool worker with `data` as its
 * sole argument; the function must set status to DONE or ERROR before
 * returning.
 */
typedef struct task_t task_t;
typedef void (*task_func_t)(task_t *task);

struct task_t {
    int           task_type;   /* TASK_MATMUL_BLOCK, ...                   */
    void         *data;        /* opaque payload (e.g. gemm_task_args_t*)   */
    int           thread_id;   /* assigned by the pool on dispatch          */
    int           status;      /* TASK_PENDING / RUNNING / DONE / ERROR    */
    task_func_t   func;        /* worker calls func(task)                  */
};

/* ---- opaque pool handle ------------------------------------------------ */
typedef struct thread_pool_t thread_pool_t;

/*
 * thread_pool_create - allocate a pool with `num_threads` slots.
 * Returns NULL on allocation failure.
 */
thread_pool_t *thread_pool_create(int num_threads);

/*
 * thread_pool_free - release all pool resources.
 * The pool must NOT have outstanding tasks when called.
 */
void thread_pool_free(thread_pool_t *pool);

/*
 * thread_pool_submit_task - enqueue a task.
 * Returns 0 on success, -1 if the queue is full.
 * task->status is set to TASK_PENDING.
 */
int thread_pool_submit_task(thread_pool_t *pool, task_t *task);

/*
 * thread_pool_wait_all - launch every submitted task as a pthread, join
 * them all, and return 0 if every task succeeded or -1 if any returned
 * TASK_ERROR.  After return the submission counter is reset so the pool
 * can be reused for the next batch.
 */
int thread_pool_wait_all(thread_pool_t *pool);

/*
 * thread_pool_num_threads - return the capacity of the pool.
 */
int thread_pool_num_threads(thread_pool_t *pool);

#endif /* THREAD_POOL_H_INCLUDED */
/* --- End include/thread_pool.h --- */

/* --- Begin include/tensor.h --- */
#ifndef TENSOR_H_INCLUDED
#define TENSOR_H_INCLUDED

/*
 * tensor.h - dense N-D tensor container (row-major) for the INT8 engine.
 *
 * Layout: C-style row-major; the LAST index varies fastest. Dimensions are
 * indexed as shape[0]=batch, shape[1]=height, shape[2]=width,
 * shape[3]=channels for 4-D tensors.
 *
 * Stride calculation (documented requirement):
 *   All strides are expressed in BYTES. For row-major tensors
 *       strides[i] = element_size * product(shape[j], for j = i+1 .. ndim-1)
 *   i.e. the last dimension always has stride == element_size.
 *   Element [i0 .. in-1] lives at byte offset
 *       offset = sum_k indices[k] * strides[k]
 *   and its element index is offset / element_size.
 *
 * Memory ownership:
 *   owner == 1  -> the tensor module allocated `data` and tensor_free()
 *                  will release it.
 *   owner == 0  -> `data` was supplied externally; tensor_free() leaves it
 *                  untouched (v1 supports no zero-copy views, this only
 *                  covers hand-built structs).
 *
 * Allocation:
 *   tensor_create()           -> plain malloc(); aligned == 0.
 *   tensor_create_aligned(a)  -> posix_memalign/_aligned_malloc at `a`
 *                                bytes (power of two, >= 16); aligned == 1
 *                                on success. Falls back to malloc with a
 *                                warning if the platform allocator fails.
 *   `aligned` = 1 when the stored pointer starts on a 64-byte boundary.
 */

#include <stddef.h>
#include <stdint.h>

/* Data type codes */
#define DTYPE_FLOAT32 0
#define DTYPE_INT8    1
#define DTYPE_INT32   2
#define DTYPE_INT64   3

#define TENSOR_MAX_NDIM         4
#define TENSOR_DEFAULT_ALIGNMENT 64

typedef struct {
    void   *data;      /* element storage; NULL if not allocated */
    int     shape[TENSOR_MAX_NDIM]; /* batch, height, width, channels */
    int     ndim;                   /* 1..TENSOR_MAX_NDIM */
    int64_t strides[TENSOR_MAX_NDIM]; /* BYTE offsets between elements,
                                         row-major */
    int     dtype;      /* one of DTYPE_* */
    int     owner;      /* 1 = allocated by tensor module, 0 = external */
    size_t  nbytes;     /* total bytes allocated for element storage */
    int     aligned;    /* 1 if `data` starts on a 64-byte boundary */
} tensor_t;

/*
 * tensor_create - allocate an uninitialized tensor via malloc()
 * (no alignment guarantee; aligned == 0). Returns NULL on invalid
 * dtype/ndim/shape, integer overflow, or allocation failure.
 */
tensor_t *tensor_create(int dtype, int ndim, const int *shape);

/*
 * tensor_create_aligned - like tensor_create but with aligned element
 * storage. `alignment` must be a power of two >= 16; it is asserted at
 * allocation time. On success the pointer meets the requested alignment
 * and `aligned` is set to 1 when it lands on a 64-byte boundary (always
 * the case for alignment >= 64). Falls back to tensor_create() (with a
 * warning) if the aligned allocator is unavailable or fails.
 */
tensor_t *tensor_create_aligned(int dtype, int ndim, const int *shape, int alignment);

/*
 * tensor_free - release `data` when owner==1, set data == NULL, then
 * release the struct itself. Safe on NULL. Aborts in debug builds if a
 * double-free is detected (owner==1 but data already NULL).
 */
void tensor_free(tensor_t *t);

/*
 * tensor_print_shape - one-line report: name, ndim, shape, strides,
 * dtype, nbytes, alignment, ownership.
 */
void tensor_print_shape(tensor_t *t, const char *name);

/*
 * tensor_validate - 1 if the struct is internally consistent:
 *   - non-NULL pointer and metadata, ndim in [1,4], dims >= 1
 *   - known dtype
 *   - row-major byte strides matching shape and dtype
 *   - nbytes large enough for all elements
 *   - the `aligned` flag agrees with the actual pointer
 * Returns 0 otherwise (never crashes, even on garbage input).
 */
int tensor_validate(const tensor_t *t);

/*
 * Element accessors. `indices` must point to ndim values. Every access is
 * bounds-checked against shape[]; out-of-range accesses assert in debug
 * builds and return a safe sentinel in release builds (NaN for f32, 0 for
 * i8; setters become no-ops).
 *
 * The accessors are dtype-aware: the element is read/written according to
 * t->dtype (casting the void* data buffer to the appropriate typed
 * pointer) and converted to/from the accessor's C type. float->int
 * conversions are clamped to the destination type's range, so there is no
 * undefined behavior on overflow.
 */
float   tensor_get_f32(tensor_t *t, int *indices);
void    tensor_set_f32(tensor_t *t, int *indices, float val);
int8_t  tensor_get_i8(tensor_t *t, int *indices);
void    tensor_set_i8(tensor_t *t, int *indices, int8_t val);

#endif /* TENSOR_H_INCLUDED */
/* --- End include/tensor.h --- */

/* --- Begin include/quantization.h --- */
#ifndef QUANTIZATION_H_INCLUDED
#define QUANTIZATION_H_INCLUDED

/*
 * quantization.h - affine FP32 <-> INT8 quantization for the INT8 engine.
 *
 * Affine mapping between a real FP32 value x and a quantized integer q:
 *     q   = round((x - zero_point) / scale)      clamped to the int8 range
 *     x   = q * scale + zero_point
 *
 * Per-tensor (single scale/zero-point) parameters. For matmul payloads,
 * C is kept as an INT32 accumulator; A and B are INT8 activations/weights.
 *
 * SCHEMES
 *   QUANT_SYMMETRIC (default, v1):
 *     scale      = max(|min_val|, |max_val|) / 127.0
 *     zero_point = 0
 *     q = round(x / scale),  q in [-128, 127]
 *     True for any input whose range is symmetric about zero; weights are
 *     typically already so, which is what makes this the default.
 *
 *   QUANT_ASYMMETRIC (optional fallback for activations):
 *     scale      = (max_val - min_val) / 255.0
 *     zero_point = round(min_val + 128 * scale)  (centres q into [-128,127])
 *     q = round((x - zero_point) / scale),  q in [-128, 127]
 *     x = q * scale + zero_point
 *     Uses the full 8-bit range for asymmetric distributions.
 *     Constant data has no range to spread: scale = 1.0, zero_point = value.
 *
 * ERROR METRICS (used by tests and measure_quantization_error):
 *     MAE             = mean(|original - dequantized|)
 *     MSE             = mean((original - dequantized)^2)
 *     relative error  = MAE / mean(|original|)
 *
 * RETURN CODES (functions returning int):
 *    0  success
 *   -1  invalid arguments: NULL tensor/params, dtype mismatch, bad scheme,
 *       mismatched shapes, or out-of-range quantization parameters.
 */

#include <stdint.h>


/* Quantization schemes */
#define QUANT_SYMMETRIC   0
#define QUANT_ASYMMETRIC  1

/* ---- quantization parameters ---------------------------------------- */
typedef struct {
    float   scale;    /* step size: q = (x - zero_point) / scale           */
    int32_t zero_point; /* real value encoded at q = 0 (0 for symmetric)    */
    float   min_val;  /* FP32 range actually represented                   */
    float   max_val;  /*                                                    */
    int     scheme;   /* QUANT_SYMMETRIC or QUANT_ASYMMETRIC               */
    float   calibration_min; /* observed range from calibration data       */
    float   calibration_max; /*                                              */
} quantization_params_t;

/*
 * quantize_tensor_f32_to_int8 - convert each FP32 element of src_f32 to an
 * INT8 element of dst_i8 using `params` (round-half-away, clamped to
 * [-128, 127]). src_f32 must be DTYPE_FLOAT32, dst_i8 DTYPE_INT8, and the
 * shapes must match element-for-element.
 *
 * A NaN or Inf in src_f32 is an error: a warning is logged to stderr and
 * -1 is returned. Values that round outside [-128, 127] are clamped (never
 * silently truncated/overflowed); each clamp is logged to stderr and
 * counted in the return value. Returns the number of clipped elements
 * (0 = clean, everything exactly representable).
 */
int quantize_tensor_f32_to_int8(tensor_t *src_f32, tensor_t *dst_i8,
                                quantization_params_t *params);

/*
 * dequantize_tensor_int8_to_f32 - convert each INT8 element of src_i8 back
 * to FP32: x = q * scale + zero_point. src_i8 must be DTYPE_INT8, dst_f32
 * DTYPE_FLOAT32, shapes matching. Returns 0 on success.
 */
int dequantize_tensor_int8_to_f32(tensor_t *src_i8, tensor_t *dst_f32,
                                  quantization_params_t *params);

/*
 * compute_quantization_params_symmetric - derive `params` from data_f32
 * (DTYPE_FLOAT32) using the symmetric scheme (scale = max(|min|,|max|)/127).
 * min_val/max_val and calibration_min/max are filled from the data range.
 * All-zero (or otherwise range-less) data yields scale = 1.0 so every value
 * maps to q = 0 exactly. Returns 0 on success, -1 on invalid input (NULL,
 * wrong dtype, empty data, or non-finite values).
 */
int compute_quantization_params_symmetric(tensor_t *data_f32,
                                          quantization_params_t *params);

/*
 * compute_quantization_params_asymmetric - derive `params` from data_f32
 * using the asymmetric scheme (scale = (max-min)/255, zero_point centred so
 * the full int8 range is used). Constant data yields scale = 1.0 and
 * zero_point = min. Returns 0 on success, -1 on invalid input (NULL, wrong
 * dtype, empty data, or non-finite values).
 */
int compute_quantization_params_asymmetric(tensor_t *data_f32,
                                           quantization_params_t *params);

/*
 * measure_quantization_error - quantify the round-trip loss of the given
 * params. `original_f32` is the source FP32 tensor, `quantized_i8` the
 * INT8 tensor produced from it. Computes MAE, MSE and the maximum absolute
 * error, logs a summary to stderr, and warns for any element whose relative
 * error exceeds 1%. Returns the MAE
 *     mean(|original - dequantize(quantized)|)
 * computed with the int8-to-f32 round trip. Returns -1.0f on invalid
 * arguments (NULL tensors, dtype mismatch, mismatched shapes, NULL params).
 */
float measure_quantization_error(tensor_t *original_f32,
                                 tensor_t *quantized_i8,
                                 quantization_params_t *params);

#endif /* QUANTIZATION_H_INCLUDED */
/* --- End include/quantization.h --- */

/* --- Begin include/matmul.h --- */
#ifndef MATMUL_H_INCLUDED
#define MATMUL_H_INCLUDED

/*
 * matmul.h - dense matrix multiplication kernels for the INT8 engine.
 *
 * Convention: C[m x n] = alpha * (A[m x k] @ B[k x n]) + beta * C[m x n].
 * A, B and C must be 2-D row-major tensor_t views with shape[0] = rows and
 * shape[1] = columns; the dtype is FP32 for the scalar FP32 kernel and INT8
 * for the quantized kernel (C_out is FP32 or INT8, see the INT8 contract).
 *
 * `transposeA`/`transposeB` select the trailing dimensions used as the
 * matmul inner dimension:
 *   transposeA == 0: A is m x k   |   transposeA == 1: A is k x m
 *   transposeB == 0: B is k x n   |   transposeB == 1: B is n x k
 *
 * RETURN CODES (all kernels):
 *   0  success
 *  -1  invalid tensor shapes (mismatched/oversized; see validate_gemm_shapes)
 *  -2  invalid config: k > 132,104 (mathematical INT32 accumulator overflow limit),
 *      num_threads out of [1, GEMM_MAX_THREADS], transpose not 0/1,
 *      or INT8 alpha/beta not exactly 1.0/0.0.
 *  -3  allocation failure
 */


/* ---- GEMM variant selectors (for the future dispatcher) ---------------- */
#define GEMM_SCALAR_FP32   0   /* portable fp32 triple loop                  */
#define GEMM_SCALAR_INT8   1   /* portable int8 triple loop (all dtypes)     */
#define GEMM_BLOCKED_INT8  2   /* cache-blocked int8 kernel (i->j->k tiles)  */
#define GEMM_AVX2_INT8     3   /* AVX2/vpmaddubsw int8 kernel (x86 runtime)  */

#define GEMM_MAX_THREADS   8

/* ---- quantized storage parameters ---------------------------------------- */
/*
 * quantization_params_t (scale, zero_point, scheme, calibration range) is
 * defined in quantization.h; the int8 kernels consume per-tensor parameters
 * for the A/B inputs and the requantization of the C_out result.
 */

/* ---- GEMM configuration -------------------------------------------------- */
typedef struct {
    int  m, n, k;              /* C[m x n] = A[m x k] @ B[k x n]            */
    int  transposeA;           /* 0 or 1                                    */
    int  transposeB;           /* 0 or 1                                    */
    float alpha;               /* C = alpha*AB + beta*C                     */
    float beta;                /*                                         */
    int  num_threads;          /* 1 .. GEMM_MAX_THREADS                     */
} gemm_config_t;

/*
 * matmul_fp32_scalar - portable FP32 GEMM, C = alpha*A@B + beta*C.
 * All tensors must be DTYPE_FLOAT32. Returns 0 on success.
 */
int  matmul_fp32_scalar(tensor_t *A, tensor_t *B, tensor_t *C,
                        gemm_config_t config);

/*
 * matmul_int8_scalar - quantized GEMM with 32-bit accumulation.
 *
 * v1 contract (locked):
 *   - A and B must be DTYPE_INT8 with symmetric params: qA/qB scales finite
 *     and > 0, zero_point == 0 for both.
 *   - alpha must be exactly 1.0f and beta exactly 0.0f (integer storage has
 *     no FP32 C read-back and no alpha/beta scaling in v1).
 *   - The dot product is accumulated in int32 and dequantized once per
 *     output element:
 *         out = (float)sum(A_q[p] * B_q[p]) * qA->scale * qB->scale
 *     with no output scaling and no zero-point adjustment.
 *   - C_out is DTYPE_FLOAT32 (dequantized) or DTYPE_INT8 (requantized via
 *     qC_out->scale: round-half-away from zero, clamped to [-128,127] and
 *     logged; no zero-point adjustment, so qC_out->zero_point must be 0).
 *   - qC_in is reserved for the future INT32-accumulator path; any value
 *     (including NULL) is accepted and ignored in v1.
 *   - Every |int8 product| <= 128*127, so each accumulator is bounded by
 *     k * 128*127. k > INT32_MAX / (128*127) (~132104) can overflow int32
 *     and is rejected with -2 before any integer work runs.
 * Returns 0 on success.
 */
int  matmul_int8_scalar(tensor_t *A, tensor_t *B, tensor_t *C_out,
                        quantization_params_t *qA, quantization_params_t *qB,
                        quantization_params_t *qC_in,
                        quantization_params_t *qC_out,
                        gemm_config_t config);

/*
 * matmul_int8_blocked - cache-blocked sibling of matmul_int8_scalar().
 * Same v1 contract and numerics; results are bit-identical because the
 * int32 accumulator cannot overflow, so the chunked summation order
 * (i -> j -> k tiles, MC x NC accumulator tiles, KC k-steps) cannot change
 * a single output element.
 *
 * v1 restriction: transposeA and transposeB must BOTH be 0, otherwise -2
 * is returned. A transposed operand strides its k dimension by the full
 * row width, which destroys the KC working-set bound (32 KB A/B chunks)
 * documented in src/matmul_blocked.c; transposed calls must fall back to
 * matmul_int8_scalar().
 *
 * Cache blocking v2: for each MC x NC tile and KC k-step the kernel copies
 * the A and B chunks into 64-byte-aligned scratch buffers (single malloc +
 * 64-byte over-alignment per call) and runs the dot over those local
 * buffers, so the accessor/container boundary checks stay out of the hot
 * loop. The tile working set ( (MC+NC)*KC + MC*NC*4 bytes) is validated
 * against the documented L1/L2 cache budgets both at compile time and at
 * kernel entry (-2 if violated).
 *
 * Tunables: MC, KC, NC, IE_BLOCKED_L1_BYTES and IE_BLOCKED_L2_BYTES are
 * #ifndef macros (-DMC=... etc.); the 64-byte cache-line assumption, the
 * working-set analysis and the documented scalar-vs-blocked trade-off
 * (scalar wins ~64x64, blocked 2-4x from ~256x256) are at the top of
 * src/matmul_blocked.c. Building with -DIE_BLOCKED_PROFILE adds per-call
 * wall-clock timing/GOPS output. benchmark/benchmark_blocked.c quantifies
 * the crossover.
 */
int  matmul_int8_blocked(tensor_t *A, tensor_t *B, tensor_t *C_out,
                         quantization_params_t *qA, quantization_params_t *qB,
                         quantization_params_t *qC_in,
                         quantization_params_t *qC_out,
                         gemm_config_t config);

/*
 * matmul_int8_avx2 - AVX2 SIMD sibling of matmul_int8_blocked().
 * Same v1 contract and numerics; results are bit-identical to scalar and
 * blocked because the int32 accumulator is exact (see matmul_int8_scalar
 * for the k-bound guard that makes that true).
 *
 * The k-accumulation is vectorized along the STORE dimension: each 32-byte
 * B row-chunk feeds 4 x 8-lane int32 accumulators (32 output columns per
 * chunk, two chunks cover an NC=64 tile row). See src/matmul_avx2.c for
 * the lane layout and why k cannot be vectorized element-wise on row-major
 * B without a transpose.
 *
 * The SIMD path is compiled only when the translation unit is built with
 * AVX2 enabled (-mavx2 / /arch:AVX2, see CMake's per-source flag for
 * src/matmul_avx2.c) AND __AVX2__ is defined. At runtime it additionally
 * requires ie_has_avx2() (CPUID + XCR0) and a one-time hsum self-check;
 * on any of those being false the call degrades to matmul_int8_blocked(),
 * which is bit-identical, so callers cannot observe the fallback except
 * by timing.
 */
int  matmul_int8_avx2(tensor_t *A, tensor_t *B, tensor_t *C_out,
                      quantization_params_t *qA, quantization_params_t *qB,
                      quantization_params_t *qC_in,
                      quantization_params_t *qC_out,
                      gemm_config_t config);

/*
 * matmul_int8_neon - ARM NEON vector sibling of matmul_int8_blocked().
 * Same contract and numerics; bit-identical to scalar, blocked, and AVX2.
 * Enabled on ARMv8/ARMv9 (NEON / DotProd); falls back to blocked on other targets.
 */
int  matmul_int8_neon(tensor_t *A, tensor_t *B, tensor_t *C_out,
                      quantization_params_t *qA, quantization_params_t *qB,
                      quantization_params_t *qC_in,
                      quantization_params_t *qC_out,
                      gemm_config_t config);

/*
 * matmul_int8_blocked_rows - row-parameterized blocked GEMM (internal).
 *
 * Computes rows [row_start, row_end) of C = Aq @ Bq using the same
 * cache-blocked algorithm as matmul_int8_blocked.  The caller must have
 * validated all config/tensor/quantization parameters; this function
 * only checks the cache budget defensively and returns early on
 * row_start >= row_end.
 *
 * Each invocation allocates its own scratch, so it is safe to call from
 * any thread (the threaded entry point relies on this).
 *
 * Returns 0 on success, -2 if the cache budget is violated, -3 on OOM.
 */
int  matmul_int8_blocked_rows(tensor_t *A, tensor_t *B, tensor_t *C_out,
                               quantization_params_t *qA,
                               quantization_params_t *qB,
                               quantization_params_t *qC_in,
                               quantization_params_t *qC_out,
                               gemm_config_t config,
                               int row_start, int row_end);

/*
 * ie_validate_blocked_gemm - shared validation for the blocked GEMM
 * entries (internal; exposed so matmul_multithreaded.c uses the exact
 * same checks as matmul_int8_blocked()).
 *
 * Returns 0 if valid, else the error code the public entries return:
 * -1 (tensor shape/storage) or -2 (config/quantization parameters).
 */
int  ie_validate_blocked_gemm(tensor_t *A, tensor_t *B, tensor_t *C_out,
                               quantization_params_t *qA,
                               quantization_params_t *qB,
                               quantization_params_t *qC_in,
                               quantization_params_t *qC_out,
                               gemm_config_t config);

/*
 * matmul_int8_blocked_threaded - multi-threaded INT8 blocked GEMM.
 *
 * Same contract and return codes as matmul_int8_blocked().  The M
 * dimension is partitioned into config.num_threads contiguous row bands:
 * each thread gets rows_per_thread = m/num_threads rows, and the first
 * m%num_threads threads get one extra row (a cursor-based split, so no
 * work is dropped and every thread touches a disjoint row band of C).
 * Each thread independently calls the blocked kernel on its row slice;
 * no locks are needed because A and B are read-only and each thread
 * writes a disjoint row band of C (row-major layout guarantees no false
 * sharing).
 *
 * When config.num_threads == 1 this function falls through to the
 * single-threaded blocked kernel directly (no thread-pool overhead).
 *
 * Shared resources across threads:
 *   A, B, qA, qB, qC_out: read-only
 *   C: disjoint row writes (no false sharing)
 */
int  matmul_int8_blocked_threaded(tensor_t *A, tensor_t *B, tensor_t *C_out,
                                   quantization_params_t *qA,
                                   quantization_params_t *qB,
                                   quantization_params_t *qC_in,
                                   quantization_params_t *qC_out,
                                   gemm_config_t config);

/*
 * compute_gops - throughput of a completed gemm:
 *   gops = (2 * m * n * k) / time_seconds / 1e9
 * Guards against non-positive time (returns 0.0f).
 */
float compute_gops(int m, int n, int k, float time_seconds);

/*
 * validate_gemm_shapes - checks that A, B, C exist with 2-D shapes and
 * that the m/n/k implied by the shapes are consistent with the
 * transposes and with C. Returns 0 if everything is consistent
 * (== the code for "not invalid"), -1 otherwise.
 */
int validate_gemm_shapes(tensor_t *A, tensor_t *B, tensor_t *C,
                         int transposeA, int transposeB);

#endif /* MATMUL_H_INCLUDED */
/* --- End include/matmul.h --- */

/* --- Begin include/layer.h --- */
#ifndef LAYER_H_INCLUDED
#define LAYER_H_INCLUDED

/*
 * layer.h - sequential inference-graph node for the INT8 engine.
 *
 * A layer_t is one node in a model's feed-forward chain. v1 has no branches
 * or control flow: layers execute in array order, each consuming the
 * previous layer's output (or the model input) and producing an activation
 * tensor cached in model_t.layer_outputs.
 *
 * LAYER TYPES
 *   LAYER_MATMUL   quantized matrix multiply + optional bias. The INCOMING
 *                  activation is quantized with qA_in, multiplied in exact
 *                  int32, and dequantized back to a FP32 output by the
 *                  kernel (bias, if any, is added on the FP32 result).
 *   LAYER_RELU     rectified linear unit on the FP32 activation: max(0, x).
 *   LAYER_OUTPUT   terminal identity: the FP32 model result is copied into
 *                  the caller-supplied output tensor (see model.h).
 *
 * SHAPE CONVENTION (MATMUL):
 *   C[m x n] = A[m x k] @ W[k x n], where:
 *     m  = activation rows (batch; from the previous layer's output)
 *     k  = inner dimension (input_size for input-connected layers)
 *     n  = output dimension
 *   `weights` must be a 2-D INT8 tensor with shape [k, n] (row-major, the
 *   exact B-operand layout the INT8 GEMM kernels expect).
 *
 * BIAS
 *   `bias` is optional (NULL = none). When present it must be 1-D with `n`
 *   elements and dtype DTYPE_FLOAT32 or DTYPE_INT32. v1 applies it in FP32
 *   after the matmul's dequantization and before requantization; qB records
 *   the scale/zero-point used when the bias was derived.
 *
 * QUANTIZATION
 *   qW / qB describe the static weights/bias. qA_in is used by the layer
 *   itself to quantize its incoming activation for the matmul; qA_out
 *   records the quantization expected of the layer's FP32 output when a
 *   downstream layer consumes it (the consumer re-quantizes with its own
 *   qA_in, so qA_out is informative; scale > 0 is enforced by the kernel's
 *   FP32-output validation). Every layer may use different parameters,
 *   though tiny models typically share one scale.
 *
 * OWNERSHIP
 *   The layer does not own its tensors: it borrows `weights`/`bias` (static,
 *   typically file-lifetime) and `name` is a borrowed label string. When a
 *   layer is added to a model, model_add_layer() deep-copies everything the
 *   model needs so the caller may free the originals afterwards.
 */


/* Layer types */
#define LAYER_MATMUL       0   /* quantized matmul (+ optional bias) + requantize */
#define LAYER_RELU         1   /* ReLU on the dequantized activation + requantize */
#define LAYER_OUTPUT       2   /* terminal identity: emit FP32 model result */
#define LAYER_RESIDUAL_ADD 3   /* element-wise residual addition from a prior layer */
#define LAYER_TANH         4   /* hyperbolic tangent activation via fast LUT/approx */
#define LAYER_SIGMOID      5   /* logistic sigmoid activation via fast LUT/approx */

typedef struct {
    int layer_type;                 /* one of LAYER_*                         */
    tensor_t *weights;              /* INT8 static weights, 2-D [k x n]       */
    tensor_t *bias;                 /* FP32 or INT32, 1-D [n]; NULL = none    */
    quantization_params_t qW;       /* weights quantization                   */
    quantization_params_t qB;       /* bias quantization (derivation record)  */
    quantization_params_t qA_in;    /* input activation quantization          */
    quantization_params_t qA_out;   /* output activation quantization         */
    int m, n, k;                    /* MATMUL shape (see SHAPE CONVENTION)    */
    char *name;                     /* borrowed label, e.g. "fc1" (may be
                                       NULL; not freed by the layer)          */
    int source_layer_idx;           /* For LAYER_RESIDUAL_ADD: prior layer index */
} layer_t;

#endif /* LAYER_H_INCLUDED */
/* --- End include/layer.h --- */

/* --- Begin include/model.h --- */
#ifndef MODEL_H_INCLUDED
#define MODEL_H_INCLUDED

/*
 * model.h - sequential INT8 inference model (v1).
 *
 * A model_t owns an ordered array of layer_t nodes plus the per-layer
 * activation cache. v1 executes strictly sequentially:
 *
 *   y0 = input                       (FP32 activation, 1-D or 2-D)
 *   yi = layer_i(y_{i-1})            for i in 0..num_layers-1
 *   result = y_last (FP32)           copied into the caller's output tensor
 *
 * Activations flow between layers as FP32. Each LAYER_MATMUL node quantizes
 * its INCOMING activation to INT8 with its own qA_in, computes the
 * exact-int32 GEMM, and receives an FP32-dequantized result; requantization
 * is decided by the consumer, not the producer.
 *
 * NUMERICS (v1)
 *   MATMUL node: quantize input with qA_in (symmetric, as the locked v1
 *   kernel contract requires), GEMM in exact int32 with the kernel
 *   dequantizing once to FP32 using qA_in->scale * qW->scale (see
 *   matmul_int8_* in matmul.h), then add the FP32/INT32 bias (if any) per
 *   output column. Result stays FP32.
 *   RELU node: FP32 max(0, x); output requantization is not performed here.
 *   OUTPUT node: terminal identity; model_infer copies the final FP32
 *   activation into the caller's DTYPE_FLOAT32 `output` tensor.
 *   layer->qA_out records the quantization expected of the layer's FP32
 *   output when a downstream layer consumes it. It is informative (the
 *   consumer re-quantizes with its own qA_in); only scale > 0 is enforced,
 *   because the FP32-output kernel path validates qC_out.
 *
 * THREADING
 *   model_infer() forwards `num_threads` into the matmul dispatch: 1 ->
 *   single-threaded kernel (matmul_int8_avx2 with automatic runtime
 *   fallback), >1 -> matmul_int8_blocked_threaded. num_threads must be in
 *   [1, GEMM_MAX_THREADS]. On builds without pthreads (no IE_HAVE_THREADED)
 *   the >1 case silently runs single-threaded; results are unchanged. The
 *   quantize/relu/bias post-pass is single-threaded.
 *
 * RETURN CODES (all functions returning int)
 *   0  success
 *  -1  invalid arguments (NULL pointer, inconsistent shapes/params)
 *  -2  invalid configuration (unsupported layer type/dtype, file/format
 *      error, size mismatch with the input/output tensors)
 *  -3  allocation failure
 *
 * BINARY FORMAT (model_save_to_binary / model_load_from_binary, v1)
 *   All integers native-endian, quantization_params_t stored field-order as
 *   (scale f32, zero_point i32, scheme i32, min_val f32, max_val f32,
 *   calibration_min f32, calibration_max f32):
 *
 *     magic      4 bytes "IEMOD"
 *     version    u32  = 1
 *     name       u32 len + len bytes            (len 0 -> NULL)
 *     input      i32 input_size
 *     output     i32 output_size
 *     qInput     quantization record
 *     num_layers i32
 *     per layer:
 *       layer_type i32
 *       name       u32 len + len bytes
 *       m, n, k    i32 x3
 *       qW, qB, qA_in, qA_out    quantization records x4
 *       has_bias   u32  (0 or 1)
 *       weights    tensor record
 *       bias       tensor record                (only if has_bias == 1)
 *     trailer    u32 FNV-1a hash of every byte from offset 4 ("version") to
 *                the end of the last layer record (exclusive of the trailer)
 *
 *   tensor record: dtype i32, ndim i32 (1..4), shape[4] i32 (unused dims 0),
 *   nbytes u32, then nbytes of element data. model_load_from_binary
 *   reconstructs the tensor with tensor_create().
 *
 *   model_load_from_binary() returns NULL (and prints a reason to stderr) on
 *   any error: wrong magic/version, truncated file, hash mismatch, or a
 *   structural inconsistency (e.g. ndim/`n`/dtype that tensor_create or the
 *   layer validation rejects).
 */


typedef struct {
    layer_t **layers;             /* array of exactly num_layers slot pointers;
                                     empty slots are NULL until filled in order
                                     by model_add_layer() (owned)             */
    int num_layers;               /* fixed capacity == array length          */
    tensor_t **layer_outputs;     /* per-layer FP32 activation cache, indexed
                                     by layer position; allocated on the first
                                     model_infer() call, freed by model_free  */
    int input_size;               /* input activation element count per row   */
    int output_size;              /* final result element count              */
    quantization_params_t qInput; /* reserved in v1: input arrives as FP32 and
                                     each layer quantizes with its own qA_in;
                                     kept for serialization/metadata and the
                                     future INT8-input path                   */
    char *name;                   /* model label (owned copy)                */
} model_t;

/*
 * model_create - allocate a model with capacity for `num_layers` layers
 * (>= 1). The name is initialized to NULL; input_size/output_size/qInput are
 * left for the caller. Returns NULL on invalid num_layers or OOM.
 */
model_t *model_create(int num_layers);

/*
 * model_free - release the layer array, the activation cache (all of model's
 * owned tensor storage), the model name, and the model struct. NULL-safe.
 */
void model_free(model_t *m);

/*
 * model_add_layer - deep-copy `layer` (struct, borrowed name string, and the
 * pointed-to weights/bias tensor storage) into the model. Returns 0 on
 * success, -1 on NULL/incompatible arguments, -2 when the model's layer
 * capacity is full or the layer fails model-level validation (weights bias
 * dtype/shape constraints, k/n consistency with input_size/output_size).
 */
int model_add_layer(model_t *m, layer_t *layer);

/*
 * model_infer - run the model sequentially on `input` and write the final
 * FP32 activation into `output` (DTYPE_FLOAT32, output_size elements).
 * `input` is a DTYPE_FLOAT32 activation (1-D with input_size elements, or
 * 2-D [m x input_size]) whose quantization is chosen per layer by each
 * LAYER_MATMUL node's qA_in (a 1-D input is promoted to [1 x input_size]).
 * `num_threads` in [1, GEMM_MAX_THREADS]. Layer activations are cached in
 * model->layer_outputs for inspection; a previous run's cache is released
 * at the start of each call. Returns 0 on success, -1/-2/-3 per the contract.
 */
int model_infer(model_t *m, tensor_t *input, tensor_t *output, int num_threads);

/*
 * model_get_workspace_size - calculate the scratch memory (in bytes) needed
 * to run inference on `m` with zero heap allocations.
 * `batch_size` is the activation row count (1 for 1-D or single-item batch).
 * Returns byte count, or 0 on error.
 */
size_t model_get_workspace_size(const model_t *m, int batch_size);

/*
 * model_infer_workspace - zero-heap-allocation inference path.
 * Uses caller-allocated memory `workspace` of at least `workspace_size` bytes
 * (queried via model_get_workspace_size). Guaranteed to never call malloc/free
 * during execution. Returns 0 on success.
 */
int model_infer_workspace(model_t *m, tensor_t *input, tensor_t *output,
                          void *workspace, size_t workspace_size, int num_threads);

/* Persistent execution context (avoids per-inference heap and thread-pool allocations) */
typedef struct {
    model_t       *model;
    void          *pool; /* opaque thread_pool_t handle */
    void          *workspace;
    size_t         workspace_size;
    int            num_threads;
} ie_context_t;

/* Create long-lived engine context: pre-allocates scratch memory and worker threads once */
ie_context_t *ie_context_create(model_t *m, int batch_size, int num_threads);

/* Fast inference using persistent context (zero allocation, zero thread spawn overhead) */
int ie_context_infer(ie_context_t *ctx, tensor_t *input, tensor_t *output);

/* Release persistent context resources */
void ie_context_free(ie_context_t *ctx);

/*
 * model_print_summary - one line per layer: type, name, m/n/k, per-output
 * bytes, and per-layer quantization scale/zero-point; plus model totals.
 * Returns 0 on success, -1 on a NULL model.
 */
int model_print_summary(model_t *m);

/*
 * model_save_to_binary - write the model (structure + static weights/bias +
 * quantization parameters) in the BINARY FORMAT described above. Returns 0
 * on success, -1 on NULL arguments, -2 on file/IO error.
 */
int model_save_to_binary(model_t *m, const char *filepath);

/*
 * model_load_from_binary - rebuild a model from a file written by
 * model_save_to_binary (same format/version). Returns the model on success,
 * NULL on any error (file/format/validation/OOM; reason printed to stderr).
 */
model_t *model_load_from_binary(const char *filepath);

/*
 * model_load_from_memory - restore a complete model graph directly from a
 * contiguous memory buffer (e.g. Flash ROM / embedded byte array in .rodata).
 * Zero file-system calls; performs exact same validation and FNV-1a check.
 * Returns NULL on error or data corruption.
 */
model_t *model_load_from_memory(const void *buffer, size_t size);

#endif /* MODEL_H_INCLUDED */
/* --- End include/model.h --- */

/* --- Begin include/inference.h --- */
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
/* --- End include/inference.h --- */

/* --- Begin include/tiny_model.h --- */
#ifndef TINY_MODEL_H_INCLUDED
#define TINY_MODEL_H_INCLUDED

/*
 * tiny_model.h - deterministic end-to-end test model builder.
 *
 * create_tiny_model() builds a fixed 3-layer quantized MLP (an 8-16-16-10
 * classifier with a ReLU after every matmul), fully populated with synthetic
 * weights and bias, ready to run through model_infer(). It exists so the
 * inference probe (and any future demo) exercises the real model pipeline:
 *
 *   input [1 x 8] -> fc1(8x16) + relu -> fc2(16x16) + relu
 *                  -> fc3(16x10) + relu -> output [1 x 10]
 *
 * Every parameter is chosen so the v1 quantization contract holds cleanly:
 * symmetric qA_in/qW with zero_point == 0, weights bounded to [-8, 7] and
 * widening activation scales so no activation ever clamps. The values are
 * deterministic (seed-based), so repeated runs (and any summary line printed
 * by model_print_summary()) are reproducible.
 */


/*
 * create_tiny_model - build the deterministic MLP above. The caller owns the
 * returned model_t (release with model_free()). model->input_size is 8 and
 * model->output_size is 10. Returns NULL on any allocation/validation error
 * (a reason is printed to stderr).
 */
model_t *create_tiny_model(void);

#endif /* TINY_MODEL_H_INCLUDED */
/* --- End include/tiny_model.h --- */

#endif /* IE_AMALGAMATED_H */
