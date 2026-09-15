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

#include "matmul.h"
#include "tensor.h"
#include "thread_pool.h"

#include <stdio.h>
#include <stdlib.h>

#define I8_WARN(...) fprintf(stderr, "[matmul_threaded] " __VA_ARGS__)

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
        I8_WARN("out of memory for thread pool (%d threads)\n", num_threads);
        return -3;
    }

    tasks = (task_t *)calloc((size_t)num_threads, sizeof(task_t));
    args = (gemm_task_args_t *)calloc((size_t)num_threads,
                                      sizeof(gemm_task_args_t));
    if (tasks == NULL || args == NULL) {
        free(tasks);
        free(args);
        thread_pool_free(pool);
        I8_WARN("out of memory for thread task storage\n");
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