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