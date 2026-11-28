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

#include "thread_pool.h"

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