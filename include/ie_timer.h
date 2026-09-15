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