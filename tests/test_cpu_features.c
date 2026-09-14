/*
 * test_cpu_features.c - smoke-test for the cpu_features module.
 *
 * Exercises detect_cpu_features() and get_max_threads().  The ctest harness
 * also sets OMP_NUM_THREADS=3 to verify the environment-variable path.
 * Must always return 0 (no assertions beyond "not crashing").
 */

#include "cpu_features.h"

#include <stdio.h>

int main(void)
{
    cpu_features_t cf = detect_cpu_features();

    printf("[cpu_features] brand        : %s\n", cf.cpu_brand);
    printf("[cpu_features] logical_cores : %d\n", cf.logical_cores);
    printf("[cpu_features] physical_cores: %d\n", cf.physical_cores);
    printf("[cpu_features] has_avx2     : %d\n", cf.has_avx2);
    printf("[cpu_features] l1_cache_kb  : %d\n", cf.l1_cache_kb);
    printf("[cpu_features] l2_cache_kb  : %d\n", cf.l2_cache_kb);
    printf("[cpu_features] l3_cache_kb  : %d\n", cf.l3_cache_kb);
    printf("[cpu_features] max_threads  : %d\n", get_max_threads());

    puts("cpu_features probe OK");
    return 0;
}