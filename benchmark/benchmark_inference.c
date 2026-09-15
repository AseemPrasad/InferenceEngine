/*
 * benchmark_inference.c - end-to-end inference benchmark for the INT8 engine.
 *
 * Loads the tiny MLP (models/tiny_model.c, 8-16-16-10), runs a batch of
 * single-sample inferences through model_infer() (v1 matmuls are m == 1) and
 * reports latency/throughput at 1/2/4/8 threads plus the INT8-vs-FP32
 * accuracy cost of the whole quantization pipeline.
 *
 * SECTION 1 - ACCURACY (INT8 vs FP32 reference)
 *   The tiny model's INT8 weights ARE the ground truth (generated directly
 *   as int8), so the reference is the same topology run in pure FP32 with
 *   the engine's matmul_fp32_scalar(): weights dequantized once with
 *   qW.scale, activations kept FP32, FP32 accumulation, FP32 bias/ReLU.
 *   The model_infer() result is compared to it over the whole batch:
 *
 *     MAE             mean(|ref - int8|)
 *     MSE             mean((ref - int8)^2)
 *     max abs error   max(|ref - int8|)
 *     relative error  MAE / mean(|ref|)  x 100       (quantization.h metric)
 *     outliers        elements with |ref - int8| > 5% * (|ref| + 1e-6)
 *
 *   Acceptable = relative error < 5%. A nonzero gap is EXPECTED and
 *   documented, not a defect: v1 quantizes every layer's incoming activation
 *   to int8 (qA_in) and accumulates in exact int32. Quantization trades
 *   precision for speed; this table is that trade measured.
 *
 * SECTION 2 - THROUGHPUT (threads 1/2/4/8)
 *   At each thread count the batch is run after WARMUP_INFERS uninstrumented
 *   calls (thread-pool spin-up / cache warm). Every inference is timed with
 *   the engine's monotonic clock (ie_now_ns()); total ms, mean latency and
 *   inferences/sec are reported with the speedup vs the 1-thread row.
 *
 *   On builds without pthreads (no IE_HAVE_THREADED) model_infer() degrades
 *   silently to the single-threaded path, so that table reads ~1.00x.
 *
 *   v1 also re-allocates the per-layer FP32 activation cache inside every
 *   model_infer() call, so for this tiny model allocation cost is a real,
 *   measured part of the per-inference latency.
 *
 * SECTION 3 - MEMORY (analytical; optional real peak via valgrind)
 *   A per-layer footprint table (persistent weights/bias bytes, cached
 *   activation bytes, peak transient working set of a matmul layer) is
 *   printed from the model structs. For the authoritative peak-RSS and
 *   per-allocation trace run under valgrind:
 *
 *     valgrind --tool=massif --massif-out-file=massif.out \
 *              ./bin/inference_benchmark
 *     ms_print massif.out
 *
 * CONSTRAINTS (before trusting the numbers)
 *   - idle machine, CPU governor set to performance (e.g. cpupower
 *     frequency-set -g performance), BIOS-level SMT-off when physical-core
 *     throughput is the goal; the environment report documents the CPU.
 *   - inputs are deterministic (xorshift32) and bounded to [-0.9, 0.9] so
 *     the fc1 qA_in (1/128) quantizer stays inside [-115, 115]: no int8
 *     clamp is ever logged and the INT8 output stays exactly comparable.
 *
 * USAGE:  inference_benchmark [batch 1..100000]
 *   batch   number of single-sample inferences per thread count
 *           (default 100).
 *
 * Exit code: 0 on success (an "exceeded" accuracy verdict is still a valid
 * measurement, not a harness failure), 2 on usage errors, 1 when the
 * benchmark cannot run (allocation / model_infer failure).
 */

#include "ie_timer.h"
#include "inference.h"
#include "matmul.h"
#include "model.h"
#include "tiny_model.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- tunables ---------------------------------------------------------- */
#define BATCH_SIZE       100   /* default batch, overridable on the CLI */
#define WARMUP_INFERS    5     /* uninstrumented inferences per thread run */
#define NTC              4
#define MAX_BATCH        100000

static const int thread_counts[NTC] = {1, 2, 4, 8};

/* ---- deterministic PRNG (xorshift32, same family as the other benches) -- */
static uint32_t rng_state = 0x9E3779B9u;

static uint8_t rnd_u8(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (uint8_t)rng_state;
}

static int parse_int(const char *s, int min, int max, int def)
{
    long v;
    char *end = NULL;
    if (s == NULL) {
        return def;
    }
    v = strtol(s, &end, 10);
    if (end == s || *end != '\0') {
        return -1;
    }
    if (v < min || v > max) {
        return -1;
    }
    return (int)v;
}

/* batch of deterministic inputs, each element in [-0.9, 0.9], so no int8
 * activation clamp is ever logged (see the header CONSTRAINTS). */
static float *make_batch(int size, int input_size)
{
    float *b;
    int i, j;
    b = (float *)malloc((size_t)size * (size_t)input_size * sizeof(float));
    if (b == NULL) {
        return NULL;
    }
    for (i = 0; i < size; i++) {
        for (j = 0; j < input_size; j++) {
            b[i * input_size + j] =
                (((float)(int)rnd_u8() - 128.0f) / 128.0f) * 0.9f;
        }
    }
    return b;
}

/* ---- FP32 reference model (dequantized weights) -------------------------- */
typedef struct {
    int       layers;    /* == model->num_layers */
    tensor_t **wd;       /* per-layer FP32 dequantized weights; NULL for
                            non-MATMUL layers */
} ref_model_t;

static int ref_model_build(const model_t *m, ref_model_t *rm)
{
    int i;
    memset(rm, 0, sizeof(*rm));
    rm->layers = m->num_layers;
    if (rm->layers < 1) {
        return -1;
    }
    rm->wd = (tensor_t **)calloc((size_t)rm->layers, sizeof(tensor_t *));
    if (rm->wd == NULL) {
        return -3;
    }
    for (i = 0; i < rm->layers; i++) {
        const layer_t *layer = m->layers[i];
        int shape[2];
        int8_t *src;
        float *dst;
        size_t cnt, e;
        if (layer == NULL) {
            break;
        }
        if (layer->layer_type != LAYER_MATMUL) {
            continue;
        }
        if (layer->weights == NULL || layer->weights->dtype != DTYPE_INT8 ||
            layer->weights->ndim != 2) {
            return -1;
        }
        shape[0] = layer->weights->shape[0];
        shape[1] = layer->weights->shape[1];
        rm->wd[i] = tensor_create(DTYPE_FLOAT32, 2, shape);
        if (rm->wd[i] == NULL) {
            return -3;
        }
        src = (int8_t *)layer->weights->data;
        dst = (float *)rm->wd[i]->data;
        cnt = (size_t)shape[0] * (size_t)shape[1];
        for (e = 0; e < cnt; e++) {
            dst[e] = (float)src[e] * layer->qW.scale;
        }
    }
    return 0;
}

static void ref_model_free(ref_model_t *rm)
{
    int i;
    if (rm->wd != NULL) {
        for (i = 0; i < rm->layers; i++) {
            tensor_free(rm->wd[i]);
        }
    }
    free(rm->wd);
    rm->wd = NULL;
    rm->layers = 0;
}

/* run the model topology in pure FP32. `in` is [1 x input_size] and `out`
 * [1 x output_size], both DTYPE_FLOAT32 row tensors. Returns 0 or an error
 * code (-1 bad geometry, -2 bad layer type, -3 allocation, or a matmul rc). */
static int fp32_forward(const model_t *m, const ref_model_t *rm,
                        tensor_t *in, tensor_t *out)
{
    tensor_t *cur = in;
    tensor_t *next = NULL;
    int i;
    int rc = 0;

    for (i = 0; i < m->num_layers; i++) {
        const layer_t *layer = m->layers[i];
        size_t count, e;

        if (layer == NULL) {
            break;
        }
        next = NULL;

        switch (layer->layer_type) {
        case LAYER_MATMUL: {
            int shape[2];
            gemm_config_t cfg;
            shape[0] = layer->m;
            shape[1] = layer->n;
            next = tensor_create(DTYPE_FLOAT32, 2, shape);
            if (next == NULL) {
                rc = -3;
                goto fail;
            }
            memset(&cfg, 0, sizeof(cfg));
            cfg.m = layer->m;
            cfg.n = layer->n;
            cfg.k = layer->k;
            cfg.alpha = 1.0f;
            cfg.beta = 0.0f;
            cfg.num_threads = 1;
            rc = matmul_fp32_scalar(cur, rm->wd[i], next, cfg);
            if (rc != 0) {
                goto fail;
            }
            if (layer->bias != NULL) {
                float *p = (float *)next->data;
                int j;
                for (j = 0; j < layer->n; j++) {
                    int idx[1] = {j};
                    p[j] += tensor_get_f32(layer->bias, idx);
                }
            }
            break;
        }
        case LAYER_RELU: {
            float *pin = (float *)cur->data;
            float *pout;
            next = tensor_create(DTYPE_FLOAT32, cur->ndim, cur->shape);
            if (next == NULL) {
                rc = -3;
                goto fail;
            }
            pout = (float *)next->data;
            count = cur->nbytes / sizeof(float);
            for (e = 0; e < count; e++) {
                pout[e] = pin[e] > 0.0f ? pin[e] : 0.0f;
            }
            break;
        }
        case LAYER_OUTPUT:
            continue; /* terminal identity, as in model_infer() */
        default:
            rc = -2;
            goto fail;
        }

        if (cur != in) {
            tensor_free(cur);
        }
        cur = next;
        next = NULL;
    }

    memcpy(out->data, cur->data,
           (size_t)m->output_size * sizeof(float));
    if (cur != in) {
        tensor_free(cur);
    }
    return 0;

fail:
    if (next != NULL) {
        tensor_free(next);
    }
    if (cur != in) {
        tensor_free(cur);
    }
    return rc;
}

/* ---- accuracy metrics ----------------------------------------------------- */
typedef struct {
    double mae, mse, mean_abs_ref;
    float  max_abs;
    float  f32_min, f32_max;
    float  i8_min, i8_max;
    double rel_err_pct;
    int    outliers;
    int    total;
} acc_metrics_t;

static void acc_init(acc_metrics_t *a)
{
    memset(a, 0, sizeof(*a));
    a->f32_min = 1e30f;
    a->f32_max = -1e30f;
    a->i8_min = 1e30f;
    a->i8_max = -1e30f;
}

static void acc_add(acc_metrics_t *a, const float *ref, const float *i8, int n)
{
    int i;
    for (i = 0; i < n; i++) {
        float d = ref[i] - i8[i];
        float aref = fabsf(ref[i]);
        if (i8[i] < a->i8_min) { a->i8_min = i8[i]; }
        if (i8[i] > a->i8_max) { a->i8_max = i8[i]; }
        if (ref[i] < a->f32_min) { a->f32_min = ref[i]; }
        if (ref[i] > a->f32_max) { a->f32_max = ref[i]; }
        a->mae += fabsf(d);
        a->mse += (double)d * (double)d;
        a->mean_abs_ref += aref;
        if (fabsf(d) > 0.05f * (aref + 1.0e-6f)) {
            a->outliers++;
        }
        a->total++;
    }
}

static void acc_finalize(acc_metrics_t *a)
{
    if (a->total > 0) {
        a->mae /= (double)a->total;
        a->mse /= (double)a->total;
        a->mean_abs_ref /= (double)a->total;
    }
    a->rel_err_pct = a->mean_abs_ref > 0.0
                         ? (a->mae / a->mean_abs_ref) * 100.0 : 0.0;
}

/* run the whole batch through both paths and print the comparison table */
static int bench_accuracy(model_t *m, tensor_t *tin, tensor_t *tout_ref,
                          tensor_t *tout_i8, const ref_model_t *rm,
                          const float *batch, int batch_size)
{
    acc_metrics_t a;
    int s;

    acc_init(&a);
    for (s = 0; s < batch_size; s++) {
        memcpy(tin->data, &batch[s * m->input_size],
               (size_t)m->input_size * sizeof(float));
        if (fp32_forward(m, rm, tin, tout_ref) != 0) {
            fprintf(stderr, "inference_benchmark: FP32 reference run failed\n");
            return -1;
        }
        if (model_infer(m, tin, tout_i8, 1) != 0) {
            fprintf(stderr, "inference_benchmark: INT8 run failed\n");
            return -1;
        }
        acc_add(&a, (float *)tout_ref->data, (float *)tout_i8->data,
                m->output_size);
    }
    acc_finalize(&a);

    printf("\n[Accuracy: INT8 vs FP32 reference]\n");
    printf("  Metric                  | Value\n");
    printf("  ------------------------+-------------------\n");
    printf("  FP32 Output Range       | [%+.4f, %+.4f]\n", a.f32_min, a.f32_max);
    printf("  INT8 Output Range       | [%+.4f, %+.4f]\n", a.i8_min, a.i8_max);
    printf("  MAE                     | %.8f\n", a.mae);
    printf("  MSE                     | %.8f\n", a.mse);
    printf("  Max Absolute Error      | %.8f\n", (double)a.max_abs);
    printf("  Relative Error          | %.4f%%\n", a.rel_err_pct);
    printf("  Outlier Elements (>5%%) | %d / %d\n", a.outliers, a.total);
    printf("  Verdict                 | %s\n",
           a.rel_err_pct < 5.0
               ? "INT8 within tolerance (<5%%)"
               : "INT8 EXCEEDS tolerance (>=5%)");
    printf("  Note                    | quantization trades precision for "
           "speed; this gap is the expected cost of INT8.\n");
    return 0;
}

/* ---- latency / throughput ------------------------------------------------- */
static int bench_throughput(model_t *m, tensor_t *tin, tensor_t *tout,
                            const float *batch, int batch_size)
{
    double lat_ms[NTC];
    double thput[NTC];
    int tc_idx;

    printf("\n[Latency / Throughput]\n");
    printf("  batch    : %d single-sample inferences (tiny model is m == 1)\n",
           batch_size);
    printf("  warmup   : %d per thread count\n", WARMUP_INFERS);
    printf("  %-7s | %-11s | %-17s | %s\n",
           "Threads", "Latency_ms", "Throughput_inf/s", "Speedup_vs_1T");
    printf("  ------- | ----------- | ----------------- | -------------\n");

    for (tc_idx = 0; tc_idx < NTC; tc_idx++) {
        int tc = thread_counts[tc_idx];
        uint64_t total_ns = 0;
        int s;

        for (s = 0; s < WARMUP_INFERS; s++) {
            memcpy(tin->data, &batch[(s % batch_size) * m->input_size],
                   (size_t)m->input_size * sizeof(float));
            if (model_infer(m, tin, tout, tc) != 0) {
                fprintf(stderr,
                        "inference_benchmark: warmup run failed at %d threads\n",
                        tc);
                return -1;
            }
        }

        for (s = 0; s < batch_size; s++) {
            uint64_t t0, t1;
            memcpy(tin->data, &batch[s * m->input_size],
                   (size_t)m->input_size * sizeof(float));
            t0 = ie_now_ns();
            if (model_infer(m, tin, tout, tc) != 0) {
                fprintf(stderr,
                        "inference_benchmark: timed run failed at %d threads\n",
                        tc);
                return -1;
            }
            t1 = ie_now_ns();
            total_ns += (t1 - t0);
        }

        lat_ms[tc_idx] = (double)total_ns / (double)batch_size / 1.0e6;
        thput[tc_idx] = total_ns > 0
                            ? (double)batch_size * 1.0e9 / (double)total_ns
                            : 0.0;
    }

    for (tc_idx = 0; tc_idx < NTC; tc_idx++) {
        double speed = lat_ms[0] > 0.0 ? lat_ms[0] / lat_ms[tc_idx] : 1.0;
        printf("  %-7d | %-11.4f | %-17.1f | %.2fx\n",
               thread_counts[tc_idx], lat_ms[tc_idx], thput[tc_idx], speed);
    }
    return 0;
}

/* ---- memory report (analytical) ------------------------------------------ */
static void print_memory_report(const model_t *m)
{
    size_t static_bytes = 0;
    size_t act_bytes = 0;
    size_t max_transient = 0;
    size_t prev_floats = (size_t)m->input_size;
    int i;

    printf("\n[Memory profile (analytical)]\n");
    printf("  %-10s | %-6s | %9s | %7s | %13s\n",
           "Layer", "type", "weights", "bias", "activation");
    printf("  -----------+--------+-----------+---------+--------------\n");
    for (i = 0; i < m->num_layers; i++) {
        const layer_t *l = m->layers[i];
        const char *type = "?";
        size_t wb = 0, bb = 0, ab = 0, out_floats = prev_floats;
        if (l == NULL) {
            break;
        }
        switch (l->layer_type) {
        case LAYER_MATMUL:
            type = "matmul";
            out_floats = (size_t)l->m * (size_t)l->n;
            break;
        case LAYER_RELU:
            type = "relu";
            break;
        case LAYER_OUTPUT:
            type = "output";
            out_floats = 0;
            break;
        default:
            break;
        }
        if (l->weights != NULL) { wb = l->weights->nbytes; static_bytes += wb; }
        if (l->bias != NULL)    { bb = l->bias->nbytes;    static_bytes += bb; }
        if (m->layer_outputs[i] != NULL) {
            ab = m->layer_outputs[i]->nbytes;
            act_bytes += ab;
        }
        if (l->layer_type == LAYER_MATMUL) {
            size_t transient = prev_floats * sizeof(float)
                               + (size_t)l->k
                               + (size_t)l->m * (size_t)l->n * sizeof(float);
            if (transient > max_transient) {
                max_transient = transient;
            }
        }
        printf("  %-10s | %-6s | %9zu | %7zu | %13zu\n",
               l->name != NULL ? l->name : "?", type, wb, bb, ab);
        prev_floats = out_floats;
    }
    printf("  -----------+--------+-----------+---------+--------------\n");
    printf("  static params (weights + bias)   : %zu bytes\n", static_bytes);
    printf("  activation cache (all layers)    : %zu bytes\n", act_bytes);
    printf("  peak transient (single matmul)   : %zu bytes\n", max_transient);
    printf("  estimated peak live workspace    : %zu bytes\n",
           static_bytes + act_bytes + max_transient);
    printf("  (authoritative numbers, per-allocation counts:)\n");
    printf("    valgrind --tool=massif --massif-out-file=massif.out \\\n");
    printf("             ./bin/inference_benchmark\n");
    printf("    ms_print massif.out\n");
}

/* ---- environment report --------------------------------------------------- */
static void print_env(void)
{
    ie_cpu_features_t feats;
    ie_cpu_topo_t topo;
    char brand[64] = "n/a";

    memset(&feats, 0, sizeof(feats));
    memset(&topo, 0, sizeof(topo));
    ie_detect_cpu_features(&feats);
    ie_detect_cpu_topo(&topo);
    if (ie_cpu_brand(brand) != 0) {
        snprintf(brand, sizeof(brand), "%s", "n/a");
    }

    printf("[Environment]\n");
    printf("  cpu     : %s %s\n",
           feats.vendor[0] != '\0' ? feats.vendor : "unknown", brand);
    printf("  cores   : %d physical / %d logical\n",
           topo.physical_cores, topo.logical_processors);
    printf("  avx2    : %s\n", ie_has_avx2() ? "runtime-enabled" : "not usable");
    printf("  caches  : L1 %ld B, L2 %ld B, L3 %ld B\n",
           topo.l1_bytes, topo.l2_bytes, topo.l3_bytes);
}

/* ---- driver --------------------------------------------------------------- */
int main(int argc, char **argv)
{
    model_t *m = NULL;
    ref_model_t rm;
    tensor_t *tin = NULL, *tout_ref = NULL, *tout_i8 = NULL;
    float *batch = NULL;
    int input_shape[2], output_shape[2];
    int batch_size = BATCH_SIZE;
    int rc = 1;

    if (argc > 2) {
        fprintf(stderr, "usage: inference_benchmark [batch 1..%d]\n", MAX_BATCH);
        return 2;
    }
    if (argc == 2) {
        batch_size = parse_int(argv[1], 1, MAX_BATCH, BATCH_SIZE);
        if (batch_size < 1) {
            fprintf(stderr, "inference_benchmark: invalid batch size\n");
            return 2;
        }
    }

    m = create_tiny_model();
    if (m == NULL) {
        return 1;
    }

    memset(&rm, 0, sizeof(rm));
    if (ref_model_build(m, &rm) != 0) {
        fprintf(stderr,
                "inference_benchmark: failed to build the FP32 reference\n");
        goto fail;
    }

    batch = make_batch(batch_size, m->input_size);
    if (batch == NULL) {
        fprintf(stderr, "inference_benchmark: out of memory for the batch\n");
        goto fail;
    }

    input_shape[0] = 1;
    input_shape[1] = m->input_size;
    output_shape[0] = 1;
    output_shape[1] = m->output_size;
    tin = tensor_create(DTYPE_FLOAT32, 2, input_shape);
    tout_ref = tensor_create(DTYPE_FLOAT32, 2, output_shape);
    tout_i8 = tensor_create(DTYPE_FLOAT32, 2, output_shape);
    if (tin == NULL || tout_ref == NULL || tout_i8 == NULL) {
        fprintf(stderr, "inference_benchmark: out of memory for work tensors\n");
        goto fail;
    }

    printf("============================================================\n");
    printf("InferenceEngine v1 - INT8 inference benchmark\n");
    printf("  model   : %s\n", m->name != NULL ? m->name : "(unnamed)");
    printf("  topology: %d layers (%d inputs -> %d outputs), INT8 weights\n",
           m->num_layers, m->input_size, m->output_size);
    printf("============================================================\n");
    print_env();

    /* one warm inference first: allocates the activation cache and lets the
     * quantize/kernel paths reach steady state before any measurement */
    memcpy(tin->data, batch, (size_t)m->input_size * sizeof(float));
    if (model_infer(m, tin, tout_i8, 1) != 0) {
        fprintf(stderr, "inference_benchmark: warm-up inference failed\n");
        goto fail;
    }

    if (bench_accuracy(m, tin, tout_ref, tout_i8, &rm, batch, batch_size) != 0) {
        goto fail;
    }
    if (bench_throughput(m, tin, tout_i8, batch, batch_size) != 0) {
        goto fail;
    }

    print_memory_report(m);

    puts("\ninference benchmark OK");
    rc = 0;

fail:
    tensor_free(tin);
    tensor_free(tout_ref);
    tensor_free(tout_i8);
    ref_model_free(&rm);
    free(batch);
    model_free(m);
    return rc;
}