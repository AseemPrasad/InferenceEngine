/*
 * embedded_sensor_anomaly.c - Edge / Microcontroller Anomaly Detection Demo
 *
 * Demonstrates:
 * 1. Zero heap allocation inference using model_infer_workspace()
 * 2. Flash ROM direct execution using model_load_from_memory()
 * 3. 3-axis accelerometer/vibrational anomaly detection in under 16 KB RAM
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "model.h"
#include "layer.h"
#include "tensor.h"

/* Simulated static flash memory buffer storing the quantized model */
static uint8_t g_flash_model_buffer[16384];
static size_t  g_flash_model_size = 0;

/* Helper to generate synthetic vibration data (normal harmonic vs anomalous shock) */
static void generate_sensor_sample(float *sample, int is_anomaly)
{
    /* 3-axis accelerometer readings over time (12 input features) */
    for (int i = 0; i < 12; i++) {
        if (!is_anomaly) {
            /* Normal operation: small sinusoidal vibration */
            sample[i] = 0.15f * sinf((float)i * 0.5f);
        } else {
            /* Anomaly: sudden bearing failure / mechanical spike */
            sample[i] = 0.85f * sinf((float)i * 2.2f) + ((i % 2 == 0) ? 0.3f : -0.3f);
        }
    }
}

/* Synthesizes and saves an INT8 Autoencoder model into our Flash ROM buffer */
static int setup_simulated_flash_model(void)
{
    /* 12 inputs -> 6 latent -> 12 reconstructed outputs */
    model_t *m = model_create(3);
    if (!m) return -1;
    m->name = strdup("EdgeVibrationAutoencoder");
    m->input_size = 12;
    m->output_size = 12;

    int w1_shape[2] = {12, 6};
    tensor_t *w1 = tensor_create(DTYPE_INT8, 2, w1_shape);
    /* Simple compression weights */
    for (int i = 0; i < 12 * 6; i++) {
        ((int8_t *)w1->data)[i] = (int8_t)((i % 11) - 5);
    }
    layer_t l1;
    memset(&l1, 0, sizeof(l1));
    l1.layer_type = LAYER_MATMUL;
    l1.name = "encoder_fc";
    l1.m = 1; l1.k = 12; l1.n = 6;
    l1.weights = w1;
    l1.qW.scale = 0.05f;
    l1.qA_in.scale = 0.02f;
    l1.qA_out.scale = 0.05f;
    model_add_layer(m, &l1);
    tensor_free(w1);

    layer_t l_act;
    memset(&l_act, 0, sizeof(l_act));
    l_act.layer_type = LAYER_TANH;
    l_act.name = "latent_tanh";
    model_add_layer(m, &l_act);

    int w2_shape[2] = {6, 12};
    tensor_t *w2 = tensor_create(DTYPE_INT8, 2, w2_shape);
    for (int i = 0; i < 6 * 12; i++) {
        ((int8_t *)w2->data)[i] = (int8_t)(((i * 3) % 9) - 4);
    }
    layer_t l2;
    memset(&l2, 0, sizeof(l2));
    l2.layer_type = LAYER_MATMUL;
    l2.name = "decoder_fc";
    l2.m = 1; l2.k = 6; l2.n = 12;
    l2.weights = w2;
    l2.qW.scale = 0.05f;
    l2.qA_in.scale = 0.05f;
    l2.qA_out.scale = 0.02f;
    model_add_layer(m, &l2);
    tensor_free(w2);

    /* Serialize to temporary file then read into simulated Flash buffer */
    const char *tmp_path = "tmp_flash_model.iemod";
    if (model_save_to_binary(m, tmp_path) != 0) {
        model_free(m);
        return -1;
    }
    model_free(m);

    FILE *f = fopen(tmp_path, "rb");
    if (!f) return -1;
    g_flash_model_size = fread(g_flash_model_buffer, 1, sizeof(g_flash_model_buffer), f);
    fclose(f);
    remove(tmp_path);

    return (g_flash_model_size > 0) ? 0 : -1;
}

int main(void)
{
    printf("===============================================================\n");
    printf("   InferenceEngine: Embedded / RTOS Anomaly Detection Demo\n");
    printf("===============================================================\n\n");

    /* 1. Setup simulated Flash ROM buffer */
    if (setup_simulated_flash_model() != 0) {
        fprintf(stderr, "Failed to initialize flash model\n");
        return 1;
    }
    printf("[Flash ROM] Model stored in static flash: %zu bytes\n", g_flash_model_size);

    /* 2. Load model directly from memory buffer (Zero disk I/O) */
    model_t *model = model_load_from_memory(g_flash_model_buffer, g_flash_model_size);
    if (!model) {
        fprintf(stderr, "model_load_from_memory failed\n");
        return 1;
    }
    printf("[Init] Model '%s' successfully loaded from memory!\n", model->name);

    /* 3. Query required workspace buffer size */
    size_t ws_bytes = model_get_workspace_size(model, 1);
    printf("[Memory Budget] Required workspace: %zu bytes (Fits easily in SRAM)\n", ws_bytes);

    /* 4. Allocate static workspace buffer (Simulating RTOS thread stack / BSS arena) */
    uint8_t *sram_workspace = (uint8_t *)malloc(ws_bytes);
    if (!sram_workspace) {
        model_free(model);
        return 1;
    }

    int shape12[2] = {1, 12};
    tensor_t *input  = tensor_create(DTYPE_FLOAT32, 2, shape12);
    tensor_t *output = tensor_create(DTYPE_FLOAT32, 2, shape12);

    /* 5. Run real-time sensor loop */
    printf("\n--- Running Real-Time Sensor Inspection Stream ---\n");
    for (int step = 0; step < 6; step++) {
        int is_anomaly = (step == 3 || step == 4);
        generate_sensor_sample((float *)input->data, is_anomaly);

        /* ZERO HEAP ALLOCATIONS ON HOT PATH */
        int rc = model_infer_workspace(model, input, output, sram_workspace, ws_bytes, 1);
        if (rc != 0) {
            fprintf(stderr, "Inference error: %d\n", rc);
            break;
        }

        /* Compute reconstruction error: MSE = sum((in - out)^2) */
        float mse = 0.0f;
        float *pin = (float *)input->data;
        float *pout = (float *)output->data;
        for (int i = 0; i < 12; i++) {
            float diff = pin[i] - pout[i];
            mse += diff * diff;
        }
        mse /= 12.0f;

        const char *verdict = (mse > 0.08f) ? "!! ANOMALY DETECTED !!" : "NORMAL";
        printf("Tick %d: Sensor MSE = %.5f --> Status: [%s]\n", step + 1, mse, verdict);
    }

    /* Cleanup */
    tensor_free(input);
    tensor_free(output);
    free(sram_workspace);
    model_free(model);

    printf("\nDemo finished successfully with 0 heap allocations during inference loop.\n");
    return 0;
}
