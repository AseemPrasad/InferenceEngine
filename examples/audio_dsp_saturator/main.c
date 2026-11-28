/*
 * audio_dsp_saturator.c - Real-Time Audio DSP Plugin Saturator Demo
 *
 * Demonstrates:
 * 1. Zero-allocation execution inside real-time audio block callbacks
 * 2. Non-linear neural saturation / tape emulation using INT8 Dense + Tanh
 * 3. Processing 512-sample audio blocks at 48kHz without jitter
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "model.h"
#include "layer.h"
#include "tensor.h"

#define BLOCK_SIZE 512
#define SAMPLE_RATE 48000

/* Audio DSP callback simulating VST/AU plugin processBlock() */
static void audio_process_block(model_t *dsp_model, void *dsp_workspace, size_t ws_size,
                                tensor_t *in_audio, tensor_t *out_audio)
{
    /* Real-time thread constraint: 0 mallocs, 0 frees, 0 locks */
    model_infer_workspace(dsp_model, in_audio, out_audio, dsp_workspace, ws_size, 1);
}

int main(void)
{
    printf("===============================================================\n");
    printf("   InferenceEngine: Real-Time Audio DSP Saturator Demo\n");
    printf("===============================================================\n\n");

    /* Create neural saturator model: 1 sample in -> 4 hidden -> Tanh -> 1 sample out */
    model_t *model = model_create(3);
    if (!model) return 1;
    model->name = strdup("TapeSaturatorDSP");
    model->input_size = 1;
    model->output_size = 1;

    /* Hidden layer: drive & harmonics */
    int w1_shape[2] = {1, 4};
    tensor_t *w1 = tensor_create(DTYPE_INT8, 2, w1_shape);
    ((int8_t *)w1->data)[0] = 32;
    ((int8_t *)w1->data)[1] = -18;
    ((int8_t *)w1->data)[2] = 24;
    ((int8_t *)w1->data)[3] = -8;

    layer_t l1;
    memset(&l1, 0, sizeof(l1));
    l1.layer_type = LAYER_MATMUL;
    l1.name = "drive_stage";
    l1.m = BLOCK_SIZE; l1.k = 1; l1.n = 4;
    l1.weights = w1;
    l1.qW.scale = 0.05f;
    l1.qA_in.scale = 0.02f;
    l1.qA_out.scale = 0.05f;
    model_add_layer(model, &l1);
    tensor_free(w1);

    /* Non-linear warm saturation curve */
    layer_t l_tanh;
    memset(&l_tanh, 0, sizeof(l_tanh));
    l_tanh.layer_type = LAYER_TANH;
    l_tanh.name = "tape_saturation";
    model_add_layer(model, &l_tanh);

    /* Output mixdown layer */
    int w2_shape[2] = {4, 1};
    tensor_t *w2 = tensor_create(DTYPE_INT8, 2, w2_shape);
    ((int8_t *)w2->data)[0] = 16;
    ((int8_t *)w2->data)[1] = 10;
    ((int8_t *)w2->data)[2] = 14;
    ((int8_t *)w2->data)[3] = 8;

    layer_t l2;
    memset(&l2, 0, sizeof(l2));
    l2.layer_type = LAYER_MATMUL;
    l2.name = "output_stage";
    l2.m = BLOCK_SIZE; l2.k = 4; l2.n = 1;
    l2.weights = w2;
    l2.qW.scale = 0.05f;
    l2.qA_in.scale = 0.05f;
    l2.qA_out.scale = 0.02f;
    model_add_layer(model, &l2);
    tensor_free(w2);

    /* Calculate zero-allocation workspace for BLOCK_SIZE batch */
    size_t ws_bytes = model_get_workspace_size(model, BLOCK_SIZE);
    printf("[DSP Setup] Block Size: %d samples @ %d Hz\n", BLOCK_SIZE, SAMPLE_RATE);
    printf("[DSP Setup] Required preallocated scratchpad: %zu bytes\n", ws_bytes);

    void *dsp_workspace = malloc(ws_bytes);
    if (!dsp_workspace) {
        model_free(model);
        return 1;
    }

    int audio_shape[2] = {BLOCK_SIZE, 1};
    tensor_t *in_block  = tensor_create(DTYPE_FLOAT32, 2, audio_shape);
    tensor_t *out_block = tensor_create(DTYPE_FLOAT32, 2, audio_shape);

    /* Fill input block with a 440 Hz test tone (Concert A) */
    float *in_samples = (float *)in_block->data;
    for (int i = 0; i < BLOCK_SIZE; i++) {
        in_samples[i] = 0.7f * sinf(2.0f * 3.14159265f * 440.0f * (float)i / SAMPLE_RATE);
    }

    /* Simulate 5 consecutive audio processing blocks */
    printf("\n--- Processing Real-Time Audio Callback Stream ---\n");
    for (int b = 0; b < 5; b++) {
        audio_process_block(model, dsp_workspace, ws_bytes, in_block, out_block);

        float *out_samples = (float *)out_block->data;
        float peak_in = 0.0f, peak_out = 0.0f;
        for (int i = 0; i < BLOCK_SIZE; i++) {
            if (fabsf(in_samples[i]) > peak_in) peak_in = fabsf(in_samples[i]);
            if (fabsf(out_samples[i]) > peak_out) peak_out = fabsf(out_samples[i]);
        }
        printf("Block %d: Peak In = %.3f | Saturated Peak Out = %.3f (Soft Tanh Limit)\n",
               b + 1, peak_in, peak_out);
    }

    /* Cleanup */
    tensor_free(in_block);
    tensor_free(out_block);
    free(dsp_workspace);
    model_free(model);

    printf("\nAudio block processing completed with deterministic, zero-allocation timing.\n");
    return 0;
}
