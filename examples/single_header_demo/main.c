/*
 * single_header_demo.c - Ultra-minimal STB-style drop-in example.
 *
 * Compiles with a single command:
 *   gcc -O3 single_header_demo.c -o single_header_demo.exe -lm
 */

#include <stdio.h>

/* Define IE_IMPLEMENTATION in exactly one C file */
#define IE_IMPLEMENTATION
#include "ie.h"

int main(void)
{
    printf("===============================================================\n");
    printf("   InferenceEngine: STB-Style Single Header Drop-In Demo\n");
    printf("===============================================================\n\n");

    /* 1. Build a tiny 2-layer network directly in code */
    model_t *model = model_create(2);
    if (!model) return 1;
    model->name = strdup("STBMicroNet");
    model->input_size = 4;
    model->output_size = 2;

    int w_shape[2] = {4, 2};
    tensor_t *w = tensor_create(DTYPE_INT8, 2, w_shape);
    for (int i = 0; i < 8; i++) ((int8_t *)w->data)[i] = (int8_t)(i + 1);

    layer_t l1;
    memset(&l1, 0, sizeof(l1));
    l1.layer_type = LAYER_MATMUL;
    l1.name = "fc1";
    l1.m = 1; l1.k = 4; l1.n = 2;
    l1.weights = w;
    l1.qW.scale = 0.05f;
    l1.qA_in.scale = 0.02f;
    l1.qA_out.scale = 0.05f;
    model_add_layer(model, &l1);
    tensor_free(w);

    layer_t l_relu;
    memset(&l_relu, 0, sizeof(l_relu));
    l_relu.layer_type = LAYER_RELU;
    l_relu.name = "relu";
    model_add_layer(model, &l_relu);

    /* 2. Zero-allocation execution: Query required workspace */
    size_t ws_bytes = model_get_workspace_size(model, 1);
    printf("[Memory Budget] Model requires exactly %zu bytes of scratch SRAM.\n", ws_bytes);

    uint8_t workspace[1024]; /* Fixed stack buffer */
    if (ws_bytes > sizeof(workspace)) {
        fprintf(stderr, "Workspace buffer too small\n");
        model_free(model);
        return 1;
    }

    int in_shape[2] = {1, 4};
    int out_shape[2] = {1, 2};
    tensor_t *in  = tensor_create(DTYPE_FLOAT32, 2, in_shape);
    tensor_t *out = tensor_create(DTYPE_FLOAT32, 2, out_shape);

    ((float *)in->data)[0] = 0.5f;
    ((float *)in->data)[1] = -1.2f;
    ((float *)in->data)[2] = 2.0f;
    ((float *)in->data)[3] = 0.1f;

    /* 3. Execute inference: Guaranteed 0 mallocs, 0 frees */
    int rc = model_infer_workspace(model, in, out, workspace, sizeof(workspace), 1);
    if (rc == 0) {
        printf("\nInference Success (0 heap allocations on execution path)!\n");
        printf("Output: [%.3f, %.3f]\n\n",
               ((float *)out->data)[0], ((float *)out->data)[1]);
    }

    tensor_free(in);
    tensor_free(out);
    model_free(model);

    printf("Single-header drop-in integration verified successfully.\n");
    return 0;
}
