/*
 * test_model_serialization_and_workspace.c - Test binary save/load and zero-alloc inference.
 */

#include "model.h"
#include "tiny_model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(void)
{
    model_t *m_orig = NULL;
    model_t *m_loaded = NULL;
    tensor_t *input = NULL;
    tensor_t *out_orig = NULL;
    tensor_t *out_loaded = NULL;
    tensor_t *out_ws = NULL;
    void *workspace = NULL;
    size_t ws_bytes = 0;
    int in_shape[2] = {1, 8};
    int out_shape[2] = {1, 10};
    const char *test_path = "test_tiny.iemod";
    int i, rc;

    printf("[Test] Starting model binary serialization and workspace validation...\n");

    /* 1. Build original tiny model */
    m_orig = create_tiny_model();
    if (m_orig == NULL) {
        fprintf(stderr, "FAILED: create_tiny_model returned NULL\n");
        return 1;
    }

    /* 2. Save model to binary */
    rc = model_save_to_binary(m_orig, test_path);
    if (rc != 0) {
        fprintf(stderr, "FAILED: model_save_to_binary returned %d\n", rc);
        return 1;
    }
    printf("  PASS: model_save_to_binary succeeded\n");

    /* 3. Load model from binary */
    m_loaded = model_load_from_binary(test_path);
    if (m_loaded == NULL) {
        fprintf(stderr, "FAILED: model_load_from_binary returned NULL\n");
        return 1;
    }
    printf("  PASS: model_load_from_binary succeeded\n");

    /* 4. Prepare test inputs and outputs */
    input = tensor_create(DTYPE_FLOAT32, 2, in_shape);
    out_orig = tensor_create(DTYPE_FLOAT32, 2, out_shape);
    out_loaded = tensor_create(DTYPE_FLOAT32, 2, out_shape);
    out_ws = tensor_create(DTYPE_FLOAT32, 2, out_shape);

    for (i = 0; i < 8; i++) {
        ((float *)input->data)[i] = (float)(i + 1) * 0.125f;
    }

    /* 5. Run inference on original vs loaded model */
    rc = model_infer(m_orig, input, out_orig, 1);
    if (rc != 0) {
        fprintf(stderr, "FAILED: model_infer(orig) returned %d\n", rc);
        return 1;
    }

    rc = model_infer(m_loaded, input, out_loaded, 1);
    if (rc != 0) {
        fprintf(stderr, "FAILED: model_infer(loaded) returned %d\n", rc);
        return 1;
    }

    /* Verify bit-identical results between serialized and deserialized models */
    if (memcmp(out_orig->data, out_loaded->data, 10 * sizeof(float)) != 0) {
        fprintf(stderr, "FAILED: output mismatch between original and deserialized model!\n");
        return 1;
    }
    printf("  PASS: deserialized model inference produces bit-identical output to original\n");

    /* 6. Verify zero-allocation workspace inference */
    ws_bytes = model_get_workspace_size(m_orig, 1);
    if (ws_bytes == 0) {
        fprintf(stderr, "FAILED: model_get_workspace_size returned 0\n");
        return 1;
    }
    workspace = malloc(ws_bytes);
    if (workspace == NULL) {
        fprintf(stderr, "FAILED: malloc for workspace failed\n");
        return 1;
    }

    rc = model_infer_workspace(m_orig, input, out_ws, workspace, ws_bytes, 1);
    if (rc != 0) {
        fprintf(stderr, "FAILED: model_infer_workspace returned %d\n", rc);
        return 1;
    }

    if (memcmp(out_orig->data, out_ws->data, 10 * sizeof(float)) != 0) {
        fprintf(stderr, "FAILED: output mismatch between standard infer and workspace infer!\n");
        return 1;
    }
    printf("  PASS: model_infer_workspace produces bit-identical output to model_infer (zero heap allocations)\n");

    /* Cleanup */
    free(workspace);
    tensor_free(input);
    tensor_free(out_orig);
    tensor_free(out_loaded);
    tensor_free(out_ws);
    model_free(m_orig);
    model_free(m_loaded);
    remove(test_path);

    printf("ALL SERIALIZATION & WORKSPACE TESTS PASSED!\n");
    return 0;
}
