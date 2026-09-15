#ifndef TINY_MODEL_H_INCLUDED
#define TINY_MODEL_H_INCLUDED

/*
 * tiny_model.h - deterministic end-to-end test model builder.
 *
 * create_tiny_model() builds a fixed 3-layer quantized MLP (an 8-16-16-10
 * classifier with a ReLU after every matmul), fully populated with synthetic
 * weights and bias, ready to run through model_infer(). It exists so the
 * inference probe (and any future demo) exercises the real model pipeline:
 *
 *   input [1 x 8] -> fc1(8x16) + relu -> fc2(16x16) + relu
 *                  -> fc3(16x10) + relu -> output [1 x 10]
 *
 * Every parameter is chosen so the v1 quantization contract holds cleanly:
 * symmetric qA_in/qW with zero_point == 0, weights bounded to [-8, 7] and
 * widening activation scales so no activation ever clamps. The values are
 * deterministic (seed-based), so repeated runs (and any summary line printed
 * by model_print_summary()) are reproducible.
 */

#include "model.h"

/*
 * create_tiny_model - build the deterministic MLP above. The caller owns the
 * returned model_t (release with model_free()). model->input_size is 8 and
 * model->output_size is 10. Returns NULL on any allocation/validation error
 * (a reason is printed to stderr).
 */
model_t *create_tiny_model(void);

#endif /* TINY_MODEL_H_INCLUDED */