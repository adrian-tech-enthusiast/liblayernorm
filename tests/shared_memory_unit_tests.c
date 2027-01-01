/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file shared_memory_unit_tests.c
 * @brief The tests of calls whose arrays share memory.
 *
 * An array that a call writes may not share a value with another one: a result would be written
 * over a number that is still needed. The arrays of the LayerNorm count too, so each test makes one
 * by hand, whose values stand where the check wants them.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "shared_memory_unit_tests.h"

/**
 * The number of features, and of rows. Neither they nor their product or their sum are the
 * same, so that no size is right by accident.
 */
#define FEATURES 3
#define ROWS 4

/**
 * The arrays of the forward pass for one row.
 */
static const struct unit_test_shared_array forward_arrays[] = {
  {.name = "the input", .count = FEATURES},
  {.name = "the gain", .count = FEATURES},
  {.name = "the shift", .count = FEATURES},
  {.name = "the gradient of the gain", .count = FEATURES},
  {.name = "the gradient of the shift", .count = FEATURES},
  {.name = "the output", .count = FEATURES, .is_written = true},
};

/**
 * The arrays of the forward pass for several rows.
 */
static const struct unit_test_shared_array forward_rows_arrays[] = {
  {.name = "the input", .count = ROWS * FEATURES},
  {.name = "the gain", .count = FEATURES},
  {.name = "the shift", .count = FEATURES},
  {.name = "the gradient of the gain", .count = FEATURES},
  {.name = "the gradient of the shift", .count = FEATURES},
  {.name = "the output", .count = ROWS * FEATURES, .is_written = true},
};

/**
 * The arrays of the backward pass for one row.
 */
static const struct unit_test_shared_array backward_arrays[] = {
  {.name = "the input", .count = FEATURES},
  {.name = "d_output", .count = FEATURES},
  {.name = "the gain", .count = FEATURES},
  {.name = "the shift", .count = FEATURES},
  {.name = "d_input", .count = FEATURES, .is_written = true},
  {.name = "the gradient of the gain", .count = FEATURES, .is_written = true},
  {.name = "the gradient of the shift", .count = FEATURES, .is_written = true},
};

/**
 * The arrays of the backward pass for several rows.
 */
static const struct unit_test_shared_array backward_rows_arrays[] = {
  {.name = "the input", .count = ROWS * FEATURES},
  {.name = "d_output", .count = ROWS * FEATURES},
  {.name = "the gain", .count = FEATURES},
  {.name = "the shift", .count = FEATURES},
  {.name = "d_input", .count = ROWS * FEATURES, .is_written = true},
  {.name = "the gradient of the gain", .count = FEATURES, .is_written = true},
  {.name = "the gradient of the shift", .count = FEATURES, .is_written = true},
};

/**
 * Make a LayerNorm by hand, whose arrays stand where a check wants them.
 *
 * @param void *const *values
 *   The places of the gain and of the shift.
 * @param void *const *gradient
 *   The places of their gradients.
 *
 * @return struct layer_norm
 *   The LayerNorm.
 */
static struct layer_norm make_layer_norm(void *const *values, void *const *gradient) {
  return (struct layer_norm){
    .features = FEATURES,
    .most_rows = ROWS,
    .gain = values[0],
    .shift = values[1],
    .gain_gradient = gradient[0],
    .shift_gradient = gradient[1],
  };
}

/**
 * Run the forward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the gain, the shift, their gradients and the output.
 * @param void *context
 *   The number of rows, a size_t.
 *
 * @return int
 *   0 when it was taken; otherwise 1.
 */
static int run_forward(void *const *arrays, void *context) {
  const size_t *row_count = context;
  const struct layer_norm layer_norm = make_layer_norm(&arrays[1], &arrays[3]);
  const struct layer_norm_forward_pass pass = {.input = arrays[0], .output = arrays[5], .row_count = *row_count};
  enum layer_norm_status status = layer_norm_forward(&layer_norm, &pass);
  return (status == LAYER_NORM_OK) ? 0 : 1;
}

/**
 * Run the backward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the gradient of the output, the gain, the shift, and the three
 *   gradients.
 * @param void *context
 *   The number of rows, a size_t.
 *
 * @return int
 *   0 when it was taken; otherwise 1.
 */
static int run_backward(void *const *arrays, void *context) {
  const size_t *row_count = context;
  struct layer_norm layer_norm = make_layer_norm(&arrays[2], &arrays[5]);
  const struct layer_norm_backward_pass pass = {.input = arrays[0], .d_output = arrays[1], .d_input = arrays[4], .row_count = *row_count};
  enum layer_norm_status status = layer_norm_backward(&layer_norm, &pass);
  return (status == LAYER_NORM_OK) ? 0 : 1;
}

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  size_t one_row = 1;
  size_t several_rows = ROWS;
  const struct unit_test_shared_call calls[] = {
    {.name = "layer_norm_forward() with one row", .run = run_forward, .context = &one_row, .arrays = forward_arrays, .array_count = 6},
    {.name = "layer_norm_forward() with several rows", .run = run_forward, .context = &several_rows, .arrays = forward_rows_arrays, .array_count = 6},
    {.name = "layer_norm_backward() with one row", .run = run_backward, .context = &one_row, .arrays = backward_arrays, .array_count = 7},
    {.name = "layer_norm_backward() with several rows", .run = run_backward, .context = &several_rows, .arrays = backward_rows_arrays, .array_count = 7},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    failure_count += unit_test_shared_memory(&calls[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
