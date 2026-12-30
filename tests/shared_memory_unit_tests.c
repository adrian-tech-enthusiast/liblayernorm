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
 * An array that a call writes may not share a value with another one: a result would be
 * written over a number that is still needed. Only the output of the forward pass can be the
 * input's own array. The gain and the shift are such arrays too, so each test makes a LayerNorm
 * by hand, whose values stand where the check wants them.
 */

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
  {.name = "the output", .count = FEATURES, .is_written = 1, .in_place_of = "the input"},
};

/**
 * The arrays of the forward pass for several rows.
 */
static const struct unit_test_shared_array forward_rows_arrays[] = {
  {.name = "the input", .count = ROWS * FEATURES},
  {.name = "the gain", .count = FEATURES},
  {.name = "the shift", .count = FEATURES},
  {.name = "the output", .count = ROWS * FEATURES, .is_written = 1, .in_place_of = "the input"},
};

/**
 * The arrays of the backward pass for one row.
 */
static const struct unit_test_shared_array backward_arrays[] = {
  {.name = "the input", .count = FEATURES},
  {.name = "d_output", .count = FEATURES},
  {.name = "the gain", .count = FEATURES},
  {.name = "the shift", .count = FEATURES},
  {.name = "d_input", .count = FEATURES, .is_written = 1},
  {.name = "d_gain", .count = FEATURES, .is_written = 1},
  {.name = "d_shift", .count = FEATURES, .is_written = 1},
};

/**
 * The arrays of the backward pass for several rows.
 */
static const struct unit_test_shared_array backward_rows_arrays[] = {
  {.name = "the input", .count = ROWS * FEATURES},
  {.name = "d_output", .count = ROWS * FEATURES},
  {.name = "the gain", .count = FEATURES},
  {.name = "the shift", .count = FEATURES},
  {.name = "d_input", .count = ROWS * FEATURES, .is_written = 1},
  {.name = "d_gain", .count = FEATURES, .is_written = 1},
  {.name = "d_shift", .count = FEATURES, .is_written = 1},
};

/**
 * Run the forward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the gain, the shift and the output.
 * @param void *context
 *   The number of rows, an int.
 *
 * @return int
 *   What the function returned.
 */
static int run_forward(void *const *arrays, void *context) {
  const int *rows = context;
  const struct layer_norm layer_norm = {.features = FEATURES, .most_rows = layer_norm_internal_find_most_rows(FEATURES), .gain = arrays[1], .shift = arrays[2]};
  return (*rows == 1) ? layer_norm_forward(&layer_norm, arrays[0], arrays[3]) : layer_norm_forward_rows(&layer_norm, arrays[0], arrays[3], *rows);
}

/**
 * Run the backward pass.
 *
 * @param void *const *arrays
 *   The places of the input, the gradient of the output, the gain, the shift, and the three
 *   gradients.
 * @param void *context
 *   The number of rows, an int.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward(void *const *arrays, void *context) {
  const int *rows = context;
  const struct layer_norm layer_norm = {.features = FEATURES, .most_rows = layer_norm_internal_find_most_rows(FEATURES), .gain = arrays[2], .shift = arrays[3]};
  const struct layer_norm_backward_pass pass = {.input = arrays[0], .d_output = arrays[1], .d_input = arrays[4], .d_gain = arrays[5], .d_shift = arrays[6]};
  return (*rows == 1) ? layer_norm_backward(&layer_norm, &pass) : layer_norm_backward_rows(&layer_norm, &pass, *rows);
}

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  int one_row = 1;
  int several_rows = ROWS;
  const struct unit_test_shared_call calls[] = {
    {.name = "layer_norm_forward()", .run = run_forward, .context = &one_row, .arrays = forward_arrays, .array_count = 4},
    {.name = "layer_norm_forward_rows()", .run = run_forward, .context = &several_rows, .arrays = forward_rows_arrays, .array_count = 4},
    {.name = "layer_norm_backward()", .run = run_backward, .context = &one_row, .arrays = backward_arrays, .array_count = 7},
    {.name = "layer_norm_backward_rows()", .run = run_backward, .context = &several_rows, .arrays = backward_rows_arrays, .array_count = 7},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    failure_count += unit_test_shared_memory(&calls[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
