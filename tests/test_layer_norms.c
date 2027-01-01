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
 * @file test_layer_norms.c
 * @brief LayerNorms for the tests, and room for what the passes give.
 */

#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <parameter.h>
#include <test.h>
#include "test_layer_norms.h"

/**
 * What stands in the place of a gradient before the pass.
 */
#define OLD_VALUE 99.0

/** {@inheritdoc} */
struct layer_norm_arrays find_arrays(struct layer_norm *layer_norm) {
  struct parameter_block blocks[2];
  size_t block_count = layer_norm_list_parameters(layer_norm, blocks, 2);
  if (block_count != 2) {
    return (struct layer_norm_arrays){.gain = NULL, .shift = NULL, .d_gain = NULL, .d_shift = NULL};
  }
  return (struct layer_norm_arrays){.gain = blocks[0].values, .shift = blocks[1].values, .d_gain = blocks[0].gradient, .d_shift = blocks[1].gradient};
}

/** {@inheritdoc} */
bool run_both_passes(struct layer_norm *layer_norm, const struct test_rows *rows, struct pass_results *results) {
  struct layer_norm_arrays arrays = find_arrays(layer_norm);
  size_t features = layer_norm_features(layer_norm);
  if (arrays.d_gain == NULL || features > RESULT_FEATURES) {
    return false;
  }
  for (size_t i = 0; i < features; i++) {
    arrays.d_gain[i] = OLD_VALUE;
    arrays.d_shift[i] = OLD_VALUE;
  }
  const struct layer_norm_forward_pass forward = {.input = rows->input, .output = results->output, .row_count = rows->row_count};
  const struct layer_norm_backward_pass backward = {.input = rows->input, .d_output = rows->d_output, .d_input = results->d_input, .row_count = rows->row_count};
  enum layer_norm_status forward_status = layer_norm_forward(layer_norm, &forward);
  enum layer_norm_status backward_status = layer_norm_backward(layer_norm, &backward);
  memcpy(results->d_gain, arrays.d_gain, features * sizeof(double));
  memcpy(results->d_shift, arrays.d_shift, features * sizeof(double));
  return forward_status == LAYER_NORM_OK && backward_status == LAYER_NORM_OK;
}

/** {@inheritdoc} */
struct layer_norm* create_plain_layer_norm(size_t features) {
  struct layer_norm *layer_norm = NULL;
  enum layer_norm_status status = layer_norm_create(features, &layer_norm);
  struct layer_norm_arrays arrays = find_arrays(layer_norm);
  if (status != LAYER_NORM_OK || arrays.gain == NULL) {
    layer_norm_destroy(&layer_norm);
    (void)unit_test_report("layer_norm_create()", "gives a small LayerNorm with two blocks of parameters", false); // The caller counts it: it gets no LayerNorm.
  }
  return layer_norm;
}

/** {@inheritdoc} */
struct layer_norm* create_test_layer_norm(size_t features, const double *gain, const double *shift) {
  struct layer_norm *layer_norm = create_plain_layer_norm(features);
  if (layer_norm == NULL) {
    return NULL;
  }
  struct layer_norm_arrays arrays = find_arrays(layer_norm);
  memcpy(arrays.gain, gain, features * sizeof(double));
  memcpy(arrays.shift, shift, features * sizeof(double));
  return layer_norm;
}
