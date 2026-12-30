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

#include <stddef.h>
#include <string.h>
#include <test.h>
#include "test_layer_norms.h"

/** {@inheritdoc} */
struct layer_norm_backward_pass make_backward_pass(const double *input, const double *d_output, struct pass_results *results) {
  double *d_input = results->d_input;
  double *d_gain = results->d_gain;
  double *d_shift = results->d_shift;
  return (struct layer_norm_backward_pass){.input = input, .d_output = d_output, .d_input = d_input, .d_gain = d_gain, .d_shift = d_shift};
}

/** {@inheritdoc} */
void mark_results(struct pass_results *results) {
  unit_test_mark_values(results, sizeof(*results) / sizeof(double), sizeof(double));
}

/** {@inheritdoc} */
size_t count_changed_results(const struct pass_results *results) {
  return unit_test_count_changes(results, sizeof(*results) / sizeof(double), sizeof(double));
}

/** {@inheritdoc} */
struct layer_norm* create_plain_layer_norm(int features) {
  struct layer_norm *layer_norm = layer_norm_create(features);
  const double *gain = layer_norm_gain(layer_norm);
  const double *shift = layer_norm_shift(layer_norm);
  if (gain == NULL || shift == NULL) {
    layer_norm_destroy(layer_norm);
    (void)unit_test_report("layer_norm_create()", 0, "gives a small LayerNorm with a gain and a shift"); // The caller counts it: it gets no LayerNorm.
    return NULL;
  }
  return layer_norm;
}

/** {@inheritdoc} */
struct layer_norm* create_test_layer_norm(int features, const double *gain, const double *shift) {
  struct layer_norm *layer_norm = create_plain_layer_norm(features);
  if (layer_norm == NULL) {
    return NULL;
  }
  size_t size = (size_t)features * sizeof(double);
  double *own_gain = layer_norm_gain(layer_norm);
  double *own_shift = layer_norm_shift(layer_norm);
  memcpy(own_gain, gain, size);
  memcpy(own_shift, shift, size);
  return layer_norm;
}
