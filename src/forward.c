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
 * @file forward.c
 * @brief The forward pass.
 *
 * Each row is normalized for itself: with its own mean and its own deviation.
 */

#include <stdbool.h>
#include <stddef.h>
#include <allocator_overlap.h>
#include "../include/layernorm.h"
#include "layer.h"
#include "statistics.h"

/**
 * Tell whether the place for the output shares no memory with what the pass reads, or with the
 * gradient of the LayerNorm.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_forward_pass *pass
 *   The rows.
 *
 * @return bool
 *   true when it shares none; otherwise false.
 */
static bool is_output_apart(const struct layer_norm *layer_norm, const struct layer_norm_forward_pass *pass) {
  size_t features = layer_norm->features;
  size_t value_count = pass->row_count * features;
  const struct allocator_block blocks[] = {
    allocator_read_doubles(pass->input, value_count),
    allocator_read_doubles(layer_norm->gain, features),
    allocator_read_doubles(layer_norm->shift, features),
    allocator_read_doubles(layer_norm->gain_gradient, features),
    allocator_read_doubles(layer_norm->shift_gradient, features),
    allocator_written_doubles(pass->output, value_count),
  };
  return allocator_are_apart(blocks, sizeof(blocks) / sizeof(blocks[0]));
}

/**
 * Normalize one row, scale it by the gain and add the shift: formula 15 of Ba, Kiros and
 * Hinton. The caller has checked the arrays.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The row's input, one value per feature.
 * @param double *output
 *   The row's output, one value per feature.
 */
static void normalize_row(const struct layer_norm *layer_norm, const double *input, double *output) {
  struct row_statistics statistics = layer_norm_internal_find_statistics(input, layer_norm->features);
  for (size_t i = 0; i < layer_norm->features; i++) {
    double normalized = layer_norm_internal_normalize(statistics, input[i]);
    double scaled = layer_norm->gain[i] * normalized;
    output[i] = scaled + layer_norm->shift[i];
  }
}

/** {@inheritdoc} */
enum layer_norm_status layer_norm_forward(const struct layer_norm *layer_norm, const struct layer_norm_forward_pass *pass) {
  if (layer_norm == NULL || pass == NULL) {
    return LAYER_NORM_BAD_ARGUMENT;
  }
  if (pass->input == NULL || pass->output == NULL) {
    return LAYER_NORM_BAD_ARGUMENT;
  }
  enum layer_norm_status status = layer_norm_internal_check_rows(layer_norm, pass->row_count);
  if (status != LAYER_NORM_OK) {
    return status;
  }
  if (!is_output_apart(layer_norm, pass)) {
    return LAYER_NORM_BAD_ARGUMENT;
  }
  for (size_t t = 0; t < pass->row_count; t++) {
    size_t start = t * layer_norm->features;
    normalize_row(layer_norm, &pass->input[start], &pass->output[start]);
  }
  return LAYER_NORM_OK;
}
