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
 * @brief The forward pass, for one row and for many.
 *
 * Each row is normalized for itself: with its own mean and its own deviation.
 */

#include <stddef.h>
#include <allocator.h>
#include "../include/layernorm.h"
#include "layer.h"
#include "statistics.h"

/**
 * Tell whether the place for the output is allowed: it is the input's own array, or shares no
 * memory with it. It shares none with the gain and the shift.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input of the rows.
 * @param const double *output
 *   The place for the output of the rows.
 * @param size_t rows
 *   The number of rows.
 *
 * @return int
 *   1 when it is; otherwise 0.
 */
static int is_output_allowed(const struct layer_norm *layer_norm, const double *input, const double *output, size_t rows) {
  size_t row_size = (size_t)layer_norm->features * sizeof(double);
  const double *other_input = (input == output) ? NULL : input;
  const struct allocator_block blocks[] = {
    {.start = other_input, .size = rows * row_size, .is_written = 0},
    {.start = layer_norm->gain, .size = row_size, .is_written = 0},
    {.start = layer_norm->shift, .size = row_size, .is_written = 0},
    {.start = output, .size = rows * row_size, .is_written = 1},
  };
  return allocator_blocks_are_apart(blocks, sizeof(blocks) / sizeof(blocks[0]));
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
 *   The row's output, one value per feature. It can be the input's array: each value is read
 *   before its result is written.
 */
static void normalize_row(const struct layer_norm *layer_norm, const double *input, double *output) {
  struct row_statistics statistics = layer_norm_internal_find_statistics(input, layer_norm->features);
  for (int i = 0; i < layer_norm->features; i++) {
    double normalized = layer_norm_internal_normalize(statistics, input[i]);
    double scaled = layer_norm->gain[i] * normalized;
    output[i] = scaled + layer_norm->shift[i];
  }
}

/** {@inheritdoc} */
int layer_norm_forward_rows(const struct layer_norm *layer_norm, const double *input, double *output, int rows) {
  if (layer_norm == NULL || input == NULL || output == NULL) {
    return 1;
  }
  if (!layer_norm_internal_can_take_rows(layer_norm, rows)) {
    return 1;
  }
  if (!is_output_allowed(layer_norm, input, output, (size_t)rows)) {
    return 1;
  }
  size_t features = (size_t)layer_norm->features;
  for (size_t t = 0; t < (size_t)rows; t++) {
    normalize_row(layer_norm, &input[t * features], &output[t * features]);
  }
  return 0;
}

/** {@inheritdoc} */
int layer_norm_forward(const struct layer_norm *layer_norm, const double *input, double *output) {
  return layer_norm_forward_rows(layer_norm, input, output, 1);
}
