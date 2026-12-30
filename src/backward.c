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
 * @file backward.c
 * @brief The backward pass, for one row and for many.
 *
 * The gradients of the gain and of the shift are sums over the rows. Each row has its own gradient
 * of the input, in which the mean and the deviation couple all features of the row.
 * docs/backward-pass.md derives the formulas step by step.
 */

#include <stddef.h>
#include <allocator.h>
#include <num.h>
#include "../include/layernorm.h"
#include "layer.h"
#include "statistics.h"

/**
 * Tell whether a pass has every array that it needs: all but d_input.
 *
 * @param const struct layer_norm_backward_pass *pass
 *   The arrays.
 *
 * @return int
 *   1 when it has; otherwise 0.
 */
static int is_pass_complete(const struct layer_norm_backward_pass *pass) {
  if (pass->input == NULL || pass->d_output == NULL) {
    return 0;
  }
  return pass->d_gain != NULL && pass->d_shift != NULL;
}

/**
 * Tell whether no gradient shares memory with what the pass reads, or with another gradient.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_backward_pass *pass
 *   The arrays of the pass.
 * @param size_t rows
 *   The number of rows.
 *
 * @return int
 *   1 when none does; otherwise 0.
 */
static int are_gradients_apart(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass, size_t rows) {
  size_t row_size = (size_t)layer_norm->features * sizeof(double);

  // A d_input that was left out is NULL, and shares nothing.
  const struct allocator_block blocks[] = {
    {.start = pass->input, .size = rows * row_size, .is_written = 0},
    {.start = pass->d_output, .size = rows * row_size, .is_written = 0},
    {.start = layer_norm->gain, .size = row_size, .is_written = 0},
    {.start = layer_norm->shift, .size = row_size, .is_written = 0},
    {.start = pass->d_input, .size = rows * row_size, .is_written = 1},
    {.start = pass->d_gain, .size = row_size, .is_written = 1},
    {.start = pass->d_shift, .size = row_size, .is_written = 1},
  };
  return allocator_blocks_are_apart(blocks, sizeof(blocks) / sizeof(blocks[0]));
}

/**
 * What the gradients of one row are calculated from.
 *
 * Three loops normalize the row's values again. The two that write a gradient take a copy of the
 * statistics first, because the compiler can't know that no gradient is written over them.
 */
struct backward_row {

  /**
   * The LayerNorm.
   *
   * @var const struct layer_norm *layer_norm.
   */
  const struct layer_norm *layer_norm;

  /**
   * The row's input, one value per feature.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * The gradient of the loss with respect to the row's output, one value per feature.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * The statistics of the input. They are found again, so the pass needs nothing from the
   * forward pass.
   *
   * @var struct row_statistics statistics.
   */
  struct row_statistics statistics;
};

/**
 * Give what the gradients of one row are calculated from.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The row's input.
 * @param const double *d_output
 *   The gradient of the loss with respect to the row's output.
 *
 * @return struct backward_row
 *   The row, with its statistics.
 */
static struct backward_row start_row(const struct layer_norm *layer_norm, const double *input, const double *d_output) {
  struct row_statistics statistics = layer_norm_internal_find_statistics(input, layer_norm->features);
  return (struct backward_row){.layer_norm = layer_norm, .input = input, .d_output = d_output, .statistics = statistics};
}

/**
 * Add the gradients of the gain and of the shift for one row to the sums over the rows.
 *
 * Formula: d_shift_i = d_output_i
 * Formula: d_gain_i = d_output_i * x_hat_i
 *
 * @param const struct backward_row *row
 *   The row.
 * @param double *d_gain
 *   The sums for the gain.
 * @param double *d_shift
 *   The sums for the shift.
 */
static void add_parameter_gradients(const struct backward_row *row, double *d_gain, double *d_shift) {
  struct row_statistics statistics = row->statistics;
  for (int i = 0; i < row->layer_norm->features; i++) {
    double x_hat = layer_norm_internal_normalize(statistics, row->input[i]);
    d_gain[i] = d_gain[i] + (row->d_output[i] * x_hat);
    d_shift[i] = d_shift[i] + row->d_output[i];
  }
}

/**
 * The two means that couple the features of a row in the gradient of its input. With x_hat the
 * normalized input, and dx_hat = d_output * gain its gradient.
 */
struct gradient_means {

  /**
   * The mean of dx_hat.
   *
   * @var double dx_hat.
   */
  double dx_hat;

  /**
   * The mean of dx_hat * x_hat.
   *
   * @var double dx_hat_x_hat.
   */
  double dx_hat_x_hat;
};

/**
 * Find the two means that the gradient of the input needs.
 *
 * @param const struct backward_row *row
 *   The row.
 *
 * @return struct gradient_means
 *   The means over the features.
 */
static struct gradient_means find_gradient_means(const struct backward_row *row) {
  int features = row->layer_norm->features;
  double dx_hat_sum = 0.0;
  double dx_hat_x_hat_sum = 0.0;
  for (int i = 0; i < features; i++) {
    double x_hat = layer_norm_internal_normalize(row->statistics, row->input[i]);
    double dx_hat = row->d_output[i] * row->layer_norm->gain[i];
    dx_hat_sum = dx_hat_sum + dx_hat;
    dx_hat_x_hat_sum = dx_hat_x_hat_sum + (dx_hat * x_hat);
  }
  return (struct gradient_means){.dx_hat = dx_hat_sum / (double)features, .dx_hat_x_hat = dx_hat_x_hat_sum / (double)features};
}

/**
 * Write the gradient of the input for one row: the chain rule through the normalization. The
 * mean and the variance couple each feature of the row to each other one.
 *
 * Formula: d_input_i = reciprocal_deviation * (dx_hat_i - mean(dx_hat) - x_hat_i * mean(dx_hat *
 * x_hat))
 *
 * @param const struct backward_row *row
 *   The row.
 * @param double *d_input
 *   The gradient of the input.
 */
static void write_input_gradient(const struct backward_row *row, double *d_input) {
  struct gradient_means means = find_gradient_means(row);
  struct row_statistics statistics = row->statistics;
  for (int i = 0; i < row->layer_norm->features; i++) {
    double x_hat = layer_norm_internal_normalize(statistics, row->input[i]);
    double dx_hat = row->d_output[i] * row->layer_norm->gain[i];
    double mean_part = dx_hat - means.dx_hat;
    double variance_part = x_hat * means.dx_hat_x_hat;
    d_input[i] = statistics.reciprocal_deviation * (mean_part - variance_part);
  }
}

/**
 * Do the backward pass for one row: add the gradients of the gain and the shift to the sums, and
 * write that of the input.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_backward_pass *pass
 *   The arrays of the pass.
 * @param size_t start
 *   The place of the row's first value in the arrays that have one value per row and feature.
 */
static void add_row(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass, size_t start) {
  const struct backward_row row = start_row(layer_norm, &pass->input[start], &pass->d_output[start]);
  add_parameter_gradients(&row, pass->d_gain, pass->d_shift);

  // The normalization couples the features of a row, never two rows: nothing is added up here.
  if (pass->d_input != NULL) {
    write_input_gradient(&row, &pass->d_input[start]);
  }
}

/** {@inheritdoc} */
int layer_norm_backward_rows(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass, int rows) {
  if (layer_norm == NULL || pass == NULL) {
    return 1;
  }
  if (!is_pass_complete(pass) || !layer_norm_internal_can_take_rows(layer_norm, rows)) {
    return 1;
  }
  if (!are_gradients_apart(layer_norm, pass, (size_t)rows)) {
    return 1;
  }
  size_t features = (size_t)layer_norm->features;
  num_fill(0.0, pass->d_gain, features);
  num_fill(0.0, pass->d_shift, features);
  for (size_t t = 0; t < (size_t)rows; t++) {
    add_row(layer_norm, pass, t * features);
  }
  return 0;
}

/** {@inheritdoc} */
int layer_norm_backward(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass) {
  return layer_norm_backward_rows(layer_norm, pass, 1);
}
