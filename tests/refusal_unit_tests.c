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
 * @file refusal_unit_tests.c
 * @brief The tests of the calls that the library refuses.
 *
 * Arrays that share memory have a file of their own, shared_memory_unit_tests.c.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <test.h>
#include <test_arrays.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "refusal_unit_tests.h"

/**
 * The number of features, and the largest number of rows, which is set by hand here.
 */
#define FEATURES 3
#define ROWS_SET_BY_HAND 2

/**
 * The rows for which the arrays have values: one more than the LayerNorm takes. So a pass that
 * should be refused for its rows has no other reason.
 */
#define ARRAY_ROWS 3

/**
 * The parameters of the LayerNorm, and their gradient.
 */
static double layer_gain[FEATURES] = {1.0, 2.0, 3.0};
static double layer_shift[FEATURES] = {0.5, -0.5, 0.25};
static double layer_d_gain[FEATURES];
static double layer_d_shift[FEATURES];

/**
 * A LayerNorm whose largest number of rows is set by hand. One from layer_norm_create() takes more
 * rows than any computer has memory for.
 */
static struct layer_norm layer_norm_set_by_hand = {
  .features = FEATURES,
  .most_rows = ROWS_SET_BY_HAND,
  .gain = layer_gain,
  .shift = layer_shift,
  .gain_gradient = layer_d_gain,
  .shift_gradient = layer_d_shift,
};

/**
 * The input and the output's gradient for ARRAY_ROWS rows.
 */
static const double rows_input[ARRAY_ROWS * FEATURES] = {1.0, -1.0, 2.0, 0.5, 3.0, 4.0, -2.0, 5.0, 1.5};
static const double rows_d_output[ARRAY_ROWS * FEATURES] = {1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0};

/**
 * A forward pass that leaves something out, or has too few or too many rows.
 */
struct refused_pass {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * Whether there is a LayerNorm.
   *
   * @var bool has_layer_norm.
   */
  bool has_layer_norm;

  /**
   * The input.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * Whether there is a place for the output.
   *
   * @var bool has_place.
   */
  bool has_place;

  /**
   * The number of rows.
   *
   * @var size_t row_count.
   */
  size_t row_count;

  /**
   * What the function says.
   *
   * @var enum layer_norm_status expected.
   */
  enum layer_norm_status expected;
};

/**
 * The passes, for the LayerNorm whose limit is set by hand.
 */
static const struct refused_pass refused_passes[] = {
  {"no LayerNorm", false, rows_input, true, 1, LAYER_NORM_BAD_ARGUMENT},
  {"no input", true, NULL, true, 1, LAYER_NORM_BAD_ARGUMENT},
  {"no output", true, rows_input, false, 1, LAYER_NORM_BAD_ARGUMENT},
  {"no rows", true, rows_input, true, 0, LAYER_NORM_BAD_ARGUMENT},
  {"one row more than the limit that is set by hand", true, rows_input, true, ROWS_SET_BY_HAND + 1, LAYER_NORM_TOO_LARGE},
  {"the largest number for the rows", true, rows_input, true, SIZE_MAX, LAYER_NORM_TOO_LARGE},
};

/**
 * Check the forward passes that are refused, and the largest number of rows, which isn't.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_forward_passes(void) {
  double output[ARRAY_ROWS * FEATURES];
  unit_test_mark_doubles(output, ARRAY_ROWS * FEATURES);
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_passes) / sizeof(refused_passes[0]); i++) {
    const struct refused_pass *test = &refused_passes[i];
    const struct layer_norm *layer_norm = test->has_layer_norm ? &layer_norm_set_by_hand : NULL;
    const struct layer_norm_forward_pass pass = {.input = test->input, .output = test->has_place ? output : NULL, .row_count = test->row_count};
    enum layer_norm_status status = layer_norm_forward(layer_norm, &pass);
    size_t change_count = unit_test_count_changed_doubles(output, ARRAY_ROWS * FEATURES);
    failure_count += unit_test_report("layer_norm_forward() refuses", test->reason, status == test->expected && change_count == 0);
  }
  enum layer_norm_status status = layer_norm_forward(&layer_norm_set_by_hand, NULL);
  failure_count += unit_test_report("layer_norm_forward() refuses", "no arrays", status == LAYER_NORM_BAD_ARGUMENT);
  const struct layer_norm_forward_pass empty = {.input = NULL};
  status = layer_norm_forward(&layer_norm_set_by_hand, &empty);
  failure_count += unit_test_report("layer_norm_forward() refuses", "a pass of nothing but zeros", status == LAYER_NORM_BAD_ARGUMENT);
  const struct layer_norm_forward_pass largest = {.input = rows_input, .output = output, .row_count = ROWS_SET_BY_HAND};
  status = layer_norm_forward(&layer_norm_set_by_hand, &largest);
  size_t change_count = unit_test_count_changed_doubles(&output[ROWS_SET_BY_HAND * FEATURES], FEATURES);
  return failure_count + unit_test_report("layer_norm_forward()", "takes the largest number of rows, and writes nothing behind them", status == LAYER_NORM_OK && change_count == 0);
}

/**
 * Mark the gradient of the LayerNorm that is made by hand, and the place for the one of the input,
 * and give a pass that has everything.
 *
 * @param double *d_input
 *   The place for the gradient of the input, for ARRAY_ROWS rows.
 *
 * @return struct layer_norm_backward_pass
 *   The pass, with one row.
 */
static struct layer_norm_backward_pass start_pass(double *d_input) {
  unit_test_mark_doubles(d_input, ARRAY_ROWS * FEATURES);
  unit_test_mark_doubles(layer_d_gain, FEATURES);
  unit_test_mark_doubles(layer_d_shift, FEATURES);
  return (struct layer_norm_backward_pass){.input = rows_input, .d_output = rows_d_output, .d_input = d_input, .row_count = 1};
}

/**
 * Check that a backward pass was refused, and that no gradient has changed.
 *
 * @param const char *reason
 *   The reason.
 * @param bool is_refused
 *   Whether the function gave the right status.
 * @param const double *d_input
 *   The place for the gradient of the input.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_refused_pass(const char *reason, bool is_refused, const double *d_input) {
  size_t input_changes = unit_test_count_changed_doubles(d_input, ARRAY_ROWS * FEATURES);
  size_t gain_changes = unit_test_count_changed_doubles(layer_d_gain, FEATURES);
  size_t shift_changes = unit_test_count_changed_doubles(layer_d_shift, FEATURES);
  bool is_unchanged = (input_changes == 0 && gain_changes == 0 && shift_changes == 0);
  return unit_test_report("layer_norm_backward() refuses", reason, is_refused && is_unchanged);
}

/**
 * Check a backward pass without each of the things that it needs.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_incomplete_passes(void) {
  double d_input[ARRAY_ROWS * FEATURES];
  struct layer_norm_backward_pass pass = start_pass(d_input);
  enum layer_norm_status status = layer_norm_backward(NULL, &pass);
  size_t failure_count = check_refused_pass("no LayerNorm", status == LAYER_NORM_BAD_ARGUMENT, d_input);
  status = layer_norm_backward(&layer_norm_set_by_hand, NULL);
  failure_count += check_refused_pass("no arrays", status == LAYER_NORM_BAD_ARGUMENT, d_input);
  pass.input = NULL;
  status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  failure_count += check_refused_pass("no input", status == LAYER_NORM_BAD_ARGUMENT, d_input);
  pass = start_pass(d_input);
  pass.d_output = NULL;
  status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  return failure_count + check_refused_pass("no gradient of the output", status == LAYER_NORM_BAD_ARGUMENT, d_input);
}

/**
 * Check a backward pass for numbers of rows that the LayerNorm doesn't take, and for the largest
 * one.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_backward_rows(void) {
  double d_input[ARRAY_ROWS * FEATURES];
  struct layer_norm_backward_pass pass = start_pass(d_input);
  pass.row_count = 0;
  enum layer_norm_status status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  size_t failure_count = check_refused_pass("no rows", status == LAYER_NORM_BAD_ARGUMENT, d_input);
  pass.row_count = ROWS_SET_BY_HAND + 1;
  status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  failure_count += check_refused_pass("one row more than the limit that is set by hand", status == LAYER_NORM_TOO_LARGE, d_input);
  pass.row_count = SIZE_MAX;
  status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  failure_count += check_refused_pass("the largest number for the rows", status == LAYER_NORM_TOO_LARGE, d_input);
  pass.row_count = ROWS_SET_BY_HAND;
  status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  size_t change_count = unit_test_count_changed_doubles(&d_input[ROWS_SET_BY_HAND * FEATURES], FEATURES);
  return failure_count + unit_test_report("layer_norm_backward()", "takes the largest number of rows, and writes nothing behind them", status == LAYER_NORM_OK && change_count == 0);
}

/**
 * Check which status an array gives that is the gain of the LayerNorm too, and one that is the
 * input. shared_memory_unit_tests.c tries every place for each array.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_shared_arrays(void) {
  double values[FEATURES] = {1.0, 2.0, 4.0};
  const struct layer_norm_forward_pass forward = {.input = rows_input, .output = layer_gain, .row_count = 1};
  const struct layer_norm_forward_pass in_place = {.input = values, .output = values, .row_count = 1};
  const struct layer_norm_backward_pass backward = {.input = rows_input, .d_output = rows_d_output, .d_input = layer_gain, .row_count = 1};
  enum layer_norm_status forward_status = layer_norm_forward(&layer_norm_set_by_hand, &forward);
  enum layer_norm_status in_place_status = layer_norm_forward(&layer_norm_set_by_hand, &in_place);
  enum layer_norm_status backward_status = layer_norm_backward(&layer_norm_set_by_hand, &backward);
  size_t failure_count = unit_test_report("layer_norm_forward() refuses", "the gain as the output", forward_status == LAYER_NORM_BAD_ARGUMENT);
  failure_count += unit_test_report("layer_norm_forward() refuses", "the input as the output", in_place_status == LAYER_NORM_BAD_ARGUMENT && values[2] == 4.0);
  return failure_count + unit_test_report("layer_norm_backward() refuses", "the gain as the gradient of the input", backward_status == LAYER_NORM_BAD_ARGUMENT);
}

/**
 * Check a backward pass without a place for the gradient of the input: it is skipped, and the other
 * two are the same.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_skipped_gradient(void) {
  double d_input[ARRAY_ROWS * FEATURES];
  struct layer_norm_backward_pass pass = start_pass(d_input);
  enum layer_norm_status status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  double d_gain[FEATURES];
  double d_shift[FEATURES];
  memcpy(d_gain, layer_d_gain, sizeof(d_gain));
  memcpy(d_shift, layer_d_shift, sizeof(d_shift));
  pass = start_pass(d_input);
  pass.d_input = NULL;
  enum layer_norm_status status_without = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  size_t failure_count = unit_test_report("layer_norm_backward()", "takes no place for the gradient of the input", status == LAYER_NORM_OK && status_without == LAYER_NORM_OK);
  failure_count += unit_test_identical("the gradient of the gain beside a skipped one", layer_d_gain, d_gain, FEATURES);
  return failure_count + unit_test_identical("the gradient of the shift beside a skipped one", layer_d_shift, d_shift, FEATURES);
}

/**
 * Check what the functions that give a part of a LayerNorm say without a LayerNorm.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_missing_layer_norm(void) {
  const double *gain = layer_norm_gain(NULL);
  size_t failure_count = unit_test_report("layer_norm_gain()", "gives NULL for no LayerNorm", gain == NULL);
  const double *shift = layer_norm_shift(NULL);
  failure_count += unit_test_report("layer_norm_shift()", "gives NULL for no LayerNorm", shift == NULL);
  size_t features = layer_norm_features(NULL);
  return failure_count + unit_test_report("layer_norm_features()", "gives 0 for no LayerNorm", features == 0);
}

/** {@inheritdoc} */
size_t run_refusal_unit_tests(void) {
  size_t failure_count = check_forward_passes();
  failure_count += check_incomplete_passes();
  failure_count += check_backward_rows();
  failure_count += check_shared_arrays();
  failure_count += check_skipped_gradient();
  failure_count += check_missing_layer_norm();
  return failure_count;
}
