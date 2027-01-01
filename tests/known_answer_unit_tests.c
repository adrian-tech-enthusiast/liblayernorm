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
 * @file known_answer_unit_tests.c
 * @brief The tests of both passes with numbers that were calculated by hand.
 *
 * With r = 1 / sqrt(variance + LAYER_NORM_EPSILON), and e_i = d_output_i * gain_i:
 *
 * Formula: output_i  = gain_i * deviation_i * r + shift_i
 * Formula: d_input_i = r * (e_i - mean(e)) - r^3 * deviation_i * mean(e * deviation)
 * Formula: d_gain_i  = sum over the rows of d_output_i * deviation_i * r
 * Formula: d_shift_i = sum over the rows of d_output_i
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <test.h>
#include "../include/layernorm.h"
#include "known_answer_unit_tests.h"
#include "test_layer_norms.h"

/**
 * How far a result may be from the one that was calculated by hand. The largest one is about
 * 550.
 */
#define TOLERANCE 1e-12

/**
 * The number of features and of rows. struct pass_results has room for them.
 */
#define FEATURES 4
#define ROWS 3

/**
 * The gain and the shift.
 */
static const double gain[FEATURES] = {2.0, 1.0, 0.5, -1.0};
static const double shift[FEATURES] = {0.1, -0.1, 0.2, 3.0};

/**
 * The input, the gradient of the output, and what follows from them. The rows have the means
 * 2.5, 1 and 5. The values of the last one are equal, so its variance is 0.
 */
static const double input[ROWS * FEATURES] = {1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0, 5.0, 5.0, 5.0, 5.0};
static const double deviations[ROWS * FEATURES] = {-1.5, -0.5, 0.5, 1.5, 1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0};
static const double variances[ROWS] = {1.25, 1.0, 0.0};
static const double d_output[ROWS * FEATURES] = {0.5, 1.0, 4.0, -1.0, 1.0, 2.0, 0.0, 3.0, 1.0, 1.0, -2.0, 1.0};

/**
 * The gradient of the output times the gain, without its mean: the rows (1, 1, 2, 1),
 * (2, 2, 0, -3) and (2, 1, -1, -1) have the means 1.25, 0.25 and 0.25. And the mean of these
 * rows times the deviations.
 */
static const double centered_gradients[ROWS * FEATURES] = {-0.25, -0.25, 0.75, -0.25, 1.75, 1.75, -0.25, -3.25, 1.75, 0.75, -1.25, -1.25};
static const double mean_products[ROWS] = {0.125, -0.75, 0.0};

/**
 * Put the numbers into the formulas at the top of this file.
 *
 * @param size_t row_count
 *   The number of rows.
 *
 * @return struct pass_results
 *   The right results.
 */
static struct pass_results expect_results(size_t row_count) {
  struct pass_results expected = {.output = {0.0}};
  for (size_t t = 0; t < row_count; t++) {
    double r = 1.0 / sqrt(variances[t] + LAYER_NORM_EPSILON);
    for (size_t i = 0; i < FEATURES; i++) {
      size_t place = (t * FEATURES) + i;
      double normalized = deviations[place] * r;
      expected.output[place] = (gain[i] * normalized) + shift[i];
      expected.d_input[place] = r * (centered_gradients[place] - (r * normalized * mean_products[t]));
      expected.d_gain[i] = expected.d_gain[i] + (d_output[place] * normalized);
      expected.d_shift[i] = expected.d_shift[i] + d_output[place];
    }
  }
  return expected;
}

/**
 * Compare the results of some rows.
 *
 * @param size_t row_count
 *   The number of rows.
 * @param const struct pass_results *actual
 *   The results of both passes.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t compare_results(size_t row_count, const struct pass_results *actual) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  struct pass_results expected = expect_results(row_count);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the output, for a block of %zu", row_count); // The room is enough for each number.
  size_t failure_count = unit_test_close_array(name, tolerance, actual->output, expected.output, row_count * FEATURES);
  (void)snprintf(name, sizeof(name), "the gradient of the input, for a block of %zu", row_count); // The room is enough for each number.
  failure_count += unit_test_close_array(name, tolerance, actual->d_input, expected.d_input, row_count * FEATURES);
  (void)snprintf(name, sizeof(name), "the gradient of the gain, for a block of %zu", row_count); // The room is enough for each number.
  failure_count += unit_test_close_array(name, tolerance, actual->d_gain, expected.d_gain, FEATURES);
  (void)snprintf(name, sizeof(name), "the gradient of the shift, for a block of %zu", row_count); // The room is enough for each number.
  return failure_count + unit_test_close_array(name, tolerance, actual->d_shift, expected.d_shift, FEATURES);
}

/**
 * Check both passes.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_passes(struct layer_norm *layer_norm, size_t row_count) {
  const struct test_rows rows = {.input = input, .d_output = d_output, .row_count = row_count};
  struct pass_results actual;
  bool are_taken = run_both_passes(layer_norm, &rows, &actual);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "take a block of %zu", row_count); // The room is enough for each number.
  size_t failure_count = unit_test_report("both passes", name, are_taken);
  return failure_count + compare_results(row_count, &actual);
}

/**
 * Check the smallest LayerNorm: its only value is its own mean. So the output is the shift, and
 * only the shift has a gradient that isn't 0.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_smallest_layer_norm(void) {
  static const double one_gain = 2.0;
  static const double one_shift = 3.0;
  struct layer_norm *layer_norm = create_test_layer_norm(1, &one_gain, &one_shift);
  if (layer_norm == NULL) {
    return 1;
  }
  static const double one_input = 5.0;
  static const double one_d_output = -4.0;
  struct pass_results results;
  const struct test_rows rows = {.input = &one_input, .d_output = &one_d_output, .row_count = 1};
  bool are_taken = run_both_passes(layer_norm, &rows, &results);
  layer_norm_destroy(&layer_norm);
  size_t failure_count = unit_test_report("both passes", "take a row of one value", are_taken);
  failure_count += unit_test_value("the output of a row of one value", results.output[0], 3.0);
  failure_count += unit_test_value("the gradient of the input of a row of one value", results.d_input[0], 0.0);
  failure_count += unit_test_value("the gradient of the gain of a row of one value", results.d_gain[0], 0.0);
  return failure_count + unit_test_value("the gradient of the shift of a row of one value", results.d_shift[0], -4.0);
}

/** {@inheritdoc} */
size_t run_known_answer_unit_tests(void) {
  struct layer_norm *layer_norm = create_test_layer_norm(FEATURES, gain, shift);
  if (layer_norm == NULL) {
    return 1;
  }
  size_t failure_count = check_passes(layer_norm, 1);
  failure_count += check_passes(layer_norm, 2);
  failure_count += check_passes(layer_norm, ROWS);
  layer_norm_destroy(&layer_norm);
  failure_count += check_smallest_layer_norm();
  return failure_count;
}
