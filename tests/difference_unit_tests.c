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
 * @file difference_unit_tests.c
 * @brief The tests that compare the gradients with finite differences.
 *
 * The loss is the sum of all outputs, each with a weight of its own, so the weights are its
 * gradient with respect to the outputs. When a number of the LayerNorm or of the input changes
 * a little, the change of the loss says what its gradient is.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm.h"
#include "difference_unit_tests.h"
#include "test_layer_norms.h"

/**
 * How far a gradient may be from the slope that is measured.
 */
#define TOLERANCE 1e-9

/**
 * How far a number is moved to measure a slope: a good step for numbers around 1.
 */
#define STEP 1e-4

/**
 * The number of features, and the most rows. struct pass_results has room for them.
 */
#define FEATURES 4
#define MOST_ROWS 3

/**
 * The most numbers that one gradient is of: those of the input.
 */
#define MOST_VALUES (MOST_ROWS * FEATURES)

/**
 * The weights of the outputs in the loss.
 */
static const double loss_weights[MOST_ROWS * FEATURES] = {1.0, -2.0, 0.5, 1.5, 2.0, 1.0, -1.0, 0.25, -0.5, 3.0, 1.0, -1.5};

/**
 * A LayerNorm, and the input of some rows.
 */
struct loss_case {

  /**
   * The LayerNorm.
   *
   * @var struct layer_norm *layer_norm.
   */
  struct layer_norm *layer_norm;

  /**
   * The input.
   *
   * @var double input[MOST_ROWS * FEATURES].
   */
  double input[MOST_ROWS * FEATURES];

  /**
   * The number of rows.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Calculate the loss.
 *
 * @param void *context
 *   The struct loss_case: the LayerNorm and the input.
 *
 * @return double
 *   The loss; NaN when the forward pass fails, so that each check with it fails too.
 */
static double calculate_loss(void *context) {
  const struct loss_case *test = context;
  double output[MOST_ROWS * FEATURES];
  const struct layer_norm_forward_pass pass = {.input = test->input, .output = output, .row_count = test->row_count};
  enum layer_norm_status status = layer_norm_forward(test->layer_norm, &pass);
  if (status != LAYER_NORM_OK) {
    return NAN;
  }
  double loss = 0.0;
  for (size_t i = 0; i < test->row_count * FEATURES; i++) {
    loss = loss + (loss_weights[i] * output[i]);
  }
  return loss;
}

/**
 * A gradient, and what it is of.
 */
struct gradient_check {

  /**
   * What the gradient is of.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The numbers that it is of. Each one is moved and put back.
   *
   * @var double *values.
   */
  double *values;

  /**
   * The gradient.
   *
   * @var const double *gradient.
   */
  const double *gradient;

  /**
   * How many numbers there are, at most MOST_VALUES.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * Check the three gradients of some rows.
 *
 * @param struct loss_case *test
 *   The LayerNorm and the input.
 * @param const char *rows_name
 *   How many rows there are, in words.
 *
 * @return int
 *   How many checks failed.
 */
static int check_gradients(struct loss_case *test, const char *rows_name) {
  struct pass_results results;
  const struct test_rows rows = {.input = test->input, .d_output = loss_weights, .row_count = test->row_count};
  bool are_taken = run_both_passes(test->layer_norm, &rows, &results);
  if (!are_taken) {
    return unit_test_report("both passes", 0, rows_name);
  }
  struct layer_norm_arrays arrays = find_arrays(test->layer_norm);
  const struct gradient_check checks[] = {
    {"input", test->input, results.d_input, test->row_count * FEATURES},
    {"gain", arrays.gain, results.d_gain, FEATURES},
    {"shift", arrays.shift, results.d_shift, FEATURES},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(checks) / sizeof(checks[0]); i++) {
    double slopes[MOST_VALUES] = {0.0};
    int slope_status = unit_test_measure_slopes(checks[i].values, checks[i].count, STEP, calculate_loss, test, slopes);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%s, the gradient of the %s", rows_name, checks[i].name); // The room is enough for each name.
    failure_count += unit_test_report(name, slope_status == 0, "the loss has a slope for each number");
    failure_count += unit_test_array(name, checks[i].gradient, slopes, checks[i].count, TOLERANCE);
  }
  return failure_count;
}

/** {@inheritdoc} */
int run_difference_unit_tests(void) {
  static const double gain[FEATURES] = {0.8, 1.2, 0.9, 1.1};
  static const double shift[FEATURES] = {0.3, -0.2, 0.1, 0.05};
  struct layer_norm *layer_norm = create_test_layer_norm(FEATURES, gain, shift);
  if (layer_norm == NULL) {
    return EXIT_FAILURE;
  }
  struct loss_case test = {.layer_norm = layer_norm, .input = {0.5, -1.5, 2.0, 0.25, 1.0, 0.5, -0.75, 0.3, -0.25, 0.1, 0.8, -1.2}, .row_count = 1};
  int failure_count = check_gradients(&test, "one row");
  test.row_count = MOST_ROWS;
  failure_count += check_gradients(&test, "three rows");
  layer_norm_destroy(&layer_norm);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
