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

#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "refusal_unit_tests.h"
#include "test_layer_norms.h"

/**
 * The number of features, and the largest number of rows, which is set by hand here.
 */
#define FEATURES 3
#define ROWS_SET_BY_HAND 2

/**
 * The rows for which the arrays have values: one more than the LayerNorm takes. So a pass that
 * should be refused for its rows has no other reason. struct pass_results has room for them.
 */
#define ARRAY_ROWS 3

/**
 * The parameters of the LayerNorm.
 */
static double layer_gain[FEATURES] = {1.0, 2.0, 3.0};
static double layer_shift[FEATURES] = {0.5, -0.5, 0.25};

/**
 * A LayerNorm whose largest number of rows is set by hand. One from layer_norm_create() refuses
 * a number of rows that an int can hold only when it has more than a billion features.
 */
static const struct layer_norm layer_norm_set_by_hand = {.features = FEATURES, .most_rows = ROWS_SET_BY_HAND, .gain = layer_gain, .shift = layer_shift};

/**
 * The input and the output's gradient for ARRAY_ROWS rows.
 */
static const double rows_input[ARRAY_ROWS * FEATURES] = {1.0, -1.0, 2.0, 0.5, 3.0, 4.0, -2.0, 5.0, 1.5};
static const double rows_d_output[ARRAY_ROWS * FEATURES] = {1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0};

/**
 * What a call leaves out, or its number of rows.
 */
struct refused_pass {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * The LayerNorm.
   *
   * @var const struct layer_norm *layer_norm.
   */
  const struct layer_norm *layer_norm;

  /**
   * The input.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * 1 when there is a place for the results.
   *
   * @var int has_place.
   */
  int has_place;

  /**
   * The number of rows.
   *
   * @var int rows.
   */
  int rows;
};

/**
 * The forward passes that are refused.
 */
static const struct refused_pass refused_forward_passes[] = {
  {"no LayerNorm", NULL, rows_input, 1, 1},
  {"no input", &layer_norm_set_by_hand, NULL, 1, 1},
  {"no output", &layer_norm_set_by_hand, rows_input, 0, 1},
  {"no rows", &layer_norm_set_by_hand, rows_input, 1, 0},
  {"-1 rows", &layer_norm_set_by_hand, rows_input, 1, -1},
  {"the smallest number for the rows", &layer_norm_set_by_hand, rows_input, 1, INT_MIN},
  {"one row more than the limit that is set by hand", &layer_norm_set_by_hand, rows_input, 1, ROWS_SET_BY_HAND + 1},
  {"the largest number for the rows", &layer_norm_set_by_hand, rows_input, 1, INT_MAX},
};

/**
 * Check the forward passes that are refused. The ones with one row go to both functions.
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward_passes(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_forward_passes) / sizeof(refused_forward_passes[0]); i++) {
    const struct refused_pass *test = &refused_forward_passes[i];
    struct pass_results results;
    mark_results(&results);
    double *place = (test->has_place != 0) ? results.output : NULL;
    int status = layer_norm_forward_rows(test->layer_norm, test->input, place, test->rows);
    size_t change_count = count_changed_results(&results);
    failure_count += unit_test_report("layer_norm_forward_rows() refuses", status == 1 && change_count == 0, test->reason);
    if (test->rows == 1) {
      status = layer_norm_forward(test->layer_norm, test->input, place);
      change_count = count_changed_results(&results);
      failure_count += unit_test_report("layer_norm_forward() refuses", status == 1 && change_count == 0, test->reason);
    }
  }
  return failure_count;
}

/**
 * Check that a backward pass is refused by both functions, and that no gradient changes.
 *
 * @param const char *reason
 *   The reason.
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_backward_pass *pass
 *   The pass.
 * @param const struct pass_results *results
 *   The marked results, where the pass would write.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_pass(const char *reason, const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass, const struct pass_results *results) {
  int status = layer_norm_backward(layer_norm, pass);
  int status_of_rows = layer_norm_backward_rows(layer_norm, pass, ROWS_SET_BY_HAND);
  size_t change_count = count_changed_results(results);
  int failure_count = unit_test_report("layer_norm_backward() refuses", status == 1 && change_count == 0, reason);
  return failure_count + unit_test_report("layer_norm_backward_rows() refuses", status_of_rows == 1 && change_count == 0, reason);
}

/**
 * Check a backward pass without each of the things that it needs.
 *
 * @return int
 *   How many checks failed.
 */
static int check_incomplete_passes(void) {
  struct pass_results results;
  mark_results(&results);
  const struct layer_norm_backward_pass whole_pass = make_backward_pass(rows_input, rows_d_output, &results);
  struct layer_norm_backward_pass pass = whole_pass;
  int failure_count = check_refused_pass("no LayerNorm", NULL, &pass, &results);
  failure_count += check_refused_pass("no arrays", &layer_norm_set_by_hand, NULL, &results);
  pass.input = NULL;
  failure_count += check_refused_pass("no input", &layer_norm_set_by_hand, &pass, &results);
  pass = whole_pass;
  pass.d_output = NULL;
  failure_count += check_refused_pass("no gradient of the output", &layer_norm_set_by_hand, &pass, &results);
  pass = whole_pass;
  pass.d_gain = NULL;
  failure_count += check_refused_pass("no place for the gradient of the gain", &layer_norm_set_by_hand, &pass, &results);
  pass = whole_pass;
  pass.d_shift = NULL;
  return failure_count + check_refused_pass("no place for the gradient of the shift", &layer_norm_set_by_hand, &pass, &results);
}

/**
 * Check a backward pass for numbers of rows that no pass can have, and for the largest one.
 *
 * @return int
 *   How many checks failed.
 */
static int check_backward_rows(void) {
  static const int refused_rows[] = {0, -1, INT_MIN, ROWS_SET_BY_HAND + 1, INT_MAX};
  struct pass_results results;
  mark_results(&results);
  const struct layer_norm_backward_pass pass = make_backward_pass(rows_input, rows_d_output, &results);
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_rows) / sizeof(refused_rows[0]); i++) {
    int status = layer_norm_backward_rows(&layer_norm_set_by_hand, &pass, refused_rows[i]);
    size_t change_count = count_changed_results(&results);
    char reason[NAME_SIZE];
    (void)snprintf(reason, sizeof(reason), "%d rows", refused_rows[i]); // The room is enough for each number.
    failure_count += unit_test_report("layer_norm_backward_rows() refuses", status == 1 && change_count == 0, reason);
  }
  int status = layer_norm_backward_rows(&layer_norm_set_by_hand, &pass, ROWS_SET_BY_HAND);
  return failure_count + unit_test_report("layer_norm_backward_rows()", status == 0, "takes as many rows as the limit that is set by hand");
}

/**
 * Check a backward pass without a place for the gradient of the input: it is skipped, and the
 * other two are the same.
 *
 * @return int
 *   How many checks failed.
 */
static int check_skipped_gradient(void) {
  struct pass_results all;
  struct pass_results results;
  struct layer_norm_backward_pass pass = make_backward_pass(rows_input, rows_d_output, &all);
  int status = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  pass = make_backward_pass(rows_input, rows_d_output, &results);
  pass.d_input = NULL;
  int status_without = layer_norm_backward(&layer_norm_set_by_hand, &pass);
  int failure_count = unit_test_report("layer_norm_backward()", status == 0 && status_without == 0, "takes no place for the gradient of the input");
  failure_count += unit_test_array("the gradient of the gain beside a skipped one", results.d_gain, all.d_gain, FEATURES, 0.0);
  return failure_count + unit_test_array("the gradient of the shift beside a skipped one", results.d_shift, all.d_shift, FEATURES, 0.0);
}

/**
 * Check what the functions that give a part of a LayerNorm say without a LayerNorm.
 *
 * @return int
 *   How many checks failed.
 */
static int check_missing_layer_norm(void) {
  const double *gain = layer_norm_gain(NULL);
  int failure_count = unit_test_report("layer_norm_gain()", gain == NULL, "gives NULL for no LayerNorm");
  const double *shift = layer_norm_shift(NULL);
  failure_count += unit_test_report("layer_norm_shift()", shift == NULL, "gives NULL for no LayerNorm");
  int features = layer_norm_features(NULL);
  return failure_count + unit_test_report("layer_norm_features()", features == 0, "gives 0 for no LayerNorm");
}

/** {@inheritdoc} */
int run_refusal_unit_tests(void) {
  int failure_count = check_forward_passes();
  failure_count += check_incomplete_passes();
  failure_count += check_backward_rows();
  failure_count += check_skipped_gradient();
  failure_count += check_missing_layer_norm();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
