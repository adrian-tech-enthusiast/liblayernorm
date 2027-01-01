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
 * @file number_unit_tests.c
 * @brief The tests of rows far from 0, of rows of equal values, of NaN and infinities, and of
 *   -0.0.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <allocator.h>
#include <test.h>
#include "../include/layernorm.h"
#include "number_unit_tests.h"
#include "test_layer_norms.h"

/**
 * The number of features. No power of two divides it, so the mean of a row is rounded.
 */
#define FEATURES 7

/**
 * The number of rows in a block, for which struct pass_results has room. The one in the middle is
 * the special one.
 */
#define ROWS 3
#define MIDDLE_START FEATURES

/**
 * How far a result may be from the right one, for results around 1.
 */
#define TOLERANCE 4e-15

/**
 * The parameters of the LayerNorm.
 */
static const double layer_gain[FEATURES] = {1.0, 2.0, -1.5, 0.5, 1.25, -0.75, 3.0};
static const double layer_shift[FEATURES] = {0.5, -0.5, 0.25, 1.0, -2.0, 0.0, 0.75};

/**
 * A row, and the gradient of its output.
 */
static const double near_row[FEATURES] = {0.5, -1.25, 2.0, 0.75, -0.5, 1.5, -2.25};
static const double d_output[FEATURES] = {0.5, -1.0, 0.25, 2.0, -0.75, 1.0, 0.125};

/**
 * What this row gives, calculated with 113 bits from the formulas of the header.
 */
static const struct pass_results near_results = {
  .output = {0.77921949016753189, -2.4291528411574927, -1.7679954062107983, 1.2284523101370715, -2.5394012878236412, -0.74247000794548246, -4.2759508230155729},
  .d_input = {0.54756687532874171, -1.0960498731583259, -0.18853212511214953, 0.88390362803067202, -0.39798859273910447, -0.41699280524948223, 0.66809289289964835},
  .d_gain = {0.13960974508376592, 0.96457642057874637, 0.3363325677017997, 0.91380924054828605, 0.32364077269418462, 0.98996001059397654, -0.20941461762564889},
  .d_shift = {0.5, -1.0, 0.25, 2.0, -0.75, 1.0, 0.125},
};

/**
 * Check that a row gives the same results wherever it stands: only the differences between its
 * values count. Each value is exact also with the distance.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param double distance
 *   What is added to each value of the row.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_far_row(struct layer_norm *layer_norm, double distance) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  double input[FEATURES];
  for (size_t i = 0; i < FEATURES; i++) {
    input[i] = near_row[i] + distance;
  }
  const struct test_rows rows = {.input = input, .d_output = d_output, .row_count = 1};
  struct pass_results actual;
  bool are_taken = run_both_passes(layer_norm, &rows, &actual);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a row at a distance of %g", distance); // The room is enough for each number.
  size_t failure_count = unit_test_report(name, "is taken by both passes", are_taken);
  (void)snprintf(name, sizeof(name), "the output of a row at a distance of %g", distance); // The room is enough for each number.
  failure_count += unit_test_close_array(name, tolerance, actual.output, near_results.output, FEATURES);
  (void)snprintf(name, sizeof(name), "the gradient of the input of a row at a distance of %g", distance); // The room is enough for each number.
  failure_count += unit_test_close_array(name, tolerance, actual.d_input, near_results.d_input, FEATURES);
  (void)snprintf(name, sizeof(name), "the gradient of the gain of a row at a distance of %g", distance); // The room is enough for each number.
  failure_count += unit_test_close_array(name, tolerance, actual.d_gain, near_results.d_gain, FEATURES);
  (void)snprintf(name, sizeof(name), "the gradient of the shift of a row at a distance of %g", distance); // The room is enough for each number.
  return failure_count + unit_test_identical(name, actual.d_shift, near_results.d_shift, FEATURES);
}

/**
 * Check rows of equal values, also of large ones, whose mean is rounded or whose sum is
 * above DBL_MAX:
 * the output is the shift, and the gradients are those of a row of zeros.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_equal_values(struct layer_norm *layer_norm) {
  static const double values[] = {0.0, 0.1, -3.3, 1e15 + 0.3, 1.1e100, -1e149, 1.1e300, -DBL_MAX};
  static const double zeros[FEATURES] = {0.0};
  struct pass_results row_of_zeros = {.output = {0.0}};
  size_t failure_count = 0;
  for (size_t k = 0; k < sizeof(values) / sizeof(values[0]); k++) {
    double input[FEATURES];
    for (size_t i = 0; i < FEATURES; i++) {
      input[i] = values[k];
    }
    const struct test_rows rows = {.input = input, .d_output = d_output, .row_count = 1};
    struct pass_results results = {.output = {0.0}};
    bool are_taken = run_both_passes(layer_norm, &rows, &results);
    if (k == 0) {
      row_of_zeros = results;
    }
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "the output of seven times %g", values[k]); // The room is enough for each number.
    failure_count += unit_test_report(name, "is written", are_taken);
    failure_count += unit_test_identical(name, results.output, layer_shift, FEATURES);
    (void)snprintf(name, sizeof(name), "the gradient of the input of seven times %g", values[k]); // The room is enough for each number.
    failure_count += unit_test_identical(name, results.d_input, row_of_zeros.d_input, FEATURES);
    (void)snprintf(name, sizeof(name), "the gradient of the gain of seven times %g", values[k]); // The room is enough for each number.
    failure_count += unit_test_identical(name, results.d_gain, zeros, FEATURES);
  }
  return failure_count;
}

/**
 * A very long row of equal values. When each step is rounded, their variance is 1e201 and not 0,
 * and the gradient of the input would be nearly 0.
 */
#define LONG_ROW_FEATURES 1187068
#define LONG_ROW_VALUE 0x1.d2dfd6b781044p+387

/**
 * Check this row: each value of the output is the shift, which is 0 in a new LayerNorm. With a
 * gradient of 1 for the first output, that of the first input is a little less than
 * 1 / sqrt(LAYER_NORM_EPSILON), which is 316.2.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_long_row(void) {
  struct layer_norm *long_layer_norm = NULL;
  enum layer_norm_status status = layer_norm_create(LONG_ROW_FEATURES, &long_layer_norm);
  double *arrays = allocator_allocate(LONG_ROW_FEATURES, 3 * sizeof(*arrays));
  if (status != LAYER_NORM_OK || arrays == NULL) {
    layer_norm_destroy(&long_layer_norm);
    allocator_free(arrays);
    return unit_test_report("the long row", "has the memory that it needs", false);
  }
  double *values = arrays;
  double *output = &arrays[LONG_ROW_FEATURES];
  double *d_input = &output[LONG_ROW_FEATURES];
  for (size_t i = 0; i < LONG_ROW_FEATURES; i++) {
    values[i] = LONG_ROW_VALUE;
  }
  const struct layer_norm_forward_pass forward = {.input = values, .output = output, .row_count = 1};
  status = layer_norm_forward(long_layer_norm, &forward);
  size_t zero_count = 0;
  for (size_t i = 0; i < LONG_ROW_FEATURES; i++) {
    zero_count += (output[i] == 0.0) ? 1 : 0;
  }
  size_t failure_count = unit_test_report("a million equal values", "become zeros", status == LAYER_NORM_OK && zero_count == LONG_ROW_FEATURES);

  // The zeros of the output are the gradient that the backward pass gets, with a 1 at the start.
  output[0] = 1.0;
  const struct layer_norm_backward_pass backward = {.input = values, .d_output = output, .d_input = d_input, .row_count = 1};
  status = layer_norm_backward(long_layer_norm, &backward);
  failure_count += unit_test_report("a million equal values", "have the gradient of a row of zeros", status == LAYER_NORM_OK && d_input[0] > 316.2 && d_input[0] < 316.3);
  layer_norm_destroy(&long_layer_norm);
  allocator_free(arrays);
  return failure_count;
}

/**
 * A row whose variance is no finite number.
 */
struct special_row {

  /**
   * What is special.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The values.
   *
   * @var double values[FEATURES].
   */
  double values[FEATURES];
};

/**
 * The rows: NaN and each infinity at one place, a sum above DBL_MAX, and squares above it.
 */
static const struct special_row special_rows[] = {
  {"NaN at the start", {NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0}},
  {"NaN at the end", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, NAN}},
  {"infinity", {1.0, 2.0, INFINITY, 3.0, 4.0, 5.0, 6.0}},
  {"-infinity", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -INFINITY}},
  {"both infinities", {1.0, INFINITY, 2.0, -INFINITY, 3.0, 4.0, 5.0}},
  {"a sum above DBL_MAX", {DBL_MAX, DBL_MAX, 1.0, 2.0, 3.0, 4.0, 5.0}},
  {"squares above DBL_MAX", {1e200, -1e200, 1.0, 2.0, 3.0, 4.0, 5.0}},
};

/**
 * Tell whether every value of an array is NaN.
 *
 * @param const double *values
 *   The values.
 * @param size_t count
 *   The number of values.
 *
 * @return bool
 *   true when it is; otherwise false.
 */
static bool is_all_nan(const double *values, size_t count) {
  size_t nan_count = 0;
  for (size_t i = 0; i < count; i++) {
    nan_count += isnan(values[i]) ? 1 : 0;
  }
  return nan_count == count;
}

/**
 * Run both passes over a block of three rows: near_row, a special row, and near_row again.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *special_values
 *   The values of the row in the middle.
 * @param struct pass_results *results
 *   Receives the results.
 *
 * @return bool
 *   true when both passes take the block; otherwise false.
 */
static bool run_block(struct layer_norm *layer_norm, const double *special_values, struct pass_results *results) {
  double input[ROWS * FEATURES];
  double rows_d_output[ROWS * FEATURES];
  for (size_t i = 0; i < FEATURES; i++) {
    input[i] = near_row[i];
    input[MIDDLE_START + i] = special_values[i];
    input[(2 * FEATURES) + i] = near_row[i];
    rows_d_output[i] = d_output[i];
    rows_d_output[MIDDLE_START + i] = d_output[i];
    rows_d_output[(2 * FEATURES) + i] = d_output[i];
  }
  const struct test_rows rows = {.input = input, .d_output = rows_d_output, .row_count = ROWS};
  return run_both_passes(layer_norm, &rows, results);
}

/**
 * Check what one of the rows beside a special row gives: the same as alone.
 *
 * @param const char *special_name
 *   What is special in the row beside it.
 * @param const char *what
 *   Which results they are.
 * @param const double *actual
 *   The results.
 * @param const double *expected
 *   Those of the row alone.
 *
 * @return size_t
 *   0 when they agree; otherwise 1.
 */
static size_t check_row_beside(const char *special_name, const char *what, const double *actual, const double *expected) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: %s", special_name, what); // The room is enough for each name.
  return unit_test_close_array(name, tolerance, actual, expected, FEATURES);
}

/**
 * Check that the rows beside a special row give the same as alone, and that the gradient of the
 * shift, which needs no input, is the sum over the three rows.
 *
 * @param const char *special_name
 *   What is special in the row between them.
 * @param const struct pass_results *results
 *   The results of the block.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_rows_beside(const char *special_name, const struct pass_results *results) {
  static const double expected_d_shift[FEATURES] = {1.5, -3.0, 0.75, 6.0, -2.25, 3.0, 0.375};
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: the gradient of the shift", special_name); // The room is enough for each name.
  size_t failure_count = unit_test_identical(name, results->d_shift, expected_d_shift, FEATURES);
  failure_count += check_row_beside(special_name, "the output of the row before it", results->output, near_results.output);
  failure_count += check_row_beside(special_name, "the output of the row behind it", &results->output[2 * FEATURES], near_results.output);
  failure_count += check_row_beside(special_name, "the gradient of the input before it", results->d_input, near_results.d_input);
  return failure_count + check_row_beside(special_name, "the gradient of the input behind it", &results->d_input[2 * FEATURES], near_results.d_input);
}

/**
 * Check that a special row in the middle of a block gives NaN, and changes no row beside it.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct special_row *test
 *   The row.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_special_row(struct layer_norm *layer_norm, const struct special_row *test) {
  struct pass_results results;
  bool are_taken = run_block(layer_norm, test->values, &results);
  size_t failure_count = unit_test_report(test->name, "is taken by both passes", are_taken);
  bool is_output_nan = is_all_nan(&results.output[MIDDLE_START], FEATURES);
  failure_count += unit_test_report(test->name, "gives NaN for the output of its row", is_output_nan);
  bool is_d_input_nan = is_all_nan(&results.d_input[MIDDLE_START], FEATURES);
  failure_count += unit_test_report(test->name, "gives NaN for the gradient of its row's input", is_d_input_nan);
  bool is_d_gain_nan = is_all_nan(results.d_gain, FEATURES);
  failure_count += unit_test_report(test->name, "gives NaN for the gradient of the gain", is_d_gain_nan);
  return failure_count + check_rows_beside(test->name, &results);
}

/**
 * Check that the largest values for which the header promises a finite variance have one: half
 * of the row is on each side.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_largest_values(const struct layer_norm *layer_norm) {
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  static const double input[FEATURES] = {1e149, -1e149, 1e149, -1e149, 1e149, -1e149, 0.0};

  // The mean is 0, and the variance 6/7 * 1e298. Each result is +-sqrt(7/6) with the gain, and the
  // shift.
  double reciprocal = sqrt(7.0 / 6.0);
  double expected[FEATURES];
  for (size_t i = 0; i < FEATURES; i++) {
    double sign = (i % 2 == 0) ? 1.0 : -1.0;
    double normalized = (i == FEATURES - 1) ? 0.0 : sign * reciprocal;
    expected[i] = (layer_gain[i] * normalized) + layer_shift[i];
  }
  double output[FEATURES];
  const struct layer_norm_forward_pass pass = {.input = input, .output = output, .row_count = 1};
  enum layer_norm_status status = layer_norm_forward(layer_norm, &pass);
  size_t failure_count = unit_test_report("values of 1e149", "are taken", status == LAYER_NORM_OK);
  return failure_count + unit_test_close_array("the output of values of 1e149", tolerance, output, expected, FEATURES);
}

/**
 * Check that a gradient of -0.0 for the whole output gives 0.0 for the gain and for the shift,
 * and never -0.0: both are sums that begin at 0.0.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param size_t row_count
 *   The number of rows, at most ROWS.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_negative_zeros(struct layer_norm *layer_norm, size_t row_count) {
  double input[ROWS * FEATURES];
  double negative_zeros[ROWS * FEATURES];
  for (size_t i = 0; i < ROWS * FEATURES; i++) {
    input[i] = near_row[i % FEATURES];
    negative_zeros[i] = -0.0;
  }
  const struct test_rows rows = {.input = input, .d_output = negative_zeros, .row_count = row_count};
  struct pass_results results;
  bool are_taken = run_both_passes(layer_norm, &rows, &results);
  static const double zeros[FEATURES] = {0.0};
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a gradient of -0.0 for a block of %zu", row_count); // The room is enough for each number.
  size_t failure_count = unit_test_report(name, "is taken", are_taken);
  (void)snprintf(name, sizeof(name), "the gradient of the gain from -0.0, for a block of %zu", row_count); // The room is enough for each number.
  failure_count += unit_test_identical(name, results.d_gain, zeros, FEATURES);
  (void)snprintf(name, sizeof(name), "the gradient of the shift from -0.0, for a block of %zu", row_count); // The room is enough for each number.
  return failure_count + unit_test_identical(name, results.d_shift, zeros, FEATURES);
}

/** {@inheritdoc} */
size_t run_number_unit_tests(void) {
  struct layer_norm *layer_norm = create_test_layer_norm(FEATURES, layer_gain, layer_shift);
  if (layer_norm == NULL) {
    return 1;
  }
  static const double distances[] = {0.0, 1024.0, -1048576.0, 1073741824.0, 1099511627776.0};
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(distances) / sizeof(distances[0]); i++) {
    failure_count += check_far_row(layer_norm, distances[i]);
  }
  failure_count += check_equal_values(layer_norm);
  failure_count += check_long_row();
  for (size_t i = 0; i < sizeof(special_rows) / sizeof(special_rows[0]); i++) {
    failure_count += check_special_row(layer_norm, &special_rows[i]);
  }
  failure_count += check_largest_values(layer_norm);
  failure_count += check_negative_zeros(layer_norm, 1);
  failure_count += check_negative_zeros(layer_norm, ROWS);
  layer_norm_destroy(&layer_norm);
  return failure_count;
}
