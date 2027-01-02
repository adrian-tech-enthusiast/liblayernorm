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
 * @file creation_unit_tests.c
 * @brief The tests of a new LayerNorm, and of the way to its gain and its shift.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <test.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "creation_unit_tests.h"
#include "test_layer_norms.h"

/**
 * Check that a LayerNorm needs a feature, and not more of them than an array can have.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_refused_features(void) {
  struct layer_norm *other = create_plain_layer_norm(1);
  struct layer_norm *layer_norm = other;
  enum layer_norm_status status = layer_norm_create(0, &layer_norm);
  size_t failure_count = unit_test_report("layer_norm_create() refuses", "no features", status == LAYER_NORM_BAD_ARGUMENT && layer_norm == NULL);
  layer_norm = other;
  status = layer_norm_create(((size_t)PTRDIFF_MAX / sizeof(double)) + 1, &layer_norm);
  failure_count += unit_test_report("layer_norm_create() refuses", "one feature more than an array can have", status == LAYER_NORM_TOO_LARGE && layer_norm == NULL);
  layer_norm = other;
  status = layer_norm_create((size_t)(3 - 4), &layer_norm);
  failure_count += unit_test_report("layer_norm_create() refuses", "a number of features that went below 0", status == LAYER_NORM_TOO_LARGE && layer_norm == NULL);
  status = layer_norm_create(1, NULL);
  failure_count += unit_test_report("layer_norm_create() refuses", "no place for the LayerNorm", status == LAYER_NORM_BAD_ARGUMENT);
  layer_norm_destroy(&other);
  return failure_count;
}

/**
 * Check that the pointer of a LayerNorm that is gone is NULL, and that nothing happens for NULL.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_destroyed_layer_norm(void) {
  struct layer_norm *layer_norm = create_plain_layer_norm(2);
  layer_norm_destroy(&layer_norm);
  size_t failure_count = unit_test_report("layer_norm_destroy()", "sets the pointer to NULL", layer_norm == NULL);
  layer_norm_destroy(&layer_norm);
  layer_norm_destroy(NULL);
  return failure_count + unit_test_report("layer_norm_destroy()", "takes a LayerNorm that is gone, and no address", layer_norm == NULL);
}

/**
 * Check a new LayerNorm: its features, a gain of 1, a shift and a gradient of 0, and its largest
 * number of rows. 2^64 bytes less one hold 2^61 values less one, and all rows have to fit into
 * that.
 *
 * @param size_t features
 *   The number of features, at most 5.
 * @param size_t most_rows
 *   The largest number of rows for them.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_new_layer_norm(size_t features, size_t most_rows) {
  struct layer_norm *layer_norm = create_plain_layer_norm(features);
  if (layer_norm == NULL) {
    return 1;
  }
  static const double ones[] = {1.0, 1.0, 1.0, 1.0, 1.0};
  static const double zeros[] = {0.0, 0.0, 0.0, 0.0, 0.0};
  size_t given_features = layer_norm_features(layer_norm);
  struct layer_norm_arrays arrays = find_arrays(layer_norm);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a new LayerNorm with %zu features", features); // The room is enough for each number.
  size_t failure_count = unit_test_report(name, "gives their number", given_features == features);
  failure_count += unit_test_report(name, "knows how many rows it takes", layer_norm->most_rows == most_rows);
  bool is_d_gain_zero = unit_test_are_same_numbers(arrays.d_gain, zeros, features);
  bool is_d_shift_zero = unit_test_are_same_numbers(arrays.d_shift, zeros, features);
  failure_count += unit_test_report(name, "has a gradient of 0", is_d_gain_zero && is_d_shift_zero);
  (void)snprintf(name, sizeof(name), "the gain of %zu features", features); // The room is enough for each number.
  failure_count += unit_test_identical(name, arrays.gain, ones, features);
  (void)snprintf(name, sizeof(name), "the shift of %zu features", features); // The room is enough for each number.
  failure_count += unit_test_identical(name, arrays.shift, zeros, features);
  layer_norm_destroy(&layer_norm);
  return failure_count;
}

/**
 * Check that a program can read the gain and the shift of a LayerNorm that it only has as const,
 * and that the forward pass takes it.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_const_layer_norm(void) {
  static const double new_gain[] = {2.0, 3.0, 4.0};
  static const double new_shift[] = {5.0, 6.0, 7.0};
  struct layer_norm *layer_norm = create_test_layer_norm(3, new_gain, new_shift);
  if (layer_norm == NULL) {
    return 1;
  }
  const struct layer_norm *const_layer_norm = layer_norm;
  const double *gain = layer_norm_gain(const_layer_norm);
  const double *shift = layer_norm_shift(const_layer_norm);
  size_t failure_count = unit_test_identical("the gain of a const LayerNorm", gain, new_gain, 3);
  failure_count += unit_test_identical("the shift of a const LayerNorm", shift, new_shift, 3);
  struct layer_norm_arrays arrays = find_arrays(layer_norm);
  arrays.shift[1] = 8.0;
  static const double equal_values[] = {9.0, 9.0, 9.0};
  static const double expected[] = {5.0, 8.0, 7.0};
  double output[3];
  const struct layer_norm_forward_pass pass = {.input = equal_values, .output = output, .row_count = 1};
  enum layer_norm_status status = layer_norm_forward(const_layer_norm, &pass);
  failure_count += unit_test_report("layer_norm_forward()", "takes a const LayerNorm", status == LAYER_NORM_OK);
  failure_count += unit_test_identical("the output of a const LayerNorm with a new shift", output, expected, 3);
  layer_norm_destroy(&layer_norm);
  return failure_count;
}

/** {@inheritdoc} */
size_t run_creation_unit_tests(void) {
  size_t failure_count = check_refused_features();
  failure_count += check_destroyed_layer_norm();
  failure_count += check_new_layer_norm(1, 1152921504606846975U);
  failure_count += check_new_layer_norm(3, 384307168202282325U);
  failure_count += check_new_layer_norm(5, 230584300921369395U);
  failure_count += check_const_layer_norm();
  return failure_count;
}
