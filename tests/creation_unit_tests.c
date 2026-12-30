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

#include <limits.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "creation_unit_tests.h"
#include "test_layer_norms.h"

/**
 * Check that a LayerNorm needs a feature, and that nothing happens to one that isn't there.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_features(void) {
  static const int refused_features[] = {0, -1, INT_MIN};
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_features) / sizeof(refused_features[0]); i++) {
    struct layer_norm *layer_norm = layer_norm_create(refused_features[i]);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "refuses %d features", refused_features[i]); // The room is enough for each number.
    failure_count += unit_test_report("layer_norm_create()", layer_norm == NULL, name);
    layer_norm_destroy(layer_norm);
  }
  return failure_count;
}

/**
 * A number of features, and for how many rows a size_t of 64 bits can hold the size.
 */
struct row_limit {

  /**
   * The number of features.
   *
   * @var size_t features.
   */
  size_t features;

  /**
   * The largest number of rows.
   *
   * @var size_t most_rows.
   */
  size_t most_rows;
};

/**
 * Check the largest number of rows for numbers of features that a program can have, and for
 * larger ones, where it goes down to a single row and to none.
 *
 * @return int
 *   How many checks failed.
 */
static int check_row_limits(void) {
  // A size_t can hold the size of 2,305,843,009,213,693,951 doubles.
  static const struct row_limit limits[] = {
    {1, 2305843009213693951},
    {3, 768614336404564650},
    {INT_MAX, 1073741824},
    {1152921504606846975, 2},
    {1152921504606846976, 1},
    {2305843009213693951, 1},
    {2305843009213693952, 0},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); i++) {
    size_t most_rows = layer_norm_internal_find_most_rows(limits[i].features);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "features: %zu, rows: %zu", limits[i].features, limits[i].most_rows); // The room is enough for each number.
    failure_count += unit_test_report("the largest number of rows", most_rows == limits[i].most_rows, name);
  }
  return failure_count;
}

/**
 * Check a new LayerNorm: its features, a gain of 1, a shift of 0, and its largest number of
 * rows.
 *
 * @param int features
 *   The number of features, at most 5.
 * @param size_t most_rows
 *   The largest number of rows for them.
 *
 * @return int
 *   How many checks failed.
 */
static int check_new_layer_norm(int features, size_t most_rows) {
  struct layer_norm *layer_norm = create_plain_layer_norm(features);
  if (layer_norm == NULL) {
    return 1;
  }
  static const double ones[] = {1.0, 1.0, 1.0, 1.0, 1.0};
  static const double zeros[] = {0.0, 0.0, 0.0, 0.0, 0.0};
  int given_features = layer_norm_features(layer_norm);
  const double *gain = layer_norm_gain(layer_norm);
  const double *shift = layer_norm_shift(layer_norm);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a new LayerNorm with %d features", features); // The room is enough for each number.
  int failure_count = unit_test_report(name, given_features == features, "gives their number");
  failure_count += unit_test_report(name, layer_norm->most_rows == most_rows, "knows how many rows it takes");
  (void)snprintf(name, sizeof(name), "the gain of %d features", features); // The room is enough for each number.
  failure_count += unit_test_array(name, gain, ones, (size_t)features, 0.0);
  (void)snprintf(name, sizeof(name), "the shift of %d features", features); // The room is enough for each number.
  failure_count += unit_test_array(name, shift, zeros, (size_t)features, 0.0);
  layer_norm_destroy(layer_norm);
  return failure_count;
}

/**
 * Check that a program can save the gain and the shift of a LayerNorm that it only has as
 * const, and change them all the same: they are values of the LayerNorm, and no part of it.
 *
 * @return int
 *   How many checks failed.
 */
static int check_const_layer_norm(void) {
  static const double new_gain[] = {2.0, 3.0, 4.0};
  static const double new_shift[] = {5.0, 6.0, 7.0};
  struct layer_norm *layer_norm = create_test_layer_norm(3, new_gain, new_shift);
  if (layer_norm == NULL) {
    return 1;
  }
  const struct layer_norm *const_layer_norm = layer_norm;
  const double *gain = layer_norm_gain(const_layer_norm);
  double *shift = layer_norm_shift(const_layer_norm);
  int failure_count = unit_test_array("the gain of a const LayerNorm", gain, new_gain, 3, 0.0);
  failure_count += unit_test_array("the shift of a const LayerNorm", shift, new_shift, 3, 0.0);
  shift[1] = 8.0;
  static const double equal_values[] = {9.0, 9.0, 9.0};
  static const double expected[] = {5.0, 8.0, 7.0};
  double output[3];
  int status = layer_norm_forward(const_layer_norm, equal_values, output);
  failure_count += unit_test_report("layer_norm_forward()", status == 0, "takes a const LayerNorm");
  failure_count += unit_test_array("the output of a const LayerNorm with a new shift", output, expected, 3, 0.0);
  layer_norm_destroy(layer_norm);
  return failure_count;
}

/** {@inheritdoc} */
int run_creation_unit_tests(void) {
  int failure_count = check_refused_features();
  failure_count += check_row_limits();
  failure_count += check_new_layer_norm(1, 2305843009213693951);
  failure_count += check_new_layer_norm(5, 461168601842738790);
  failure_count += check_const_layer_norm();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
