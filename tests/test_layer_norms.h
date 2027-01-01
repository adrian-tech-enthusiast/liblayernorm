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
 * @file test_layer_norms.h
 * @brief LayerNorms for the tests, and room for what the passes give.
 */

#ifndef TEST_LAYER_NORMS_H
#define TEST_LAYER_NORMS_H

#include <stdbool.h>
#include <stddef.h>
#include "../include/layernorm.h"

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * The most features and the most rows for which struct pass_results has room.
 */
#define RESULT_FEATURES 7
#define RESULT_ROWS 3
#define RESULT_VALUES (RESULT_ROWS * RESULT_FEATURES)

/**
 * What both passes give for some rows.
 */
struct pass_results {

  /**
   * The output, one row behind the other.
   *
   * @var double output[RESULT_VALUES].
   */
  double output[RESULT_VALUES];

  /**
   * The gradient of the input, one row behind the other.
   *
   * @var double d_input[RESULT_VALUES].
   */
  double d_input[RESULT_VALUES];

  /**
   * The gradient of the gain.
   *
   * @var double d_gain[RESULT_FEATURES].
   */
  double d_gain[RESULT_FEATURES];

  /**
   * The gradient of the shift.
   *
   * @var double d_shift[RESULT_FEATURES].
   */
  double d_shift[RESULT_FEATURES];
};

/**
 * What both passes get for some rows.
 */
struct test_rows {

  /**
   * The input.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * The gradient of the output.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * The number of rows, at most RESULT_ROWS.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Run both passes, and copy the gradient of the LayerNorm into the results. Before the backward
 * pass, every place of that gradient holds 99, so a pass that adds to it is seen.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm, with at most RESULT_FEATURES features.
 * @param const struct test_rows *rows
 *   The rows.
 * @param struct pass_results *results
 *   Receives what both passes give.
 *
 * @return bool
 *   true when both passes take the rows; otherwise false.
 */
bool run_both_passes(struct layer_norm *layer_norm, const struct test_rows *rows, struct pass_results *results);

/**
 * The arrays of a LayerNorm, as a program finds them: in the list of its parameters.
 */
struct layer_norm_arrays {

  /**
   * The gain.
   *
   * @var double *gain.
   */
  double *gain;

  /**
   * The shift.
   *
   * @var double *shift.
   */
  double *shift;

  /**
   * The gradient of the gain.
   *
   * @var double *d_gain.
   */
  double *d_gain;

  /**
   * The gradient of the shift.
   *
   * @var double *d_shift.
   */
  double *d_shift;
};

/**
 * Find the arrays of a LayerNorm in the list of its parameters.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return struct layer_norm_arrays
 *   The arrays. All of them are NULL when the LayerNorm doesn't list two blocks.
 */
struct layer_norm_arrays find_arrays(struct layer_norm *layer_norm);

/**
 * Create a LayerNorm as layer_norm_create() makes it, and look at its arrays: a test that writes to
 * them doesn't have to ask again.
 *
 * @param size_t features
 *   The number of features.
 *
 * @return struct layer_norm*
 *   The LayerNorm, which layer_norm_destroy() frees. NULL when the memory or an array
 *   is missing, and a failed check says so.
 */
struct layer_norm* create_plain_layer_norm(size_t features);

/**
 * Create a LayerNorm with this gain and this shift.
 *
 * @param size_t features
 *   The number of features.
 * @param const double *gain
 *   The gain, one value per feature.
 * @param const double *shift
 *   The shift, one value per feature.
 *
 * @return struct layer_norm*
 *   The LayerNorm, as create_plain_layer_norm() gives it.
 */
struct layer_norm* create_test_layer_norm(size_t features, const double *gain, const double *shift);

#endif // TEST_LAYER_NORMS_H
