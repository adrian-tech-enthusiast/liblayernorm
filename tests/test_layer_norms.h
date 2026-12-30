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
 * Give a backward pass that writes all three gradients into some results.
 *
 * @param const double *input
 *   The input.
 * @param const double *d_output
 *   The gradient of the output.
 * @param struct pass_results *results
 *   The results. They are read and written by the pass, not here.
 *
 * @return struct layer_norm_backward_pass
 *   The pass.
 */
struct layer_norm_backward_pass make_backward_pass(const double *input, const double *d_output, struct pass_results *results);

/**
 * Mark all results before a call that should be refused.
 *
 * @param struct pass_results *results
 *   The results.
 */
void mark_results(struct pass_results *results);

/**
 * Count the marked results that a call has changed.
 *
 * @param const struct pass_results *results
 *   The results, after mark_results() and the call.
 *
 * @return size_t
 *   How many of the numbers are others now: 0 after a call that wrote nothing.
 */
size_t count_changed_results(const struct pass_results *results);

/**
 * Create a LayerNorm as layer_norm_create() makes it, and look at the places of its gain and
 * its shift: a test that writes to them doesn't have to ask again.
 *
 * @param int features
 *   The number of features.
 *
 * @return struct layer_norm*
 *   The LayerNorm, which layer_norm_destroy() frees. NULL when the memory or a place is
 *   missing, and a failed check says so.
 */
struct layer_norm* create_plain_layer_norm(int features);

/**
 * Create a LayerNorm with this gain and this shift.
 *
 * @param int features
 *   The number of features.
 * @param const double *gain
 *   The gain, one value per feature.
 * @param const double *shift
 *   The shift, one value per feature.
 *
 * @return struct layer_norm*
 *   The LayerNorm, as create_plain_layer_norm() gives it.
 */
struct layer_norm* create_test_layer_norm(int features, const double *gain, const double *shift);

#endif // TEST_LAYER_NORMS_H
