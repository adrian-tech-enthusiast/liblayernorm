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
 * @file layer.h
 * @brief What a LayerNorm consists of, how many rows it takes, and which parameters it has.
 *
 * Only the library itself and its tests see it.
 */

#ifndef LAYER_H
#define LAYER_H

#include <stddef.h>
#include <parameter.h>
#include "../include/layernorm.h"

/**
 * A LayerNorm. It owns its four arrays, each with one number for each feature.
 */
struct layer_norm {

  /**
   * How many numbers a row has, at least 1.
   *
   * @var size_t features.
   */
  size_t features;

  /**
   * The largest number of rows for one pass.
   *
   * @var size_t most_rows.
   */
  size_t most_rows;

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
   * @var double *gain_gradient.
   */
  double *gain_gradient;

  /**
   * The gradient of the shift.
   *
   * @var double *shift_gradient.
   */
  double *shift_gradient;
};

/**
 * Tell whether a pass can have so many rows.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param size_t row_count
 *   The number of rows.
 *
 * @return enum layer_norm_status
 *   LAYER_NORM_OK, LAYER_NORM_BAD_ARGUMENT for no row, or LAYER_NORM_TOO_LARGE.
 */
enum layer_norm_status layer_norm_internal_check_rows(const struct layer_norm *layer_norm, size_t row_count);

/**
 * Add the parameters of a LayerNorm to a list. The test of the library gives this function to
 * parameter_check_collection().
 *
 * @param struct parameter_collector *collector
 *   Receives the two blocks.
 * @param void *context
 *   The LayerNorm.
 */
void layer_norm_internal_collect_parameters(struct parameter_collector *collector, void *context);

#endif // LAYER_H
