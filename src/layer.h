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
 * @brief What a LayerNorm holds, and what the passes ask about its size.
 *
 * Only the library itself sees it.
 */

#ifndef LAYER_H
#define LAYER_H

#include <stddef.h>
#include "../include/layernorm.h"

/**
 * A LayerNorm.
 */
struct layer_norm {

  /**
   * The number of features in a row.
   *
   * @var int features.
   */
  int features;

  /**
   * The largest number of rows for one pass, from layer_norm_internal_find_most_rows().
   *
   * @var size_t most_rows.
   */
  size_t most_rows;

  /**
   * The gain, one value per feature.
   *
   * @var double *gain.
   */
  double *gain;

  /**
   * The shift, one value per feature.
   *
   * @var double *shift.
   */
  double *shift;
};

/**
 * Find the largest number of rows whose values have a size that a size_t can hold.
 *
 * Formula: rows * features * sizeof(double) <= SIZE_MAX
 *
 * @param size_t features
 *   The number of features in a row, at least 1.
 *
 * @return size_t
 *   The number of rows; 0 when the values of one row are too many already.
 */
size_t layer_norm_internal_find_most_rows(size_t features);

/**
 * Tell whether a pass can have this number of rows.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param int rows
 *   The number of rows.
 *
 * @return int
 *   1 from one row on, as long as a size_t can hold the size of the rows; otherwise 0.
 */
int layer_norm_internal_can_take_rows(const struct layer_norm *layer_norm, int rows);

#endif // LAYER_H
