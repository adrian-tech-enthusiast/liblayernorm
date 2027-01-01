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
 * @file statistics.h
 * @brief What a row is normalized with, and its normalized values, which both passes need.
 *
 * These functions belong to the library alone: the caller has checked the pointers.
 */

#ifndef STATISTICS_H
#define STATISTICS_H

#include <math.h>
#include <stddef.h>
#include <stats_spread.h>
#include "../include/layernorm.h"

/**
 * What a row is normalized with.
 */
struct row_statistics {

  /**
   * The mean of the values, as a double has it.
   *
   * @var double mean.
   */
  double mean;

  /**
   * What the rounding of the mean leaves: the mean of all deviations from it.
   *
   * @var double correction.
   */
  double correction;

  /**
   * 1 / sqrt(variance + LAYER_NORM_EPSILON), with the variance of the values. NaN when the
   * variance is no finite number.
   *
   * @var double reciprocal_deviation.
   */
  double reciprocal_deviation;
};

/**
 * Find what a row is normalized with. The mean and the variance are those of libstats, which calls
 * the rest of the rounded mean its correction. With it, a row far from 0 keeps its digits. All
 * three numbers are NaN when the variance is no finite number.
 *
 * @param const double *values
 *   The values of the row.
 * @param size_t count
 *   The number of values, at least 1.
 *
 * @return struct row_statistics
 *   The statistics.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formula 16.
 */
static inline struct row_statistics layer_norm_internal_find_statistics(const double *values, size_t count) {
  struct stats_spread spread = stats_measure_spread(values, count);

  // The paper adds nothing to the variance. Without it, a row of equal values divides by 0.
  double deviation = sqrt(spread.population_variance + LAYER_NORM_EPSILON);
  return (struct row_statistics){.mean = spread.mean, .correction = spread.mean_correction, .reciprocal_deviation = 1.0 / deviation};
}

/**
 * Normalize one value of a row.
 *
 * Formula: x_hat = ((x - mean) - correction) * reciprocal_deviation
 *
 * The mean and the correction are taken away one after the other: their sum would be rounded
 * to a double, and the correction would be lost again.
 *
 * @param struct row_statistics statistics
 *   The statistics of the row.
 * @param double value
 *   The value.
 *
 * @return double
 *   The normalized value.
 */
static inline double layer_norm_internal_normalize(struct row_statistics statistics, double value) {
  double deviation = (value - statistics.mean) - statistics.correction;
  return deviation * statistics.reciprocal_deviation;
}

#endif // STATISTICS_H
