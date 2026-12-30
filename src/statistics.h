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
 * @brief The mean and the standard deviation of a row, and its normalized values, which both
 *   passes need.
 *
 * These functions belong to the library alone: the caller has checked the pointers.
 */

#ifndef STATISTICS_H
#define STATISTICS_H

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
 * Find the statistics of a row.
 *
 * Formula: mean = (1/N) * sum_i x_i
 * Formula: correction = (1/N) * sum_i (x_i - mean)
 * Formula: variance = (1/N) * sum_i (x_i - mean)^2 - correction^2
 *
 * The correction would be 0 without rounding. With it, a row far from 0 keeps its digits:
 * statistics.c says at its top why.
 *
 * @param const double *values
 *   The values of the row.
 * @param int count
 *   The number of values, at least 1.
 *
 * @return struct row_statistics
 *   The statistics.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formula 16.
 */
struct row_statistics layer_norm_internal_find_statistics(const double *values, int count);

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
