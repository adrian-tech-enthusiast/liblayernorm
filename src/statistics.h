/**
 * @file statistics.h
 * @brief The mean and the standard deviation of a row, which both passes need.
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
   * The mean of the values.
   *
   * @var double mean.
   */
  double mean;

  /**
   * 1 / sqrt(variance + LAYER_NORM_EPSILON), with the variance of the values.
   *
   * @var double reciprocal_deviation.
   */
  double reciprocal_deviation;
};

/**
 * Find the statistics of a row.
 *
 * Formula: mean = (1/N) * sum_i x_i
 * Formula: variance = (1/N) * sum_i (x_i - mean)^2
 *
 * @param const double *values
 *   The values of the row.
 * @param int count
 *   The number of values, at least 1.
 *
 * @return struct row_statistics
 *   The mean and the reciprocal deviation.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formula 16.
 */
struct row_statistics layer_norm_find_statistics(const double *values, int count);

#endif // STATISTICS_H
