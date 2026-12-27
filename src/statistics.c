/**
 * @file statistics.c
 * @brief The mean and the standard deviation of a row, which both passes need.
 */

#include <math.h>
#include "../include/layernorm.h"
#include "statistics.h"

/**
 * Find the mean of some values.
 *
 * @param const double *values
 *   The values.
 * @param int count
 *   The number of values, at least 1.
 *
 * @return double
 *   The mean.
 */
static double find_mean(const double *values, int count) {
  double sum = 0.0;
  for (int i = 0; i < count; i++) {
    sum = sum + values[i];
  }
  return sum / (double)count;
}

/**
 * Find the variance of some values: the mean of their squared deviations.
 *
 * @param const double *values
 *   The values.
 * @param int count
 *   The number of values, at least 1.
 * @param double mean
 *   Their mean.
 *
 * @return double
 *   The variance.
 */
static double find_variance(const double *values, int count, double mean) {
  double squared_sum = 0.0;
  for (int i = 0; i < count; i++) {
    double deviation = values[i] - mean;
    squared_sum = squared_sum + (deviation * deviation);
  }
  return squared_sum / (double)count;
}

/** {@inheritdoc} */
struct row_statistics layer_norm_find_statistics(const double *values, int count) {
  double mean = find_mean(values, count);
  double variance = find_variance(values, count, mean);
  // The paper adds nothing to the variance. Without it, a row of equal values divides by 0.
  double deviation = sqrt(variance + LAYER_NORM_EPSILON);
  return (struct row_statistics){.mean = mean, .reciprocal_deviation = 1.0 / deviation};
}
