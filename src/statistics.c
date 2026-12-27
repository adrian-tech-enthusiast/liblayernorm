/**
 * @file statistics.c
 * @brief The mean and the standard deviation of a row, which both passes need.
 *
 * It is the corrected two-pass algorithm of Chan, Golub and LeVeque. The first pass over the values
 * finds their mean. The second one adds up their deviations from it, and the squares of those.
 *
 * Without rounding, the deviations would add up to 0. But the mean is rounded, so each deviation is
 * off by the same small part of the mean. For a row far from 0, that can be as large as the
 * differences between its values. The mean of the deviations says how large it is: this is the
 * correction. Its square is taken away from the mean of the squares, and the correction itself from
 * each value that is normalized.
 *
 * @see https://doi.org/10.1080/00031305.1983.10483115
 *   Chan, Golub and LeVeque, 1983.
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
 * Give the reciprocal of the standard deviation.
 *
 * @param double variance
 *   The variance, as it was calculated.
 *
 * @return double
 *   The reciprocal; NaN when the variance is no finite number.
 */
static double find_reciprocal_deviation(double variance) {
  // The reciprocal of an infinite deviation is 0, and the row would look like one of equal values.
  if (!isfinite(variance)) {
    return NAN;
  }
  // For a very long row of equal values, the rounding can bring the variance below 0.
  double real_variance = (variance > 0.0) ? variance : 0.0;
  // The paper adds nothing to the variance. Without it, a row of equal values divides by 0.
  double deviation = sqrt(real_variance + LAYER_NORM_EPSILON);
  return 1.0 / deviation;
}

/** {@inheritdoc} */
struct row_statistics layer_norm_internal_find_statistics(const double *values, int count) {
  double mean = find_mean(values, count);
  double sum = 0.0;
  double squared_sum = 0.0;
  for (int i = 0; i < count; i++) {
    double deviation = values[i] - mean;
    sum = sum + deviation;
    squared_sum = squared_sum + (deviation * deviation);
  }
  double correction = sum / (double)count;
  double variance = (squared_sum / (double)count) - (correction * correction);
  double reciprocal_deviation = find_reciprocal_deviation(variance);
  return (struct row_statistics){.mean = mean, .correction = correction, .reciprocal_deviation = reciprocal_deviation};
}
