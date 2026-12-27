/**
 * @file backward.c
 * @brief The backward pass, for one row and for many.
 */

#include <stddef.h>
#include "../include/layernorm.h"
#include "statistics.h"

/**
 * What the gradients of one row are calculated from.
 */
struct backward_row {

  /**
   * The LayerNorm.
   *
   * @var const struct layer_norm *layer_norm.
   */
  const struct layer_norm *layer_norm;

  /**
   * The row's input, one value per feature.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * The gradient of the loss with respect to the row's output, one value per feature.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * The statistics of the input. They are found again, so the pass needs nothing from the
   * forward pass.
   *
   * @var struct row_statistics statistics.
   */
  struct row_statistics statistics;
};

/**
 * The two means that couple the features of a row in the gradient of its input. With x_hat the
 * normalized input, and dx_hat = d_output * gain its gradient.
 */
struct gradient_means {

  /**
   * The mean of dx_hat.
   *
   * @var double dx_hat.
   */
  double dx_hat;

  /**
   * The mean of dx_hat * x_hat.
   *
   * @var double dx_hat_x_hat.
   */
  double dx_hat_x_hat;
};

/**
 * Give what the gradients of one row are calculated from.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The row's input.
 * @param const double *d_output
 *   The gradient of the loss with respect to the row's output.
 *
 * @return struct backward_row
 *   The row, with its statistics.
 */
static struct backward_row start_row(const struct layer_norm *layer_norm, const double *input, const double *d_output) {
  struct row_statistics statistics = layer_norm_find_statistics(input, layer_norm->features);
  return (struct backward_row){.layer_norm = layer_norm, .input = input, .d_output = d_output, .statistics = statistics};
}

/**
 * Normalize one value of a row.
 *
 * @param struct row_statistics statistics
 *   The statistics of the row.
 * @param double value
 *   The value.
 *
 * @return double
 *   The normalized value: x_hat.
 */
static inline double normalize_value(struct row_statistics statistics, double value) {
  double deviation = value - statistics.mean;
  return deviation * statistics.reciprocal_deviation;
}

/**
 * Write the gradients of the gain and of the shift for one row.
 *
 * Formula: d_shift_i = d_output_i
 * Formula: d_gain_i = d_output_i * x_hat_i
 *
 * @param const struct backward_row *row
 *   The row.
 * @param double *d_gain
 *   The gradient of the gain.
 * @param double *d_shift
 *   The gradient of the shift.
 */
static void write_parameter_gradients(const struct backward_row *row, double *d_gain, double *d_shift) {
  // A copy, because the compiler can't know that no gradient is written over the row's own.
  struct row_statistics statistics = row->statistics;
  for (int i = 0; i < row->layer_norm->features; i++) {
    double x_hat = normalize_value(statistics, row->input[i]);
    d_shift[i] = row->d_output[i];
    d_gain[i] = row->d_output[i] * x_hat;
  }
}

/**
 * Find the two means that the gradient of the input needs.
 *
 * @param const struct backward_row *row
 *   The row.
 *
 * @return struct gradient_means
 *   The means over the features.
 */
static struct gradient_means find_gradient_means(const struct backward_row *row) {
  int features = row->layer_norm->features;
  double dx_hat_sum = 0.0;
  double dx_hat_x_hat_sum = 0.0;
  for (int i = 0; i < features; i++) {
    double x_hat = normalize_value(row->statistics, row->input[i]);
    double dx_hat = row->d_output[i] * row->layer_norm->gain[i];
    dx_hat_sum = dx_hat_sum + dx_hat;
    dx_hat_x_hat_sum = dx_hat_x_hat_sum + (dx_hat * x_hat);
  }
  return (struct gradient_means){.dx_hat = dx_hat_sum / (double)features, .dx_hat_x_hat = dx_hat_x_hat_sum / (double)features};
}

/**
 * Write the gradient of the input for one row: the chain rule through the normalization. The
 * mean and the variance couple each feature of the row to each other one.
 *
 * Formula: d_input_i = reciprocal_deviation * (dx_hat_i - mean(dx_hat) - x_hat_i * mean(dx_hat * x_hat))
 *
 * @param const struct backward_row *row
 *   The row.
 * @param double *d_input
 *   The gradient of the input.
 */
static void write_input_gradient(const struct backward_row *row, double *d_input) {
  struct gradient_means means = find_gradient_means(row);
  struct row_statistics statistics = row->statistics;
  for (int i = 0; i < row->layer_norm->features; i++) {
    double x_hat = normalize_value(statistics, row->input[i]);
    double dx_hat = row->d_output[i] * row->layer_norm->gain[i];
    double centered = dx_hat - means.dx_hat;
    double correction = x_hat * means.dx_hat_x_hat;
    double remainder = centered - correction;
    d_input[i] = statistics.reciprocal_deviation * remainder;
  }
}

/**
 * Tell whether a backward pass has a NULL pointer among its arguments.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm, or NULL.
 * @param const double *input
 *   The input, or NULL.
 * @param const double *d_output
 *   The output's gradient, or NULL.
 * @param const double *d_gain
 *   The place for the gain's gradient, or NULL.
 * @param const double *d_shift
 *   The place for the shift's gradient, or NULL.
 * @param const double *d_input
 *   The place for the input's gradient, or NULL.
 *
 * @return int
 *   1 when one is NULL; otherwise 0.
 */
static int has_null_pointer(const struct layer_norm *layer_norm, const double *input, const double *d_output, const double *d_gain, const double *d_shift, const double *d_input) {
  if (layer_norm == NULL || input == NULL || d_output == NULL) {
    return 1;
  }
  return d_gain == NULL || d_shift == NULL || d_input == NULL;
}

/** {@inheritdoc} */
int layer_norm_backward(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input) {
  if (has_null_pointer(layer_norm, input, d_output, d_gain, d_shift, d_input)) {
    return 1;
  }
  const struct backward_row row = start_row(layer_norm, input, d_output);
  write_parameter_gradients(&row, d_gain, d_shift);
  write_input_gradient(&row, d_input);
  return 0;
}

/**
 * Set some values to 0.
 *
 * @param double *values
 *   The values.
 * @param int count
 *   The number of values.
 */
static void set_to_zero(double *values, int count) {
  for (int i = 0; i < count; i++) {
    values[i] = 0.0;
  }
}

/**
 * Add the gradient of one row to the sum over the rows.
 *
 * @param double *sums
 *   The sums, one per feature.
 * @param const double *gradient
 *   The gradient of the row.
 * @param int count
 *   The number of features.
 */
static void add_gradient(double *sums, const double *gradient, int count) {
  for (int i = 0; i < count; i++) {
    sums[i] = sums[i] + gradient[i];
  }
}

/** {@inheritdoc} */
int layer_norm_backward_rows(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input, double *d_gain_scratch, double *d_shift_scratch, int rows) {
  if (has_null_pointer(layer_norm, input, d_output, d_gain, d_shift, d_input)) {
    return 1;
  }
  if (d_gain_scratch == NULL || d_shift_scratch == NULL || rows < 1) {
    return 1;
  }
  int features = layer_norm->features;
  set_to_zero(d_gain, features);
  set_to_zero(d_shift, features);
  for (int t = 0; t < rows; t++) {
    size_t row_start = (size_t)t * (size_t)features;
    const struct backward_row row = start_row(layer_norm, &input[row_start], &d_output[row_start]);
    write_parameter_gradients(&row, d_gain_scratch, d_shift_scratch);
    add_gradient(d_gain, d_gain_scratch, features);
    add_gradient(d_shift, d_shift_scratch, features);
    // The normalization couples the features of a row, never two rows: nothing is added up here.
    write_input_gradient(&row, &d_input[row_start]);
  }
  return 0;
}
