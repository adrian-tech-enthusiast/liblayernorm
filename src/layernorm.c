#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <allocator.h>
#include "../include/layernorm.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "liblayernorm needs an int of 32 bits: it counts the features and the rows");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "liblayernorm needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
struct layer_norm *layer_norm_create(int features) {
  // Validate the dimension: a LayerNorm normalizes positive-size vectors.
  if (features <= 0) {
    return NULL;
  }

  // Allocate the LayerNorm object.
  struct layer_norm *layer_norm = allocator_allocate(1, sizeof(*layer_norm));
  if (layer_norm == NULL) {
    return NULL;
  }

  // Allocate the gain and the shift. The allocator refuses a size that no size_t
  // can hold.
  size_t parameter_count = (size_t)features;
  layer_norm->gain = allocator_allocate(parameter_count, sizeof(double));
  layer_norm->shift = allocator_allocate(parameter_count, sizeof(double));
  if (layer_norm->gain == NULL || layer_norm->shift == NULL) {
    layer_norm_destroy(layer_norm);
    return NULL;
  }

  // Init LayerNorm object properties: the dimension, and the start of Ba, Kiros
  // and Hinton, section 6: the gains at 1 and the shifts at 0.
  layer_norm->features = features;
  for (int i = 0; i < features; i++) {
    layer_norm->gain[i] = 1.0;
    layer_norm->shift[i] = 0.0;
  }

  // The LayerNorm is ready.
  return layer_norm;
}

/** {@inheritdoc} */
void layer_norm_destroy(struct layer_norm *layer_norm) {
  // Nothing to free for a NULL pointer.
  if (layer_norm == NULL) {
    return;
  }

  // Free the children first, then the struct itself.
  allocator_free(layer_norm->gain);
  layer_norm->gain = NULL;
  allocator_free(layer_norm->shift);
  layer_norm->shift = NULL;
  allocator_free(layer_norm);
}

/**
 * Normalize one row, scale it by the gain and add the shift. The caller has
 * checked the pointers.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The row's input, one value per feature.
 * @param double *output
 *   The row's output, one value per feature.
 */
static void normalize_row(const struct layer_norm *layer_norm, const double *input, double *output) {
  // The mean of the input over its features. Ba, Kiros and Hinton, formula 16.
  double sum = 0.0;
  for (int i = 0; i < layer_norm->features; i++) {
    sum = sum + input[i];
  }
  double mean = sum / (double)layer_norm->features;

  // The biased (population) variance of the input over its features, formula 16
  // before its square root.
  double squared_sum = 0.0;
  for (int i = 0; i < layer_norm->features; i++) {
    double deviation = input[i] - mean;
    squared_sum = squared_sum + deviation * deviation;
  }
  double variance = squared_sum / (double)layer_norm->features;

  // The reciprocal standard deviation. The paper has no eps, which keeps the
  // divisor away from zero.
  double reciprocal_deviation = 1.0 / sqrt(variance + LAYER_NORM_EPSILON);

  // Normalize each feature, scale it by its gain and add its shift: formula 15.
  for (int i = 0; i < layer_norm->features; i++) {
    double deviation = input[i] - mean;
    double normalized = deviation * reciprocal_deviation;
    double scaled = layer_norm->gain[i] * normalized;
    output[i] = scaled + layer_norm->shift[i];
  }
}

/** {@inheritdoc} */
int layer_norm_forward(const struct layer_norm *layer_norm, const double *input, double *output) {
  // Validate the pointers.
  if (layer_norm == NULL || input == NULL || output == NULL) {
    return 1;
  }

  normalize_row(layer_norm, input, output);

  // The forward pass is done.
  return 0;
}

/**
 * Check whether the backward has a NULL pointer argument: the LayerNorm, the
 * input, the output gradient, the gain gradient, the shift gradient or the
 * input gradient.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm, or NULL.
 * @param const double *input
 *   The input vector, or NULL.
 * @param const double *d_output
 *   The output gradient, or NULL.
 * @param const double *d_gain
 *   The gain gradient out-parameter, or NULL.
 * @param const double *d_shift
 *   The shift gradient out-parameter, or NULL.
 * @param const double *d_input
 *   The input gradient out-parameter, or NULL.
 * @return int
 *   Returns 0 when every pointer is non-NULL, 1 when any is NULL.
 */
static int layer_norm_backward_has_null_pointer(const struct layer_norm *layer_norm, const double *input, const double *d_output, const double *d_gain, const double *d_shift, const double *d_input) {
  if (layer_norm == NULL || input == NULL || d_output == NULL || d_gain == NULL || d_shift == NULL || d_input == NULL) {
    return 1;
  }
  return 0;
}

/**
 * Compute the gradients of one row. The caller has checked the pointers.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The row's input, one value per feature.
 * @param const double *d_output
 *   The row's output gradient.
 * @param double *d_gain
 *   The gain gradient of this row.
 * @param double *d_shift
 *   The shift gradient of this row.
 * @param double *d_input
 *   The row's input gradient.
 */
static void compute_row_gradients(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input) {
  // Recompute the mean and the reciprocal standard deviation from the input,
  // so the backward carries no state of the forward.
  double sum = 0.0;
  for (int i = 0; i < layer_norm->features; i++) {
    sum = sum + input[i];
  }
  double mean = sum / (double)layer_norm->features;

  double squared_sum = 0.0;
  for (int i = 0; i < layer_norm->features; i++) {
    double deviation = input[i] - mean;
    squared_sum = squared_sum + deviation * deviation;
  }
  double variance = squared_sum / (double)layer_norm->features;
  double reciprocal_deviation = 1.0 / sqrt(variance + LAYER_NORM_EPSILON);

  // The parameter gradients, and the two means the input gradient needs: the
  // mean of dx_hat = d_output * gain, and the mean of dx_hat over the
  // normalized input x_hat.
  double dx_hat_sum = 0.0;
  double dx_hat_x_hat_sum = 0.0;
  for (int i = 0; i < layer_norm->features; i++) {
    double deviation = input[i] - mean;
    double x_hat = deviation * reciprocal_deviation;
    double dx_hat = d_output[i] * layer_norm->gain[i];

    // d_shift is d_output, and d_gain is d_output over x_hat.
    d_shift[i] = d_output[i];
    d_gain[i] = d_output[i] * x_hat;

    dx_hat_sum = dx_hat_sum + dx_hat;
    dx_hat_x_hat_sum = dx_hat_x_hat_sum + dx_hat * x_hat;
  }
  double mean_dx_hat = dx_hat_sum / (double)layer_norm->features;
  double mean_dx_hat_x_hat = dx_hat_x_hat_sum / (double)layer_norm->features;

  // The input gradient: the chain rule through the normalization, which
  // couples every feature to every other through the mean and the variance.
  for (int i = 0; i < layer_norm->features; i++) {
    double deviation = input[i] - mean;
    double x_hat = deviation * reciprocal_deviation;
    double dx_hat = d_output[i] * layer_norm->gain[i];
    double centered = dx_hat - mean_dx_hat;
    double correction = x_hat * mean_dx_hat_x_hat;
    double remainder = centered - correction;
    d_input[i] = reciprocal_deviation * remainder;
  }
}

/** {@inheritdoc} */
int layer_norm_backward(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input) {
  // Validate the pointers.
  if (layer_norm_backward_has_null_pointer(layer_norm, input, d_output, d_gain, d_shift, d_input)) {
    return 1;
  }

  compute_row_gradients(layer_norm, input, d_output, d_gain, d_shift, d_input);

  // The backward pass is done.
  return 0;
}

/** {@inheritdoc} */
int layer_norm_forward_rows(const struct layer_norm *layer_norm, const double *input, double *output, int rows) {
  // Validate the pointers and the block's size.
  if (layer_norm == NULL || input == NULL || output == NULL) {
    return 1;
  }
  if (rows <= 0) {
    return 1;
  }

  // One row at a time: the LayerNorm normalizes one row's features.
  for (int t = 0; t < rows; t++) {
    size_t row_offset = (size_t)t * (size_t)layer_norm->features;
    normalize_row(layer_norm, &input[row_offset], &output[row_offset]);
  }

  // The forward pass is done.
  return 0;
}

/**
 * Check whether the rows backward has a NULL pointer argument: the
 * LayerNorm, the block's input, the block's output gradient, the gain
 * gradient, the shift gradient, the input gradient, the gain scratch or the
 * shift scratch.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm, or NULL.
 * @param const double *input
 *   The block's input, or NULL.
 * @param const double *d_output
 *   The block's output gradient, or NULL.
 * @param const double *d_gain
 *   The gain gradient out-parameter, or NULL.
 * @param const double *d_shift
 *   The shift gradient out-parameter, or NULL.
 * @param const double *d_input
 *   The input gradient out-parameter, or NULL.
 * @param const double *d_gain_scratch
 *   The gain scratch buffer, or NULL.
 * @param const double *d_shift_scratch
 *   The shift scratch buffer, or NULL.
 * @return int
 *   Returns 0 when every pointer is non-NULL, 1 when any is NULL.
 */
static int layer_norm_backward_rows_has_null_pointer(const struct layer_norm *layer_norm, const double *input, const double *d_output, const double *d_gain, const double *d_shift, const double *d_input, const double *d_gain_scratch, const double *d_shift_scratch) {
  if (layer_norm == NULL || input == NULL || d_output == NULL || d_gain == NULL || d_shift == NULL || d_input == NULL || d_gain_scratch == NULL || d_shift_scratch == NULL) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
int layer_norm_backward_rows(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input, double *d_gain_scratch, double *d_shift_scratch, int rows) {
  // Validate the pointers and the block's size.
  if (layer_norm_backward_rows_has_null_pointer(layer_norm, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch)) {
    return 1;
  }
  if (rows <= 0) {
    return 1;
  }

  // The block's parameter gradients start at zero: the caller's buffers are
  // overwritten, and every row adds its gradient to them.
  for (int i = 0; i < layer_norm->features; i++) {
    d_gain[i] = 0.0;
    d_shift[i] = 0.0;
  }

  // One row at a time: its gradients go into the scratch, and from there into
  // the block's sums. The input gradient needs no sum: the normalization couples
  // a row's features, never two rows.
  for (int t = 0; t < rows; t++) {
    size_t row_offset = (size_t)t * (size_t)layer_norm->features;
    compute_row_gradients(layer_norm, &input[row_offset], &d_output[row_offset], d_gain_scratch, d_shift_scratch, &d_input[row_offset]);
    for (int i = 0; i < layer_norm->features; i++) {
      d_gain[i] = d_gain[i] + d_gain_scratch[i];
      d_shift[i] = d_shift[i] + d_shift_scratch[i];
    }
  }

  // The backward pass is done.
  return 0;
}

/** {@inheritdoc} */
double *layer_norm_gain(struct layer_norm *layer_norm) {
  // Return the storage only for a real LayerNorm.
  if (layer_norm == NULL) {
    return NULL;
  }
  return layer_norm->gain;
}

/** {@inheritdoc} */
double *layer_norm_shift(struct layer_norm *layer_norm) {
  // Return the storage only for a real LayerNorm.
  if (layer_norm == NULL) {
    return NULL;
  }
  return layer_norm->shift;
}
