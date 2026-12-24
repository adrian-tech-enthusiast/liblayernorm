/**
 * @file layernorm.h
 * @brief Layer normalization of neural networks: the forward and the backward
 * pass, over one row of values or over many.
 *
 * The forward pass is formulas 15 and 16 of Ba, Kiros and Hinton, with a small
 * number added under the square root. A transformer uses it as section 3.1 of
 * Vaswani et al. says.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, J. L., Kiros, J. R. and Hinton, G. E. (2016). Layer Normalization.
 * @see https://arxiv.org/abs/1706.03762
 *   Vaswani, A. et al. (2017). Attention Is All You Need.
 */

#ifndef LAYERNORM_H
#define LAYERNORM_H

/**
 * LayerNorm structure definition.
 *
 * A LayerNorm normalizes the features of one vector and applies a learned
 * gain and shift:
 *
 * Formula: y_i = gain_i * (x_i - mean) / sqrt(variance + eps) + shift_i
 *
 * where mean and variance are the mean and the biased (population) variance of
 * the input over its features, variance = (1/N) * sum_i (x_i - mean)^2, and eps
 * is the variance epsilon named LAYER_NORM_EPSILON (1e-5), which keeps the
 * divisor away from zero. The gain starts at 1 and the shift at 0.
 *
 * These are formulas 15 and 16 of Ba, Kiros and Hinton, where the gain is alpha
 * and the shift is the bias beta. The paper adds nothing to the variance. The
 * start at 1 and 0 is the default of its section 6.
 *
 * The layer owns its gain and shift; layer_norm_destroy releases both. A
 * program reads and writes the parameter values through the layer_norm_gain
 * and layer_norm_shift accessors, never through the fields below, so the
 * storage can change without breaking it.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formulas 15 and 16, and section 6.
 */
struct layer_norm {

  /**
   * The number of features the normalization spans.
   *
   * @var int features.
   */
  int features;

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
 * The variance epsilon of the LayerNorm, named here and used by the forward
 * pass.
 *
 * It keeps the divisor sqrt(variance + eps) away from zero; 1e-5 is the value the
 * common implementations use by default.
 */
#define LAYER_NORM_EPSILON 1e-5

/**
 * Create a new LayerNorm over the given number of features.
 *
 * The gain starts at 1 and the shift at 0, the default of section 6 of Ba, Kiros
 * and Hinton.
 *
 * @param int features
 *   The number of features normalized together.
 *
 * @return struct layer_norm*
 *   The new LayerNorm, which layer_norm_destroy() frees. NULL for fewer than one
 *   feature, or when the memory is missing.
 */
struct layer_norm *layer_norm_create(int features);

/**
 * Free the memory associated to a LayerNorm.
 *
 * NULL-safe: destroying a NULL pointer does nothing.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm to free; NULL is allowed.
 */
void layer_norm_destroy(struct layer_norm *layer_norm);

/**
 * Forward pass: y = gain * (x - mean) / sqrt(variance + eps) + shift.
 *
 * Formula: mean = (1/N) * sum_i x_i
 * Formula: variance = (1/N) * sum_i (x_i - mean)^2
 * Formula: reciprocal_deviation = 1 / sqrt(variance + eps)
 * Formula: y_i = gain_i * (x_i - mean) * reciprocal_deviation + shift_i
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input vector, features values.
 * @param double *output
 *   The output buffer, features values; overwritten.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument).
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formulas 15 and 16.
 */
int layer_norm_forward(const struct layer_norm *layer_norm, const double *input, double *output);

/**
 * Backward pass: the gradients of the LayerNorm.
 *
 * Given the gradient of the loss L with respect to the output, d_output,
 * this call's gradient contributions are. With x_hat_i = (x_i - mean) * reciprocal_deviation
 * the normalized input, d_gain_i and d_shift_i the parameter gradients, and
 * the two means over the features:
 *
 * Formula: d_shift_i = d_output_i
 * Formula: d_gain_i = d_output_i * x_hat_i
 * Formula: d_input_i = reciprocal_deviation * (d_output_i * gain_i - mean_d - x_hat_i * mean_dx)
 *   where d_output_i * gain_i is dx_hat_i, mean_d = (1/N) * sum_i dx_hat_i
 *   and mean_dx = (1/N) * sum_i dx_hat_i * x_hat_i.
 *
 * The paper doesn't write these down. They follow from the forward pass by the
 * chain rule.
 *
 * The backward is stateless: it recomputes mean and reciprocal_deviation from the input it
 * is given, so it works after any forward. The gradients are written into
 * the caller-provided buffers; the caller accumulates them across calls.
 * The buffers hold features values each, and input holds the same input
 * vector the forward pass used.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input vector of the forward pass, features values.
 * @param const double *d_output
 *   The gradient of the loss with respect to the output, features values.
 * @param double *d_gain
 *   The gradient buffer for the gain, features values; overwritten.
 * @param double *d_shift
 *   The gradient buffer for the shift, features values; overwritten.
 * @param double *d_input
 *   The gradient buffer for the input, features values; overwritten.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument).
 *
 * @see layer_norm_forward
 */
int layer_norm_backward(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input);

/**
 * Forward pass over a block of rows: the LayerNorm applied to every row.
 *
 * The block holds rows rows; each row of the input matrix goes through the
 * LayerNorm like layer_norm_forward: the normalization couples one row's
 * features, never two rows. The pass runs layer_norm_forward on each of the
 * rows rows, in order.
 *
 * The input matrix is rows x features and the output matrix is
 * rows x features, both row-major, the layer's dimensions.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input matrix of the block, rows x features, row-major.
 * @param double *output
 *   The output buffer, rows x features, row-major; overwritten.
 * @param int rows
 *   The number of rows of the block; must be at least one.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument, or fewer than one
 *   row).
 *
 * @see layer_norm_forward
 */
int layer_norm_forward_rows(const struct layer_norm *layer_norm, const double *input, double *output, int rows);

/**
 * Backward pass over a block of rows: the gradients of the LayerNorm applied
 * to every row, like layer_norm_backward summed over the rows.
 *
 * The parameter gradients are the sums over the rows of the per-row
 * parameter gradients; the input gradient is per row, because the
 * normalization couples one row's features, never two.
 *
 * The function zeroes d_gain and d_shift first, then adds every row's
 * gradients to them; the caller provides the two scratch buffers, one row's
 * gradients each, and need not initialize them. The input matrix is
 * rows x features and row-major; d_output, d_input and the scratch buffers
 * match those dimensions, the parameter buffers hold features values.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input matrix of the block's forward pass, rows x features,
 *   row-major.
 * @param const double *d_output
 *   The gradient of the loss with respect to the block's output, rows x
 *   features, row-major.
 * @param double *d_gain
 *   The gradient buffer for the gain, features values, the sum over the
 *   rows; overwritten.
 * @param double *d_shift
 *   The gradient buffer for the shift, features values, the sum over the
 *   rows; overwritten.
 * @param double *d_input
 *   The gradient buffer for the input, rows x features; overwritten.
 * @param double *d_gain_scratch
 *   The scratch for one row's gain gradient, features values.
 * @param double *d_shift_scratch
 *   The scratch for one row's shift gradient, features values.
 * @param int rows
 *   The number of rows of the block; must be at least one.
 *
 * @return int
 *   Returns 0 on success, 1 on error (a NULL argument, or fewer than one
 *   row).
 *
 * @see layer_norm_backward
 */
int layer_norm_backward_rows(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input, double *d_gain_scratch, double *d_shift_scratch, int rows);

/**
 * Accessor to the LayerNorm's gain.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return double*
 *   The pointer to the features gain values; otherwise NULL.
 */
double *layer_norm_gain(struct layer_norm *layer_norm);

/**
 * Accessor to the LayerNorm's shift.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return double*
 *   The pointer to the features shift values; otherwise NULL.
 */
double *layer_norm_shift(struct layer_norm *layer_norm);

#endif // LAYERNORM_H
