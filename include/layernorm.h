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
 * @file layernorm.h
 * @brief Layer normalization of neural networks: the forward and the backward
 * pass, over one row of values or over many.
 *
 * A program creates a LayerNorm, and lets rows of values go through it: forward for the output, and
 * backward for the gradients. It changes the gain and the shift by them itself.
 *
 * The forward pass is formulas 15 and 16 of Ba, Kiros and Hinton, with a small
 * number added under the square root. A transformer uses it as section 3.1 of
 * Vaswani et al. says. The mean and the variance are calculated with the
 * corrected two-pass algorithm of Chan, Golub and LeVeque, so a row whose values
 * are far from 0 and close to each other keeps its digits.
 *
 * A function that returns a status gives 0 when it did its work, and 1 when it refuses the
 * call: a pointer is NULL where one is needed, a number of rows is below 1 or so large that a
 * size_t can't hold the size of an array, or an array that the call writes shares memory with
 * another array of the call or with the LayerNorm. It writes nothing then. One case is allowed:
 * the output of the forward pass can be the array of the input itself.
 *
 * Several threads can use one LayerNorm at the same time, each with its own arrays, as long as
 * nobody writes a gain or a shift: the passes only read the LayerNorm.
 *
 * A row whose variance is no finite number gives NaN: for each value of its output, and for the
 * gradients of its input and of the gain. The status is 0. It happens when a value of the row is
 * NaN or infinite, or so large that a sum on the way is above DBL_MAX. That never happens to
 * values between -1e149 and 1e149. The other rows of the call keep their right output, but the
 * gradient of the gain is a sum over all rows. A program that has to notice it looks at the
 * results.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, J. L., Kiros, J. R. and Hinton, G. E. (2016). Layer Normalization.
 * @see https://arxiv.org/abs/1706.03762
 *   Vaswani, A. et al. (2017). Attention Is All You Need.
 * @see https://doi.org/10.1080/00031305.1983.10483115
 *   Chan, T. F., Golub, G. H. and LeVeque, R. J. (1983). Algorithms for Computing
 *   the Sample Variance: Analysis and Recommendations. The American Statistician,
 *   37(3), 242-247.
 */

#ifndef LAYERNORM_H
#define LAYERNORM_H

/**
 * A LayerNorm.
 *
 * It normalizes the features of one row, and applies a learned gain and shift:
 *
 * Formula: y_i = gain_i * (x_i - mean) / sqrt(variance + eps) + shift_i
 *
 * where mean and variance are the mean and the biased (population) variance of
 * the row over its features, variance = (1/N) * sum_i (x_i - mean)^2, and eps
 * is LAYER_NORM_EPSILON.
 *
 * These are formulas 15 and 16 of Ba, Kiros and Hinton, where the gain is alpha
 * and the shift is the bias beta. The paper adds nothing to the variance.
 *
 * The LayerNorm owns its gain and its shift, and layer_norm_destroy() frees both.
 * layer_norm_gain() and layer_norm_shift() give the way to their values, and
 * layer_norm_features() their number. What else a LayerNorm holds is the library's own.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formulas 15 and 16.
 */
struct layer_norm;

/**
 * What is added to the variance, 1e-5 as in PyTorch.
 *
 * It keeps the divisor sqrt(variance + eps) away from zero. The value is compiled into the
 * library: a program that defines another one changes nothing.
 *
 * The normalized values of a row of equal values are 0, so its output is the shift. That holds
 * for up to 90 million features, and for values between -1e149 and 1e149. In a longer row the
 * rounding can leave a rest: 500,000,003 times 1e12 + 0.1 give -0.012 before the gain.
 */
#define LAYER_NORM_EPSILON 1e-5

/**
 * Create a new LayerNorm over the given number of features.
 *
 * The gain starts at 1 and the shift at 0, the default of section 6 of Ba, Kiros
 * and Hinton.
 *
 * @param int features
 *   The number of features in a row, which are normalized together.
 *
 * @return struct layer_norm*
 *   The new LayerNorm, which layer_norm_destroy() frees. NULL for fewer than one
 *   feature, or when the memory is missing.
 */
struct layer_norm* layer_norm_create(int features);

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
 * Give the number of features in a row.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return int
 *   The number of features; 0 without a LayerNorm.
 */
int layer_norm_features(const struct layer_norm *layer_norm);

/**
 * Give the way to the gain, to read it and to change it.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm. It may be const: the values belong to it, and can be changed all the same.
 *
 * @return double*
 *   The gain, one value per feature. It belongs to the LayerNorm. NULL without a LayerNorm.
 */
double* layer_norm_gain(const struct layer_norm *layer_norm);

/**
 * Give the way to the shift, to read it and to change it.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm. It may be const, as for layer_norm_gain().
 *
 * @return double*
 *   The shift, one value per feature. It belongs to the LayerNorm. NULL without a LayerNorm.
 */
double* layer_norm_shift(const struct layer_norm *layer_norm);

/**
 * Do the forward pass for one row: normalize it, scale it by the gain and add the shift.
 *
 * Formula: mean = (1/N) * sum_i x_i
 * Formula: variance = (1/N) * sum_i (x_i - mean)^2
 * Formula: y_i = gain_i * (x_i - mean) / sqrt(variance + eps) + shift_i
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input, one value per feature.
 * @param double *output
 *   The place for the output, one value per feature. The input's own array is allowed. The
 *   input is gone then, and layer_norm_backward() needs it: a program that trains uses two
 *   arrays.
 *
 * @return int
 *   0 on success; 1 when the call is refused.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formulas 15 and 16.
 */
int layer_norm_forward(const struct layer_norm *layer_norm, const double *input, double *output);

/**
 * Do the forward pass for many rows. Each one is normalized for itself, and gives the same
 * bits as with layer_norm_forward().
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input, rows x features values, row-major.
 * @param double *output
 *   The place for the output, rows x features values, row-major. The input's own array is
 *   allowed, but not for a program that trains, as with layer_norm_forward().
 * @param int rows
 *   The number of rows, at least 1.
 *
 * @return int
 *   0 on success; 1 when the call is refused.
 *
 * @see layer_norm_forward()
 */
int layer_norm_forward_rows(const struct layer_norm *layer_norm, const double *input, double *output, int rows);

/**
 * The arrays of a backward pass: two that it reads, and three that it writes.
 *
 * A field that is left out is NULL. Only d_input may be: the pass then skips this gradient,
 * for a LayerNorm that has nothing before it.
 */
struct layer_norm_backward_pass {

  /**
   * The input of the forward pass, rows x features values, row-major.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * The gradient of the loss with respect to the output, rows x features values, row-major.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * The place for the gradient with respect to the input, rows x features values, row-major.
   * NULL when nobody needs it.
   *
   * @var double *d_input.
   */
  double *d_input;

  /**
   * The place for the gradient with respect to the gain, one value per feature: the sum over
   * the rows.
   *
   * @var double *d_gain.
   */
  double *d_gain;

  /**
   * The place for the gradient with respect to the shift, one value per feature: the sum over
   * the rows.
   *
   * @var double *d_shift.
   */
  double *d_shift;
};

/**
 * Do the backward pass for one row: calculate the gradients of the loss.
 *
 * With x_hat_i = (x_i - mean) / sqrt(variance + eps), the normalized input, and
 * dx_hat_i = d_output_i * gain_i, its gradient:
 *
 * Formula: d_shift_i = d_output_i
 * Formula: d_gain_i = d_output_i * x_hat_i
 * Formula: d_input_i = (dx_hat_i - mean(dx_hat) - x_hat_i * mean(dx_hat * x_hat)) / sqrt(variance +
 * eps)
 *
 * The paper doesn't write these down. They follow from the forward pass by the
 * chain rule.
 *
 * The pass finds the mean and the variance again, so it needs the input of the forward pass, and
 * nothing else from it. What the places for the gradients held before is lost: a program that
 * collects the gradients of several calls adds them up itself.
 *
 * The gradients of the gain and of the shift are sums that begin at 0.0, also for one row. So
 * where d_output is -0.0, the gradient of the shift is 0.0.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_backward_pass *pass
 *   The arrays, for one row.
 *
 * @return int
 *   0 on success; 1 when the call is refused.
 *
 * @see layer_norm_forward()
 */
int layer_norm_backward(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass);

/**
 * Do the backward pass for many rows.
 *
 * The gradients of the gain and of the shift are the sums over the rows. That of the input has
 * its own values for each row, because no row depends on another one.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_backward_pass *pass
 *   The arrays, for this number of rows.
 * @param int rows
 *   The number of rows, at least 1.
 *
 * @return int
 *   0 on success; 1 when the call is refused.
 *
 * @see layer_norm_backward()
 */
int layer_norm_backward_rows(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass, int rows);

#endif // LAYERNORM_H
