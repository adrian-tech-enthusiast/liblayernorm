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
 * @brief Layer normalization of neural networks: the forward pass, and the gradients for training.
 *
 * A program creates a LayerNorm, and lets rows of numbers go through it: forward for the output,
 * and backward for the gradients:
 *
 *   struct layer_norm *norm = NULL;
 *   enum layer_norm_status status = layer_norm_create(3, &norm);
 *   ...
 *   struct layer_norm_forward_pass forward = {.input = input, .output = output, .row_count = 4};
 *   status = layer_norm_forward(norm, &forward);
 *   ...
 *   struct layer_norm_backward_pass backward = {
 *     .input = input,
 *     .d_output = d_output,
 *     .d_input = d_input,
 *     .row_count = 4,
 *   };
 *   status = layer_norm_backward(norm, &backward);
 *   ...
 *   layer_norm_destroy(&norm);
 *
 * The LayerNorm has the gradient of its gain and of its shift itself. layer_norm_list_parameters()
 * lists the parameters with their gradients, and an optimizer changes the ones by the others.
 *
 * The forward pass is formulas 15 and 16 of Ba, Kiros and Hinton, with a small number added under
 * the square root. A transformer uses it as section 3.1 of Vaswani et al. says. The mean and the
 * variance are calculated with the corrected two-pass algorithm of Chan, Golub and LeVeque: so a
 * row whose values are far from 0 and close to each other keeps its digits.
 *
 * A row whose variance is no finite number gives NaN: for each number of its output, and for the
 * gradients of its input and of the gain. The status is LAYER_NORM_OK. It happens when a value of
 * the row is NaN or infinite, or so large that a sum on the way is above DBL_MAX. That never
 * happens to values between -1e149 and 1e149. The other rows of the call keep their right output,
 * but the gradient of the gain is a sum over all rows. A program that has to notice it looks at the
 * results.
 *
 * Several threads can send rows forward through one LayerNorm at the same time, each with its own
 * arrays. Every function that takes a LayerNorm without const changes it: one thread at a time
 * then, and no other one that uses it. Two threads that train need two of them.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, J. L., Kiros, J. R. and Hinton, G. E. (2016). Layer Normalization.
 * @see https://arxiv.org/abs/1706.03762
 *   Vaswani, A. et al. (2017). Attention Is All You Need.
 * @see https://doi.org/10.1080/00031305.1983.10483115
 *   Chan, T. F., Golub, G. H. and LeVeque, R. J. (1983). Algorithms for Computing the Sample
 *   Variance: Analysis and Recommendations. The American Statistician, 37(3), 242-247.
 */

#ifndef LAYERNORM_H
#define LAYERNORM_H

#include <stddef.h>
#include <parameter.h>
#include "layernorm_status_codes.h"

/**
 * A LayerNorm.
 *
 * It normalizes the numbers of a row, and applies a learned gain and shift:
 *
 * Formula: y[i] = gain[i] * (x[i] - mean) / sqrt(variance + epsilon) + shift[i]
 *
 * mean and variance are those of the row, with variance = (1/n) * sum_i (x[i] - mean)^2 for its n
 * numbers, and epsilon is LAYER_NORM_EPSILON.
 *
 * These are formulas 15 and 16 of Ba, Kiros and Hinton, where the gain is alpha and the shift is
 * the bias beta. The paper adds nothing to the variance.
 *
 * The LayerNorm owns its gain, its shift and the gradient of both. layer_norm_destroy() frees them.
 */
struct layer_norm;

/**
 * What is added to the variance, 1e-5 as in PyTorch.
 *
 * It keeps the divisor sqrt(variance + epsilon) away from 0. The value is compiled into the
 * library: a program that defines another one changes nothing.
 *
 * A row of equal numbers is normalized to 0, so its output is the shift. That holds for up to 90
 * million features, and for numbers between -1e149 and 1e149. In a longer row the rounding can
 * leave a rest: 500,000,003 times 1e12 + 0.1 give -0.012 before the gain.
 */
#define LAYER_NORM_EPSILON 1e-5

/**
 * Create a LayerNorm. Its gain is 1 and its shift is 0, the default of section 6 of Ba, Kiros and
 * Hinton. The gradient is 0.
 *
 * @param size_t features
 *   How many numbers a row has, at least 1. They are normalized together.
 * @param struct layer_norm **layer_norm_out
 *   Receives the LayerNorm, which layer_norm_destroy() frees, or NULL after a refusal.
 *
 * @return enum layer_norm_status
 *   LAYER_NORM_OK, or why there is none: LAYER_NORM_BAD_ARGUMENT for a NULL pointer and for 0
 *   features, LAYER_NORM_TOO_LARGE, or LAYER_NORM_NO_MEMORY.
 */
enum layer_norm_status layer_norm_create(size_t features, struct layer_norm **layer_norm_out);

/**
 * Free a LayerNorm, and set the pointer of the program to NULL.
 *
 * @param struct layer_norm **layer_norm
 *   The address of the pointer. NULL is no mistake, and neither is a pointer that is NULL.
 */
void layer_norm_destroy(struct layer_norm **layer_norm);

/**
 * Set a LayerNorm back to what layer_norm_create() gave: its gain is 1, and its shift and the
 * gradient are 0. A program that begins its training again calls it.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return enum layer_norm_status
 *   LAYER_NORM_OK, or LAYER_NORM_BAD_ARGUMENT for none.
 */
enum layer_norm_status layer_norm_reset(struct layer_norm *layer_norm);

/**
 * The arrays of a forward pass, each of them row after row.
 */
struct layer_norm_forward_pass {

  /**
   * The input: row_count rows with as many numbers as the LayerNorm has features.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * Receives the output, as many numbers as the input. It shares no memory with the input, also not
   * the whole array: the backward pass needs the input again.
   *
   * @var double *output.
   */
  double *output;

  /**
   * How many rows there are, at least 1.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Send rows forward: normalize each one for itself, multiply it by the gain and add the shift.
 *
 * Formula: mean = (1/n) * sum_i x[i]
 * Formula: variance = (1/n) * sum_i (x[i] - mean)^2
 * Formula: y[i] = gain[i] * (x[i] - mean) / sqrt(variance + epsilon) + shift[i]
 *
 * A row gives the same bits alone and beside others.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_forward_pass *pass
 *   The arrays.
 *
 * @return enum layer_norm_status
 *   LAYER_NORM_OK, LAYER_NORM_BAD_ARGUMENT, or LAYER_NORM_TOO_LARGE for a number of rows.
 *
 * @see https://arxiv.org/abs/1607.06450
 *   Ba, Kiros and Hinton, 2016, formulas 15 and 16.
 */
enum layer_norm_status layer_norm_forward(const struct layer_norm *layer_norm, const struct layer_norm_forward_pass *pass);

/**
 * The arrays of a backward pass, each of them row after row.
 */
struct layer_norm_backward_pass {

  /**
   * The input that the forward pass had.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * The gradient of the loss with respect to the output, as many numbers as the input.
   *
   * @var const double *d_output.
   */
  const double *d_output;

  /**
   * Receives the gradient of the loss with respect to the input, as many numbers as the input. NULL
   * skips it, for a LayerNorm that has nothing before it.
   *
   * @var double *d_input.
   */
  double *d_input;

  /**
   * How many rows there are, at least 1.
   *
   * @var size_t row_count.
   */
  size_t row_count;
};

/**
 * Send the gradient of the loss back through the LayerNorm, for the rows of a forward pass.
 *
 * With the normalized input h[i] = (x[i] - mean) / sqrt(variance + epsilon), and its gradient
 * d_h[i] = d_output[i] * gain[i], each row t gives:
 *
 * Formula: d_gain[i] = sum_t d_output[t][i] * h[t][i]
 * Formula: d_shift[i] = sum_t d_output[t][i]
 * Formula: d_input[i] = (d_h[i] - mean(d_h) - h[i] * mean(d_h * h)) / sqrt(variance + epsilon)
 *
 * The paper doesn't write these down. They follow from the forward pass by the chain rule.
 *
 * The LayerNorm keeps the gradient of its gain and of its shift. They are sums over the rows of
 * this call: what was there before is lost, so nobody has to set it to 0. Each sum begins at 0.0,
 * so where d_output is -0.0, the gradient of the shift is 0.0. layer_norm_list_parameters() gives
 * the way to them.
 *
 * The pass finds the mean and the variance again, so it needs the input of the forward pass, and
 * nothing else from it.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm, which receives the gradient of its parameters.
 * @param const struct layer_norm_backward_pass *pass
 *   The arrays.
 *
 * @return enum layer_norm_status
 *   LAYER_NORM_OK, LAYER_NORM_BAD_ARGUMENT, or LAYER_NORM_TOO_LARGE for a number of rows. After a
 *   refusal, the gradient of the LayerNorm is as it was.
 *
 * @see layer_norm_forward()
 */
enum layer_norm_status layer_norm_backward(struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass);

/**
 * List the parameters of a LayerNorm, each with its gradient: "gain" and "shift". None of them
 * takes the weight decay.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm. It isn't const, because whoever has the list can change its values.
 * @param struct parameter_block *blocks_out
 *   Receives the two blocks. NULL, with the room 0, asks only how many there are.
 * @param size_t room
 *   How many blocks the array has room for.
 *
 * @return size_t
 *   How many blocks the list has: 2. It is 0, and the array stays as it is, without a LayerNorm and
 *   for an array that is too small.
 */
size_t layer_norm_list_parameters(struct layer_norm *layer_norm, struct parameter_block *blocks_out, size_t room);

/**
 * Give the number of features.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return size_t
 *   How many numbers a row has. 0 without a LayerNorm.
 */
size_t layer_norm_features(const struct layer_norm *layer_norm);

/**
 * Give the gain, to read it. layer_norm_list_parameters() gives the way to change it, as the block
 * "gain".
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return const double*
 *   The gain, one number for each feature. It belongs to the LayerNorm. NULL without a LayerNorm.
 */
const double* layer_norm_gain(const struct layer_norm *layer_norm);

/**
 * Give the shift, to read it. layer_norm_list_parameters() gives the way to change it, as the block
 * "shift".
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return const double*
 *   The shift, one number for each feature. It belongs to the LayerNorm. NULL without a LayerNorm.
 */
const double* layer_norm_shift(const struct layer_norm *layer_norm);

#endif // LAYERNORM_H
