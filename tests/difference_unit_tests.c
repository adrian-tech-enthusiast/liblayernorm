/**
 * @file difference_unit_tests.c
 * @brief The tests that compare the gradients with finite differences.
 *
 * The loss is the sum of all outputs, each with a weight of its own, so the weights are its
 * gradient with respect to the outputs. When a number of the LayerNorm or of the input changes
 * a little, the change of the loss says what its gradient is.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm.h"
#include "difference_unit_tests.h"
#include "test_layer_norms.h"

/**
 * How far a gradient may be from the finite difference.
 */
#define TOLERANCE 1e-6

/**
 * How far a number is moved to each side: so little that the loss is nearly a line there, and
 * so much that the rounding of the loss is far below the tolerance.
 */
#define STEP 1e-6

/**
 * The number of features, and the most rows.
 */
#define FEATURES 4
#define MOST_ROWS 3

/**
 * The weights of the outputs in the loss.
 */
static const double loss_weights[MOST_ROWS * FEATURES] = {1.0, -2.0, 0.5, 1.5, 2.0, 1.0, -1.0, 0.25, -0.5, 3.0, 1.0, -1.5};

/**
 * A LayerNorm, and the input of some rows.
 */
struct loss_case {

  /**
   * The LayerNorm.
   *
   * @var struct layer_norm *layer_norm.
   */
  struct layer_norm *layer_norm;

  /**
   * The input.
   *
   * @var double input[MOST_ROWS * FEATURES].
   */
  double input[MOST_ROWS * FEATURES];

  /**
   * The number of rows.
   *
   * @var int rows.
   */
  int rows;
};

/**
 * Calculate the loss.
 *
 * @param const struct loss_case *test
 *   The LayerNorm and the input.
 *
 * @return double
 *   The loss; NaN when the forward pass fails, so that each check with it fails too.
 */
static double calculate_loss(const struct loss_case *test) {
  double output[MOST_ROWS * FEATURES];
  int status = layer_norm_forward_rows(test->layer_norm, test->input, output, test->rows);
  if (status != 0) {
    return NAN;
  }
  double loss = 0.0;
  for (int i = 0; i < test->rows * FEATURES; i++) {
    loss = loss + (loss_weights[i] * output[i]);
  }
  return loss;
}

/**
 * Compare a gradient with the finite differences.
 *
 * @param const struct loss_case *test
 *   The LayerNorm and the input.
 * @param double *values
 *   The numbers that the gradient is of: a part of the LayerNorm or of the input. Each one is
 *   moved and put back.
 * @param const double *gradient
 *   The gradient.
 * @param size_t count
 *   How many values there are.
 *
 * @return int
 *   How many are wrong.
 */
static int count_wrong_slopes(const struct loss_case *test, double *values, const double *gradient, size_t count) {
  int wrong_count = 0;
  for (size_t i = 0; i < count; i++) {
    double original = values[i];
    values[i] = original + STEP;
    double loss_above = calculate_loss(test);
    values[i] = original - STEP;
    double loss_below = calculate_loss(test);
    values[i] = original;
    double slope = (loss_above - loss_below) / (2.0 * STEP);
    double difference = fabs(gradient[i] - slope);
    // NaN is no small difference.
    wrong_count += (difference <= TOLERANCE) ? 0 : 1;
  }
  return wrong_count;
}

/**
 * Check the three gradients of some rows.
 *
 * @param struct loss_case *test
 *   The LayerNorm and the input. One row goes to layer_norm_backward().
 * @param const char *function_name
 *   The function.
 *
 * @return int
 *   How many checks failed.
 */
static int check_gradients(struct loss_case *test, const char *function_name) {
  double d_input[MOST_ROWS * FEATURES];
  double d_gain[FEATURES];
  double d_shift[FEATURES];
  const struct layer_norm_backward_pass pass = {.input = test->input, .d_output = loss_weights, .d_input = d_input, .d_gain = d_gain, .d_shift = d_shift};
  int status = (test->rows == 1) ? layer_norm_backward(test->layer_norm, &pass) : layer_norm_backward_rows(test->layer_norm, &pass, test->rows);
  if (status != 0) {
    return unit_test_report(function_name, 0, "takes the arrays");
  }
  double *gain = layer_norm_gain(test->layer_norm);
  double *shift = layer_norm_shift(test->layer_norm);
  int wrong_count = count_wrong_slopes(test, test->input, d_input, (size_t)test->rows * FEATURES);
  int failure_count = unit_test_report(function_name, wrong_count == 0, "gives the slope of the loss for each input");
  wrong_count = count_wrong_slopes(test, gain, d_gain, FEATURES);
  failure_count += unit_test_report(function_name, wrong_count == 0, "gives the slope of the loss for each gain");
  wrong_count = count_wrong_slopes(test, shift, d_shift, FEATURES);
  return failure_count + unit_test_report(function_name, wrong_count == 0, "gives the slope of the loss for each shift");
}

/** {@inheritdoc} */
int run_difference_unit_tests(void) {
  static const double gain[FEATURES] = {0.8, 1.2, 0.9, 1.1};
  static const double shift[FEATURES] = {0.3, -0.2, 0.1, 0.05};
  struct layer_norm *layer_norm = create_test_layer_norm(FEATURES, gain, shift);
  if (layer_norm == NULL) {
    return EXIT_FAILURE;
  }
  struct loss_case test = {.layer_norm = layer_norm, .input = {0.5, -1.5, 2.0, 0.25, 1.0, 0.5, -0.75, 0.3, -0.25, 0.1, 0.8, -1.2}, .rows = 1};
  int failure_count = check_gradients(&test, "layer_norm_backward()");
  test.rows = MOST_ROWS;
  failure_count += check_gradients(&test, "layer_norm_backward_rows()");
  layer_norm_destroy(layer_norm);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
