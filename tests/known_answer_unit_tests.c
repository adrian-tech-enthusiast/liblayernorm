/**
 * @file known_answer_unit_tests.c
 * @brief The tests of both passes with numbers that were calculated by hand.
 *
 * With r = 1 / sqrt(variance + LAYER_NORM_EPSILON), and e_i = d_output_i * gain_i:
 *
 * Formula: output_i  = gain_i * deviation_i * r + shift_i
 * Formula: d_input_i = r * (e_i - mean(e)) - r^3 * deviation_i * mean(e * deviation)
 * Formula: d_gain_i  = sum over the rows of d_output_i * deviation_i * r
 * Formula: d_shift_i = sum over the rows of d_output_i
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm.h"
#include "known_answer_unit_tests.h"
#include "test_layer_norms.h"

/**
 * How far a result may be from the one that was calculated by hand. The largest one is about
 * 550.
 */
#define TOLERANCE 1e-12

/**
 * The number of features and of rows.
 */
#define FEATURES 4
#define ROWS 3

/**
 * What stands in the place of a result before the pass: no gradient of the gain or the shift is
 * so large, so a pass that adds to it is seen.
 */
#define OLD_VALUE 99.0

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 80

/**
 * The gain and the shift.
 */
static const double gain[FEATURES] = {2.0, 1.0, 0.5, -1.0};
static const double shift[FEATURES] = {0.1, -0.1, 0.2, 3.0};

/**
 * The input, the gradient of the output, and what follows from them. The rows have the means
 * 2.5, 1 and 5. The values of the last one are equal, so its variance is 0.
 */
static const double input[ROWS * FEATURES] = {1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0, 5.0, 5.0, 5.0, 5.0};
static const double deviations[ROWS * FEATURES] = {-1.5, -0.5, 0.5, 1.5, 1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0};
static const double variances[ROWS] = {1.25, 1.0, 0.0};
static const double d_output[ROWS * FEATURES] = {0.5, 1.0, 4.0, -1.0, 1.0, 2.0, 0.0, 3.0, 1.0, 1.0, -2.0, 1.0};

/**
 * The gradient of the output times the gain, without its mean: the rows (1, 1, 2, 1),
 * (2, 2, 0, -3) and (2, 1, -1, -1) have the means 1.25, 0.25 and 0.25. And the mean of these
 * rows times the deviations.
 */
static const double centered_gradients[ROWS * FEATURES] = {-0.25, -0.25, 0.75, -0.25, 1.75, 1.75, -0.25, -3.25, 1.75, 0.75, -1.25, -1.25};
static const double mean_products[ROWS] = {0.125, -0.75, 0.0};

/**
 * The results of the rows.
 */
struct results {

  /**
   * The output.
   *
   * @var double output[ROWS * FEATURES].
   */
  double output[ROWS * FEATURES];

  /**
   * The gradient of the input.
   *
   * @var double d_input[ROWS * FEATURES].
   */
  double d_input[ROWS * FEATURES];

  /**
   * The gradient of the gain.
   *
   * @var double d_gain[FEATURES].
   */
  double d_gain[FEATURES];

  /**
   * The gradient of the shift.
   *
   * @var double d_shift[FEATURES].
   */
  double d_shift[FEATURES];
};

/**
 * Put the numbers into the formulas at the top of this file.
 *
 * @param size_t rows
 *   The number of rows.
 *
 * @return struct results
 *   The right results.
 */
static struct results expect_results(size_t rows) {
  struct results expected = {.output = {0.0}};
  for (size_t t = 0; t < rows; t++) {
    double r = 1.0 / sqrt(variances[t] + LAYER_NORM_EPSILON);
    for (size_t i = 0; i < FEATURES; i++) {
      size_t place = (t * FEATURES) + i;
      double normalized = deviations[place] * r;
      expected.output[place] = (gain[i] * normalized) + shift[i];
      expected.d_input[place] = r * (centered_gradients[place] - (r * normalized * mean_products[t]));
      expected.d_gain[i] = expected.d_gain[i] + (d_output[place] * normalized);
      expected.d_shift[i] = expected.d_shift[i] + d_output[place];
    }
  }
  return expected;
}

/**
 * Write OLD_VALUE to every place of the results.
 *
 * @param struct results *results
 *   The results.
 */
static void fill_results(struct results *results) {
  for (size_t i = 0; i < ROWS * FEATURES; i++) {
    results->output[i] = OLD_VALUE;
    results->d_input[i] = OLD_VALUE;
  }
  for (size_t i = 0; i < FEATURES; i++) {
    results->d_gain[i] = OLD_VALUE;
    results->d_shift[i] = OLD_VALUE;
  }
}

/**
 * Compare the results of some rows.
 *
 * @param size_t rows
 *   The number of rows.
 * @param const struct results *actual
 *   The results of both passes.
 *
 * @return int
 *   How many checks failed.
 */
static int compare_results(size_t rows, const struct results *actual) {
  struct results expected = expect_results(rows);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "the output, for a block of %zu", rows);  // The room is enough for each number.
  int failure_count = unit_test_array(name, actual->output, expected.output, rows * FEATURES, TOLERANCE);
  (void)snprintf(name, sizeof(name), "the gradient of the input, for a block of %zu", rows);  // The room is enough for each number.
  failure_count += unit_test_array(name, actual->d_input, expected.d_input, rows * FEATURES, TOLERANCE);
  (void)snprintf(name, sizeof(name), "the gradient of the gain, for a block of %zu", rows);  // The room is enough for each number.
  failure_count += unit_test_array(name, actual->d_gain, expected.d_gain, FEATURES, TOLERANCE);
  (void)snprintf(name, sizeof(name), "the gradient of the shift, for a block of %zu", rows);  // The room is enough for each number.
  return failure_count + unit_test_array(name, actual->d_shift, expected.d_shift, FEATURES, TOLERANCE);
}

/**
 * Check both passes. What stood in the places of the gradients before doesn't count.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param int rows
 *   The number of rows. One row goes to the functions for one row.
 *
 * @return int
 *   How many checks failed.
 */
static int check_passes(const struct layer_norm *layer_norm, int rows) {
  struct results actual;
  fill_results(&actual);
  const struct layer_norm_backward_pass pass = {.input = input, .d_output = d_output, .d_input = actual.d_input, .d_gain = actual.d_gain, .d_shift = actual.d_shift};
  int forward_status = (rows == 1) ? layer_norm_forward(layer_norm, input, actual.output) : layer_norm_forward_rows(layer_norm, input, actual.output, rows);
  int backward_status = (rows == 1) ? layer_norm_backward(layer_norm, &pass) : layer_norm_backward_rows(layer_norm, &pass, rows);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "take a block of %d", rows);  // The room is enough for each number.
  int failure_count = unit_test_report("both passes", forward_status == 0 && backward_status == 0, name);
  return failure_count + compare_results((size_t)rows, &actual);
}

/**
 * Check the smallest LayerNorm: its only value is its own mean, so the output is the shift.
 *
 * @return int
 *   How many checks failed.
 */
static int check_smallest_layer_norm(void) {
  static const double one_gain = 2.0;
  static const double one_shift = 3.0;
  struct layer_norm *layer_norm = create_test_layer_norm(1, &one_gain, &one_shift);
  if (layer_norm == NULL) {
    return 1;
  }
  static const double one_input = 5.0;
  double one_output = 0.0;
  int status = layer_norm_forward(layer_norm, &one_input, &one_output);
  layer_norm_destroy(layer_norm);
  int failure_count = unit_test_report("layer_norm_forward()", status == 0, "takes a row of one value");
  return failure_count + unit_test_value("the output of a row of one value", one_output, 3.0, 0.0);
}

/** {@inheritdoc} */
int run_known_answer_unit_tests(void) {
  struct layer_norm *layer_norm = create_test_layer_norm(FEATURES, gain, shift);
  if (layer_norm == NULL) {
    return EXIT_FAILURE;
  }
  int failure_count = check_passes(layer_norm, 1);
  failure_count += check_passes(layer_norm, 2);
  failure_count += check_passes(layer_norm, ROWS);
  layer_norm_destroy(layer_norm);
  failure_count += check_smallest_layer_norm();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
