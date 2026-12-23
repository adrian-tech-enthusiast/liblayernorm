#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/layernorm.h"
#include "unit_test_callbacks.h"
#include "layernorm_unit_tests.h"

/**
 * The tolerances of the checks: the hand-computed known answers are compared
 * within a tiny tolerance, and the finite differences carry the step's error.
 */
#define LAYER_NORM_TEST_TOLERANCE_KNOWN 1e-13
#define LAYER_NORM_TEST_TOLERANCE_FD 1e-6

/**
 * The central-difference step of the finite-difference gradient check.
 */
#define LAYER_NORM_TEST_FD_STEP 1e-6

/**
 * The largest output the finite-difference helper buffers; the checks stay
 * far below it.
 */
#define LAYER_NORM_TEST_MAX_OUTPUT 16

/**
 * Sums the LayerNorm's outputs: the objective the finite-difference gradient
 * check differentiates, so its gradient with respect to the output is one
 * everywhere.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input vector.
 *
 * @return double
 *   The sum of the LayerNorm's outputs; NAN when the forward pass fails.
 */
static double layer_norm_sum_objective(struct layer_norm *layer_norm, const double *input) {
  // Run the forward pass into the fixed buffer. When it fails there is no sum,
  // and "not a number" fails every check that uses it.
  double output[LAYER_NORM_TEST_MAX_OUTPUT];
  if (layer_norm_forward(layer_norm, input, output) != 0) {
    return NAN;
  }

  // Sum the outputs.
  double sum = 0.0;
  for (int i = 0; i < layer_norm->features; i++) {
    sum = sum + output[i];
  }
  return sum;
}

/**
 * Sums the LayerNorm's outputs over a block of rows: the objective the
 * finite-difference gradient check differentiates, so its gradient with
 * respect to every output is one everywhere.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input matrix of the block, rows x features, row-major.
 * @param int rows
 *   The number of rows of the block.
 *
 * @return double
 *   The sum of the block's outputs; NAN when the forward pass fails.
 */
static double layer_norm_rows_sum_objective(struct layer_norm *layer_norm, const double *input, int rows) {
  // Run the rows' forward pass into the fixed buffer. When it fails there is
  // no sum, and "not a number" fails every check that uses it.
  double output[LAYER_NORM_TEST_MAX_OUTPUT];
  if (layer_norm_forward_rows(layer_norm, input, output, rows) != 0) {
    return NAN;
  }

  // Sum the outputs.
  double sum = 0.0;
  size_t output_count = (size_t)rows * (size_t)layer_norm->features;
  for (size_t i = 0; i < output_count; i++) {
    sum = sum + output[i];
  }
  return sum;
}

/**
 * Checks that one rows call failed as it should: the call must return 1.
 *
 * @param int result
 *   The value the call returned.
 * @param const char *what
 *   The refused call, said in plain words.
 *
 * @return int
 *   Returns EXIT_SUCCESS when the call failed, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_rows_call_refused(int result, const char *what) {
  if (result == 1) {
    printf("LayerNorm: the row functions refuse %s\n  Result:   Test Passed\n\n", what);
    return EXIT_SUCCESS;
  }
  printf("LayerNorm: the row functions refuse %s\n  Result:   Test Failed\n\n", what);
  return EXIT_FAILURE;
}

/**
 * Checks the create validation and the standard initialization.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_create_validation(void) {
  int failures = 0;

  // Invalid dimensions give no LayerNorm.
  if (layer_norm_create(0) != NULL) {
    printf("LayerNorm: create rejects a zero features\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("LayerNorm: create rejects a zero features\n  Result:   Test Passed\n\n");
  }
  if (layer_norm_create(-2) != NULL) {
    printf("LayerNorm: create rejects a negative features\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("LayerNorm: create rejects a negative features\n  Result:   Test Passed\n\n");
  }

  // Destroying NULL does nothing and must not crash.
  layer_norm_destroy(NULL);

  // A created LayerNorm carries the standard initialization: gains at 1 and
  // shifts at 0.
  struct layer_norm *layer_norm = layer_norm_create(3);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double ones[] = {1.0, 1.0, 1.0};
  const double zeros[] = {0.0, 0.0, 0.0};
  double *created_gains = layer_norm_gain(layer_norm);
  failures += unit_test_array("LayerNorm: a created LayerNorm has gains at 1", created_gains, ones, 3, LAYER_NORM_TEST_TOLERANCE_KNOWN);
  double *created_shifts = layer_norm_shift(layer_norm);
  failures += unit_test_array("LayerNorm: a created LayerNorm has shifts at 0", created_shifts, zeros, 3, LAYER_NORM_TEST_TOLERANCE_KNOWN);

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the forward pass against hand-computed known answers.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_forward_known_answer(void) {
  // A 4-feature LayerNorm on x = (1, 2, 3, 4). Hand-computed:
  //   mean = 10 / 4 = 2.5
  //   deviations = (-1.5, -0.5, 0.5, 1.5)
  //   var = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25
  //   rstd = 1 / sqrt(1.25 + eps)
  //   x_hat = deviations * rstd
  // With the standard gains and shifts, y = x_hat.
  struct layer_norm *layer_norm = layer_norm_create(4);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double rstd = 1.0 / sqrt(1.25 + LAYER_NORM_EPSILON);
  const double expected_plain[] = {-1.5 * rstd, -0.5 * rstd, 0.5 * rstd, 1.5 * rstd};

  double output[4];
  int failures = 0;
  if (layer_norm_forward(layer_norm, input, output) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }
  failures += unit_test_array("LayerNorm: forward known answer, gains 1 and shifts 0", output, expected_plain, 4, LAYER_NORM_TEST_TOLERANCE_KNOWN);

  // With gains and shifts set, y_i = gain_i * x_hat_i + shift_i:
  //   gain = (2, 1, 0.5, 1), shift = (0.1, -0.1, 0.2, 0)
  const double gain[] = {2.0, 1.0, 0.5, 1.0};
  const double shift[] = {0.1, -0.1, 0.2, 0.0};
  double *layer_gain = layer_norm_gain(layer_norm);
  double *layer_shift = layer_norm_shift(layer_norm);
  for (int i = 0; i < 4; i++) {
    layer_gain[i] = gain[i];
    layer_shift[i] = shift[i];
  }
  const double deviations[] = {-1.5, -0.5, 0.5, 1.5};
  double expected_scaled[4];
  for (int i = 0; i < 4; i++) {
    double x_hat = deviations[i] * rstd;
    double scaled = gain[i] * x_hat;
    expected_scaled[i] = scaled + shift[i];
  }
  if (layer_norm_forward(layer_norm, input, output) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }
  failures += unit_test_array("LayerNorm: forward known answer, gains and shifts set", output, expected_scaled, 4, LAYER_NORM_TEST_TOLERANCE_KNOWN);

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the backward pass against hand-computed gradients.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_backward_known_answer(void) {
  // A 2-feature LayerNorm on x = (0, 2), the standard gains and shifts, and
  // d_output = (1, -1). Hand-computed:
  //   mean = 1, deviations = (-1, 1), var = 1, rstd = 1 / sqrt(1 + eps) = r
  //   x_hat = (-r, r)
  //   d_shift = d_output = (1, -1)
  //   d_gain = d_output * x_hat = (-r, -r)
  //   eta = d_output * gain = (1, -1); mean_eta = 0;
  //   mean_eta_x = (1 * (-r) + (-1) * r) / 2 = -r
  //   d_input_0 = r * (1 - 0 - (-r) * (-r)) = r - r^3
  //   d_input_1 = r * (-1 - 0 - r * (-r)) = -r + r^3
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {0.0, 2.0};
  const double d_output[] = {1.0, -1.0};
  double d_gain[2];
  double d_shift[2];
  double d_input[2];
  // Fill the gradient buffers with 99.0, a value no expected result holds, so the check proves the overwrite.
  for (int i = 0; i < 2; i++) {
    d_gain[i] = 99.0;
    d_shift[i] = 99.0;
    d_input[i] = 99.0;
  }
  if (layer_norm_backward(layer_norm, input, d_output, d_gain, d_shift, d_input) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }

  double r = 1.0 / sqrt(1.0 + LAYER_NORM_EPSILON);
  const double expected_d_input[] = {r - r * r * r, -r + r * r * r};
  const double expected_d_gain[] = {-r, -r};
  const double expected_d_shift[] = {1.0, -1.0};

  int failures = 0;
  failures += unit_test_array("LayerNorm: backward d_input", d_input, expected_d_input, 2, LAYER_NORM_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("LayerNorm: backward d_gain", d_gain, expected_d_gain, 2, LAYER_NORM_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("LayerNorm: backward d_shift", d_shift, expected_d_shift, 2, LAYER_NORM_TEST_TOLERANCE_KNOWN);

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Computes, by central differences, the gradient of the sum of the outputs
 * over each value of the input; the check is the test's fixed three values
 * of a 3-feature LayerNorm.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input vector, three values.
 * @param double *numeric_d_input
 *   The output, three gradient values.
 */
static void layer_norm_numeric_d_input(struct layer_norm *layer_norm, const double *input, double *numeric_d_input) {
  for (int i = 0; i < 3; i++) {
    double perturbed_input[3];
    for (int k = 0; k < 3; k++) {
      perturbed_input[k] = input[k];
    }
    perturbed_input[i] = input[i] + LAYER_NORM_TEST_FD_STEP;
    double above = layer_norm_sum_objective(layer_norm, perturbed_input);
    perturbed_input[i] = input[i] - LAYER_NORM_TEST_FD_STEP;
    double below = layer_norm_sum_objective(layer_norm, perturbed_input);
    numeric_d_input[i] = (above - below) / (2.0 * LAYER_NORM_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the outputs
 * over each gain value, perturbing and restoring it; the check is the test's
 * fixed three values of a 3-feature LayerNorm.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input vector, three values.
 * @param double *numeric_d_gain
 *   The output, three gradient values.
 */
static void layer_norm_numeric_d_gain(struct layer_norm *layer_norm, const double *input, double *numeric_d_gain) {
  double *layer_gain = layer_norm_gain(layer_norm);
  for (int k = 0; k < 3; k++) {
    double original = layer_gain[k];
    layer_gain[k] = original + LAYER_NORM_TEST_FD_STEP;
    double above = layer_norm_sum_objective(layer_norm, input);
    layer_gain[k] = original - LAYER_NORM_TEST_FD_STEP;
    double below = layer_norm_sum_objective(layer_norm, input);
    layer_gain[k] = original;
    numeric_d_gain[k] = (above - below) / (2.0 * LAYER_NORM_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the outputs
 * over each shift value, perturbing and restoring it; the check is the test's
 * fixed three values of a 3-feature LayerNorm.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input vector, three values.
 * @param double *numeric_d_shift
 *   The output, three gradient values.
 */
static void layer_norm_numeric_d_shift(struct layer_norm *layer_norm, const double *input, double *numeric_d_shift) {
  double *layer_shift = layer_norm_shift(layer_norm);
  for (int k = 0; k < 3; k++) {
    double original = layer_shift[k];
    layer_shift[k] = original + LAYER_NORM_TEST_FD_STEP;
    double above = layer_norm_sum_objective(layer_norm, input);
    layer_shift[k] = original - LAYER_NORM_TEST_FD_STEP;
    double below = layer_norm_sum_objective(layer_norm, input);
    layer_shift[k] = original;
    numeric_d_shift[k] = (above - below) / (2.0 * LAYER_NORM_TEST_FD_STEP);
  }
}

/**
 * Checks the backward pass against finite differences of the sum of the
 * outputs.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_backward_finite_difference(void) {
  // A 3-feature LayerNorm with a non-trivial gain and shift.
  struct layer_norm *layer_norm = layer_norm_create(3);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double gain[] = {1.5, 0.5, 2.0};
  const double shift[] = {0.2, -0.3, 0.1};
  double *layer_gain = layer_norm_gain(layer_norm);
  double *layer_shift = layer_norm_shift(layer_norm);
  for (int i = 0; i < 3; i++) {
    layer_gain[i] = gain[i];
    layer_shift[i] = shift[i];
  }

  const double input[] = {1.0, -2.0, 0.5};
  // The objective sums the outputs, so the output gradient is one everywhere.
  const double d_output[] = {1.0, 1.0, 1.0};
  double d_gain[3];
  double d_shift[3];
  double d_input[3];
  if (layer_norm_backward(layer_norm, input, d_output, d_gain, d_shift, d_input) != 0) {
    fprintf(stderr, "Error: the backward pass failed in the test.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }

  int failures = 0;

  // Central differences of the objective over each input value.
  double numeric_d_input[3];
  layer_norm_numeric_d_input(layer_norm, input, numeric_d_input);
  failures += unit_test_array("LayerNorm: d_input matches finite differences", d_input, numeric_d_input, 3, LAYER_NORM_TEST_TOLERANCE_FD);

  // Central differences over each gain value, perturbing and restoring it.
  double numeric_d_gain[3];
  layer_norm_numeric_d_gain(layer_norm, input, numeric_d_gain);
  failures += unit_test_array("LayerNorm: d_gain matches finite differences", d_gain, numeric_d_gain, 3, LAYER_NORM_TEST_TOLERANCE_FD);

  // Central differences over each shift value.
  double numeric_d_shift[3];
  layer_norm_numeric_d_shift(layer_norm, input, numeric_d_shift);
  failures += unit_test_array("LayerNorm: d_shift matches finite differences", d_shift, numeric_d_shift, 3, LAYER_NORM_TEST_TOLERANCE_FD);

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the rows forward pass against hand-computed known answers: two
 * rows, each normalized on its own row.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_forward_rows_known_answer(void) {
  // A 2-feature LayerNorm with the standard gains and shifts, over a
  // two-row block:
  //   row 0 = (0, 2), row 1 = (2, 0). Each row's mean is 1, its deviations
  //   (-1, 1) and (1, -1), its variance 1, so the normalized rows are
  //   (-r, r) and (r, -r) with r = 1 / sqrt(1 + eps).
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {0.0, 2.0, 2.0, 0.0};
  double output[4];
  if (layer_norm_forward_rows(layer_norm, input, output, 2) != 0) {
    fprintf(stderr, "Error: the rows forward pass failed in the test.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }

  double r = 1.0 / sqrt(1.0 + LAYER_NORM_EPSILON);
  const double expected[] = {-r, r, r, -r};
  int failures = unit_test_array("LayerNorm: rows forward known answer", output, expected, 4, LAYER_NORM_TEST_TOLERANCE_KNOWN);

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the rows backward pass against hand-computed known answers.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_backward_rows_known_answer(void) {
  // The same 2-feature LayerNorm and block as the rows forward test, with a
  // per-row output gradient: d_output = ((1, -1), (0.5, 2)). Both rows have
  // variance 1, so rstd is r = 1 / sqrt(1 + eps) on both, and the normalized
  // rows are (-r, r) and (r, -r).
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {0.0, 2.0, 2.0, 0.0};
  const double d_output[] = {1.0, -1.0, 0.5, 2.0};
  double d_input[4];
  double d_gain[2];
  double d_shift[2];
  double d_gain_scratch[2];
  double d_shift_scratch[2];
  // Fill the buffers with 99.0, a value no expected result holds, so the check proves the overwrite and the zeroing.
  for (int i = 0; i < 4; i++) {
    d_input[i] = 99.0;
  }
  for (int i = 0; i < 2; i++) {
    d_gain[i] = 99.0;
    d_shift[i] = 99.0;
    d_gain_scratch[i] = 99.0;
    d_shift_scratch[i] = 99.0;
  }
  if (layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, 2) != 0) {
    fprintf(stderr, "Error: the rows backward pass failed in the test.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }

  // Hand-computed with the gains at 1, so dx_hat is d_output:
  //   d_shift = the output gradients summed = (1.5, 1)
  //   d_gain = d_output times x_hat summed: row 0 gives (-r, -r), row 1
  //   gives (0.5r, -2r), together (-0.5r, -3r)
  //   d_input is per row, the normalization never coupling two rows: row 0
  //   has mean_dx_hat = 0 and mean_dx_hat_x_hat = -r, so its d_input =
  //   (r - r^3, -r + r^3); row 1 has mean_dx_hat = 1.25 and
  //   mean_dx_hat_x_hat = -0.75r, so its d_input = (-0.75r + 0.75r^3,
  //   0.75r - 0.75r^3)
  double r = 1.0 / sqrt(1.0 + LAYER_NORM_EPSILON);
  const double expected_d_input[] = {r - r * r * r, -r + r * r * r, -0.75 * r + 0.75 * r * r * r, 0.75 * r - 0.75 * r * r * r};
  const double expected_d_gain[] = {-0.5 * r, -3.0 * r};
  const double expected_d_shift[] = {1.5, 1.0};

  int failures = 0;
  failures += unit_test_array("LayerNorm: rows backward d_input", d_input, expected_d_input, 4, LAYER_NORM_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("LayerNorm: rows backward d_gain", d_gain, expected_d_gain, 2, LAYER_NORM_TEST_TOLERANCE_KNOWN);
  failures += unit_test_array("LayerNorm: rows backward d_shift", d_shift, expected_d_shift, 2, LAYER_NORM_TEST_TOLERANCE_KNOWN);

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Computes, by central differences, the gradient of the sum of the block's
 * outputs over each value of the block's input; the block is the test's
 * fixed three rows of a 4-feature LayerNorm.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The block's input, three rows of four features, row-major.
 * @param double *numeric_d_input
 *   The output, twelve gradient values.
 */
static void layer_norm_rows_numeric_d_input(struct layer_norm *layer_norm, const double *input, double *numeric_d_input) {
  for (int i = 0; i < 12; i++) {
    double perturbed_input[12];
    for (int k = 0; k < 12; k++) {
      perturbed_input[k] = input[k];
    }
    perturbed_input[i] = input[i] + LAYER_NORM_TEST_FD_STEP;
    double above = layer_norm_rows_sum_objective(layer_norm, perturbed_input, 3);
    perturbed_input[i] = input[i] - LAYER_NORM_TEST_FD_STEP;
    double below = layer_norm_rows_sum_objective(layer_norm, perturbed_input, 3);
    numeric_d_input[i] = (above - below) / (2.0 * LAYER_NORM_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the block's
 * outputs over each gain value, perturbing and restoring it; the block is
 * the test's fixed three rows of a 4-feature LayerNorm.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The block's input, three rows of four features, row-major.
 * @param double *numeric_d_gain
 *   The output, four gradient values.
 */
static void layer_norm_rows_numeric_d_gain(struct layer_norm *layer_norm, const double *input, double *numeric_d_gain) {
  double *layer_gain = layer_norm_gain(layer_norm);
  for (int k = 0; k < 4; k++) {
    double original = layer_gain[k];
    layer_gain[k] = original + LAYER_NORM_TEST_FD_STEP;
    double above = layer_norm_rows_sum_objective(layer_norm, input, 3);
    layer_gain[k] = original - LAYER_NORM_TEST_FD_STEP;
    double below = layer_norm_rows_sum_objective(layer_norm, input, 3);
    layer_gain[k] = original;
    numeric_d_gain[k] = (above - below) / (2.0 * LAYER_NORM_TEST_FD_STEP);
  }
}

/**
 * Computes, by central differences, the gradient of the sum of the block's
 * outputs over each shift value, perturbing and restoring it; the block is
 * the test's fixed three rows of a 4-feature LayerNorm.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The block's input, three rows of four features, row-major.
 * @param double *numeric_d_shift
 *   The output, four gradient values.
 */
static void layer_norm_rows_numeric_d_shift(struct layer_norm *layer_norm, const double *input, double *numeric_d_shift) {
  double *layer_shift = layer_norm_shift(layer_norm);
  for (int k = 0; k < 4; k++) {
    double original = layer_shift[k];
    layer_shift[k] = original + LAYER_NORM_TEST_FD_STEP;
    double above = layer_norm_rows_sum_objective(layer_norm, input, 3);
    layer_shift[k] = original - LAYER_NORM_TEST_FD_STEP;
    double below = layer_norm_rows_sum_objective(layer_norm, input, 3);
    layer_shift[k] = original;
    numeric_d_shift[k] = (above - below) / (2.0 * LAYER_NORM_TEST_FD_STEP);
  }
}

/**
 * Checks the rows backward pass against finite differences of the sum of
 * the block's outputs, on a LayerNorm with a non-trivial gain and shift.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_backward_rows_finite_difference(void) {
  // A 4-feature LayerNorm with hand-picked parameters over a three-row
  // block.
  struct layer_norm *layer_norm = layer_norm_create(4);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double gain[] = {0.8, 1.2, 0.9, 1.1};
  const double shift[] = {0.3, -0.2, 0.1, 0.05};
  double *layer_gain = layer_norm_gain(layer_norm);
  double *layer_shift = layer_norm_shift(layer_norm);
  for (int i = 0; i < 4; i++) {
    layer_gain[i] = gain[i];
    layer_shift[i] = shift[i];
  }

  const double input[] = {0.5, -1.5, 2.0, 0.25, 1.0, 0.5, -0.75, 0.3, -0.25, 0.1, 0.8, -1.2};
  // The objective sums the block's outputs, so the output gradient is one
  // everywhere.
  const double d_output[] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  double d_input[12];
  double d_gain[4];
  double d_shift[4];
  double d_gain_scratch[4];
  double d_shift_scratch[4];
  if (layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, 3) != 0) {
    fprintf(stderr, "Error: the rows backward pass failed in the test.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }

  int failures = 0;

  // Central differences of the objective over each input value.
  double numeric_d_input[12];
  layer_norm_rows_numeric_d_input(layer_norm, input, numeric_d_input);
  failures += unit_test_array("LayerNorm: rows d_input matches finite differences", d_input, numeric_d_input, 12, LAYER_NORM_TEST_TOLERANCE_FD);

  // Central differences over each gain value, perturbing and restoring it.
  double numeric_d_gain[4];
  layer_norm_rows_numeric_d_gain(layer_norm, input, numeric_d_gain);
  failures += unit_test_array("LayerNorm: rows d_gain matches finite differences", d_gain, numeric_d_gain, 4, LAYER_NORM_TEST_TOLERANCE_FD);

  // Central differences over each shift value.
  double numeric_d_shift[4];
  layer_norm_rows_numeric_d_shift(layer_norm, input, numeric_d_shift);
  failures += unit_test_array("LayerNorm: rows d_shift matches finite differences", d_shift, numeric_d_shift, 4, LAYER_NORM_TEST_TOLERANCE_FD);

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Checks the rows functions' argument validation: a NULL argument or fewer
 * than one row anywhere in the arguments.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_rows_argument_validation(void) {
  // A real LayerNorm refuses a NULL argument or a block of fewer than one
  // row in either rows function.
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 1.0};
  const double d_output[] = {1.0, 1.0};
  double output[2];
  double d_input[2];
  double d_gain[2];
  double d_shift[2];
  double d_gain_scratch[2];
  double d_shift_scratch[2];

  int failures = 0;
  int result = layer_norm_forward_rows(NULL, input, output, 2);
  failures += check_layer_norm_rows_call_refused(result, "forward_rows with a NULL layer");
  result = layer_norm_forward_rows(layer_norm, NULL, output, 2);
  failures += check_layer_norm_rows_call_refused(result, "forward_rows with a NULL input");
  result = layer_norm_forward_rows(layer_norm, input, NULL, 2);
  failures += check_layer_norm_rows_call_refused(result, "forward_rows with a NULL output");
  result = layer_norm_forward_rows(layer_norm, input, output, 0);
  failures += check_layer_norm_rows_call_refused(result, "forward_rows with zero rows");
  result = layer_norm_forward_rows(layer_norm, input, output, -1);
  failures += check_layer_norm_rows_call_refused(result, "forward_rows with negative rows");
  result = layer_norm_backward_rows(NULL, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL layer");
  result = layer_norm_backward_rows(layer_norm, NULL, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL input");
  result = layer_norm_backward_rows(layer_norm, input, NULL, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL output gradient");
  result = layer_norm_backward_rows(layer_norm, input, d_output, NULL, d_shift, d_input, d_gain_scratch, d_shift_scratch, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL gain gradient");
  result = layer_norm_backward_rows(layer_norm, input, d_output, d_gain, NULL, d_input, d_gain_scratch, d_shift_scratch, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL shift gradient");
  result = layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, NULL, d_gain_scratch, d_shift_scratch, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL input gradient");
  result = layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, d_input, NULL, d_shift_scratch, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL gain scratch");
  result = layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, NULL, 2);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with a NULL shift scratch");
  result = layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, 0);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with zero rows");
  result = layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, -1);
  failures += check_layer_norm_rows_call_refused(result, "backward_rows with negative rows");

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Check whether a LayerNorm function accepted a NULL argument: one of the
 * nine calls with a NULL argument returned something other than 1.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The input vector.
 * @param double *output
 *   The output buffer.
 * @param const double *d_output
 *   The output gradient.
 * @param double *d_gain
 *   The gain gradient buffer.
 * @param double *d_shift
 *   The shift gradient buffer.
 * @param double *d_input
 *   The input gradient buffer.
 * @return int
 *   Returns 0 when every call failed on its NULL argument, 1 when any
 *   accepted one.
 */
static int layer_norm_function_accepts_null_argument(struct layer_norm *layer_norm, const double *input, double *output, const double *d_output, double *d_gain, double *d_shift, double *d_input) {
  // Each call lacks one argument.
  int accepted_count = 0;
  accepted_count += (layer_norm_forward(NULL, input, output) != 1);
  accepted_count += (layer_norm_forward(layer_norm, NULL, output) != 1);
  accepted_count += (layer_norm_forward(layer_norm, input, NULL) != 1);
  accepted_count += (layer_norm_backward(NULL, input, d_output, d_gain, d_shift, d_input) != 1);
  accepted_count += (layer_norm_backward(layer_norm, NULL, d_output, d_gain, d_shift, d_input) != 1);
  accepted_count += (layer_norm_backward(layer_norm, input, NULL, d_gain, d_shift, d_input) != 1);
  accepted_count += (layer_norm_backward(layer_norm, input, d_output, NULL, d_shift, d_input) != 1);
  accepted_count += (layer_norm_backward(layer_norm, input, d_output, d_gain, NULL, d_input) != 1);
  accepted_count += (layer_norm_backward(layer_norm, input, d_output, d_gain, d_shift, NULL) != 1);
  return accepted_count > 0;
}

/**
 * Checks the zero-variance boundary: one feature is always at its own mean.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_zero_variance(void) {
  // The normalized value is zero, and eps alone keeps the divisor away from
  // zero. With gain 2 and shift 3, y = 2 * 0 + 3 = 3.
  struct layer_norm *single = layer_norm_create(1);
  if (single == NULL) {
    fprintf(stderr, "Error: the test could not create the 1-feature LayerNorm.\n");
    return EXIT_FAILURE;
  }
  layer_norm_gain(single)[0] = 2.0;
  layer_norm_shift(single)[0] = 3.0;
  const double single_input[] = {5.0};
  double single_output[1];
  if (layer_norm_forward(single, single_input, single_output) != 0) {
    fprintf(stderr, "Error: the forward pass failed in the test.\n");
    layer_norm_destroy(single);
    return EXIT_FAILURE;
  }
  const double expected_single[] = {3.0};
  int result = unit_test_array("LayerNorm: the zero-variance boundary holds", single_output, expected_single, 1, LAYER_NORM_TEST_TOLERANCE_KNOWN);

  layer_norm_destroy(single);
  return result;
}

/**
 * Checks the argument validation.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
static int check_layer_norm_validation(void) {
  int failures = 0;

  // A NULL LayerNorm has no storage, and no function works on it.
  if (layer_norm_gain(NULL) != NULL) {
    printf("LayerNorm: gain(NULL) gives no storage\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("LayerNorm: gain(NULL) gives no storage\n  Result:   Test Passed\n\n");
  }
  if (layer_norm_shift(NULL) != NULL) {
    printf("LayerNorm: shift(NULL) gives no storage\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("LayerNorm: shift(NULL) gives no storage\n  Result:   Test Passed\n\n");
  }

  // A real LayerNorm refuses a NULL argument anywhere.
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    fprintf(stderr, "Error: the test could not create the LayerNorm.\n");
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 1.0};
  double output[2];
  double d_output[2] = {1.0, 1.0};
  double d_gain[2];
  double d_shift[2];
  double d_input[2];
  if (layer_norm_function_accepts_null_argument(layer_norm, input, output, d_output, d_gain, d_shift, d_input)) {
    printf("LayerNorm: the functions fail on a NULL argument\n  Result:   Test Failed\n\n");
    failures = failures + 1;
  } else {
    printf("LayerNorm: the functions fail on a NULL argument\n  Result:   Test Passed\n\n");
  }

  layer_norm_destroy(layer_norm);
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/** {@inheritdoc} */
int run_layer_norm_unit_tests(void) {
  // Show friendly message.
  printf("------------------- LayerNorm -------------------\n");

  // Run every check; one failure does not stop the rest.
  int failures = 0;
  if (check_layer_norm_create_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_forward_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_backward_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_backward_finite_difference() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_forward_rows_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_backward_rows_known_answer() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_backward_rows_finite_difference() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_rows_argument_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_zero_variance() == EXIT_FAILURE) {
    failures = failures + 1;
  }
  if (check_layer_norm_validation() == EXIT_FAILURE) {
    failures = failures + 1;
  }

  // The tests failed or succeeded.
  if (failures > 0) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
