/**
 * @file refusal_unit_tests.c
 * @brief The tests of the calls that the library refuses.
 *
 * Arrays that share memory have a file of their own, shared_memory_unit_tests.c.
 */

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "refusal_unit_tests.h"

/**
 * The number of features, and the largest number of rows here.
 */
#define FEATURES 3
#define MOST_ROWS 2

/**
 * The rows for which the arrays have values: one more than the LayerNorm takes. So a pass that
 * should be refused for its rows has no other reason.
 */
#define ARRAY_ROWS 3

/**
 * What the place for a result holds before a call: no result is so large.
 */
#define UNTOUCHED 12345.0

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * The parameters of the LayerNorm.
 */
static double layer_gain[FEATURES] = {1.0, 2.0, 3.0};
static double layer_shift[FEATURES] = {0.5, -0.5, 0.25};

/**
 * The LayerNorm. Only on a machine with addresses of 32 bits is a number of rows too large that an
 * int can hold, so this one says itself how many it takes.
 */
static const struct layer_norm small_layer_norm = {.features = FEATURES, .most_rows = MOST_ROWS, .gain = layer_gain, .shift = layer_shift};

/**
 * The input and the output's gradient for ARRAY_ROWS rows.
 */
static const double rows_input[ARRAY_ROWS * FEATURES] = {1.0, -1.0, 2.0, 0.5, 3.0, 4.0, -2.0, 5.0, 1.5};
static const double rows_d_output[ARRAY_ROWS * FEATURES] = {1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 4.0, 5.0, 6.0};

/**
 * Count the values of an array that a call has changed.
 *
 * @param const double *values
 *   The array.
 * @param size_t count
 *   The number of its values. Each one was UNTOUCHED.
 *
 * @return int
 *   How many have another value now.
 */
static int count_changes(const double *values, size_t count) {
  int change_count = 0;
  for (size_t i = 0; i < count; i++) {
    change_count += values[i] != UNTOUCHED;
  }
  return change_count;
}

/**
 * Write UNTOUCHED to an array.
 *
 * @param double *values
 *   The array.
 * @param size_t count
 *   The number of its values.
 */
static void mark_values(double *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    values[i] = UNTOUCHED;
  }
}

/**
 * What a call leaves out, or its number of rows.
 */
struct refused_pass {

  /**
   * The reason.
   *
   * @var const char *reason.
   */
  const char *reason;

  /**
   * The LayerNorm.
   *
   * @var const struct layer_norm *layer_norm.
   */
  const struct layer_norm *layer_norm;

  /**
   * The input.
   *
   * @var const double *input.
   */
  const double *input;

  /**
   * 1 when there is a place for the results.
   *
   * @var int has_place.
   */
  int has_place;

  /**
   * The number of rows.
   *
   * @var int rows.
   */
  int rows;
};

/**
 * The forward passes that are refused.
 */
static const struct refused_pass refused_forward_passes[] = {
  {"no LayerNorm", NULL, rows_input, 1, 1},
  {"no input", &small_layer_norm, NULL, 1, 1},
  {"no output", &small_layer_norm, rows_input, 0, 1},
  {"no rows", &small_layer_norm, rows_input, 1, 0},
  {"-1 rows", &small_layer_norm, rows_input, 1, -1},
  {"the smallest number for the rows", &small_layer_norm, rows_input, 1, INT_MIN},
  {"one row more than the LayerNorm takes", &small_layer_norm, rows_input, 1, MOST_ROWS + 1},
  {"the largest number for the rows", &small_layer_norm, rows_input, 1, INT_MAX},
};

/**
 * Check the forward passes that are refused. The ones with one row go to both functions.
 *
 * @return int
 *   How many checks failed.
 */
static int check_forward_passes(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_forward_passes) / sizeof(refused_forward_passes[0]); i++) {
    const struct refused_pass *test = &refused_forward_passes[i];
    double output[ARRAY_ROWS * FEATURES];
    mark_values(output, ARRAY_ROWS * FEATURES);
    double *place = (test->has_place == 1) ? output : NULL;
    int status = layer_norm_forward_rows(test->layer_norm, test->input, place, test->rows);
    int change_count = count_changes(output, ARRAY_ROWS * FEATURES);
    failure_count += unit_test_report("layer_norm_forward_rows() refuses", status == 1 && change_count == 0, test->reason);
    if (test->rows == 1) {
      status = layer_norm_forward(test->layer_norm, test->input, place);
      change_count = count_changes(output, ARRAY_ROWS * FEATURES);
      failure_count += unit_test_report("layer_norm_forward() refuses", status == 1 && change_count == 0, test->reason);
    }
  }
  return failure_count;
}

/**
 * The places of the gradients, with the size for ARRAY_ROWS rows.
 */
struct gradient_places {

  /**
   * The gradient of the input.
   *
   * @var double d_input[ARRAY_ROWS * FEATURES].
   */
  double d_input[ARRAY_ROWS * FEATURES];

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
 * Write UNTOUCHED to the places of the gradients, and give a pass that has everything.
 *
 * @param struct gradient_places *places
 *   The places.
 *
 * @return struct layer_norm_backward_pass
 *   The pass.
 */
static struct layer_norm_backward_pass start_pass(struct gradient_places *places) {
  mark_values(places->d_input, ARRAY_ROWS * FEATURES);
  mark_values(places->d_gain, FEATURES);
  mark_values(places->d_shift, FEATURES);
  return (struct layer_norm_backward_pass){.input = rows_input, .d_output = rows_d_output, .d_input = places->d_input, .d_gain = places->d_gain, .d_shift = places->d_shift};
}

/**
 * Check that a backward pass is refused by both functions, and that no gradient changes.
 *
 * @param const char *reason
 *   The reason.
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const struct layer_norm_backward_pass *pass
 *   The pass.
 * @param const struct gradient_places *places
 *   The places of the gradients.
 *
 * @return int
 *   How many checks failed.
 */
static int check_refused_pass(const char *reason, const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass, const struct gradient_places *places) {
  int status = layer_norm_backward(layer_norm, pass);
  int status_of_rows = layer_norm_backward_rows(layer_norm, pass, MOST_ROWS);
  int change_count = count_changes(places->d_input, ARRAY_ROWS * FEATURES);
  change_count += count_changes(places->d_gain, FEATURES);
  change_count += count_changes(places->d_shift, FEATURES);
  int failure_count = unit_test_report("layer_norm_backward() refuses", status == 1 && change_count == 0, reason);
  return failure_count + unit_test_report("layer_norm_backward_rows() refuses", status_of_rows == 1 && change_count == 0, reason);
}

/**
 * Check a backward pass without each of the things that it needs.
 *
 * @return int
 *   How many checks failed.
 */
static int check_incomplete_passes(void) {
  struct gradient_places places;
  struct layer_norm_backward_pass pass = start_pass(&places);
  int failure_count = check_refused_pass("no LayerNorm", NULL, &pass, &places);
  failure_count += check_refused_pass("no arrays", &small_layer_norm, NULL, &places);
  pass.input = NULL;
  failure_count += check_refused_pass("no input", &small_layer_norm, &pass, &places);
  pass = start_pass(&places);
  pass.d_output = NULL;
  failure_count += check_refused_pass("no gradient of the output", &small_layer_norm, &pass, &places);
  pass = start_pass(&places);
  pass.d_gain = NULL;
  failure_count += check_refused_pass("no place for the gradient of the gain", &small_layer_norm, &pass, &places);
  pass = start_pass(&places);
  pass.d_shift = NULL;
  return failure_count + check_refused_pass("no place for the gradient of the shift", &small_layer_norm, &pass, &places);
}

/**
 * Check a backward pass for numbers of rows that no pass can have, and for the largest one.
 *
 * @return int
 *   How many checks failed.
 */
static int check_backward_rows(void) {
  static const int refused_rows[] = {0, -1, INT_MIN, MOST_ROWS + 1, INT_MAX};
  struct gradient_places places;
  struct layer_norm_backward_pass pass = start_pass(&places);
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_rows) / sizeof(refused_rows[0]); i++) {
    int status = layer_norm_backward_rows(&small_layer_norm, &pass, refused_rows[i]);
    int change_count = count_changes(places.d_shift, FEATURES);
    char reason[NAME_SIZE];
    (void)snprintf(reason, sizeof(reason), "%d rows", refused_rows[i]);  // The room is enough for each number.
    failure_count += unit_test_report("layer_norm_backward_rows() refuses", status == 1 && change_count == 0, reason);
  }
  int status = layer_norm_backward_rows(&small_layer_norm, &pass, MOST_ROWS);
  return failure_count + unit_test_report("layer_norm_backward_rows()", status == 0, "takes the largest number of rows");
}

/**
 * Check a backward pass without a place for the gradient of the input: it is skipped, and the
 * other two are the same.
 *
 * @return int
 *   How many checks failed.
 */
static int check_skipped_gradient(void) {
  struct gradient_places all;
  struct gradient_places places;
  struct layer_norm_backward_pass pass = start_pass(&all);
  int status = layer_norm_backward(&small_layer_norm, &pass);
  pass = start_pass(&places);
  pass.d_input = NULL;
  int status_without = layer_norm_backward(&small_layer_norm, &pass);
  int failure_count = unit_test_report("layer_norm_backward()", status == 0 && status_without == 0, "takes no place for the gradient of the input");
  failure_count += unit_test_array("the gradient of the gain beside a skipped one", places.d_gain, all.d_gain, FEATURES, 0.0);
  return failure_count + unit_test_array("the gradient of the shift beside a skipped one", places.d_shift, all.d_shift, FEATURES, 0.0);
}

/**
 * Check what the functions that give a part of a LayerNorm say without a LayerNorm.
 *
 * @return int
 *   How many checks failed.
 */
static int check_missing_layer_norm(void) {
  const double *gain = layer_norm_gain(NULL);
  int failure_count = unit_test_report("layer_norm_gain()", gain == NULL, "gives NULL for no LayerNorm");
  const double *shift = layer_norm_shift(NULL);
  failure_count += unit_test_report("layer_norm_shift()", shift == NULL, "gives NULL for no LayerNorm");
  int features = layer_norm_features(NULL);
  return failure_count + unit_test_report("layer_norm_features()", features == 0, "gives 0 for no LayerNorm");
}

/**
 * Check that a new LayerNorm knows its features, and for how many rows a size_t can hold the
 * size of their values.
 *
 * @param int features
 *   The number of features.
 *
 * @return int
 *   How many checks failed.
 */
static int check_new_layer_norm(int features) {
  struct layer_norm *layer_norm = layer_norm_create(features);
  if (layer_norm == NULL) {
    return unit_test_report("layer_norm_create()", 0, "has memory for a small LayerNorm");
  }
  int given_features = layer_norm_features(layer_norm);
  size_t most_rows = SIZE_MAX / sizeof(double) / (size_t)features;
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "a new LayerNorm with %d features", features);  // The room is enough for each number.
  int failure_count = unit_test_report(name, given_features == features, "gives their number");
  failure_count += unit_test_report(name, layer_norm->most_rows == most_rows, "knows how many rows it takes");
  layer_norm_destroy(layer_norm);
  return failure_count;
}

/** {@inheritdoc} */
int run_refusal_unit_tests(void) {
  int failure_count = check_forward_passes();
  failure_count += check_incomplete_passes();
  failure_count += check_backward_rows();
  failure_count += check_skipped_gradient();
  failure_count += check_missing_layer_norm();
  failure_count += check_new_layer_norm(1);
  failure_count += check_new_layer_norm(5);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
