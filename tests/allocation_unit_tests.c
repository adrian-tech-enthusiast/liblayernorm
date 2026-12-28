/**
 * @file allocation_unit_tests.c
 * @brief The tests in which memory is missing.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/layernorm.h"
#include "allocation_unit_tests.h"

/**
 * How often a new LayerNorm asks for memory: for itself, for its gain and for its shift.
 */
#define REQUEST_COUNT 3

/**
 * The most rounds of a job, above its number of requests.
 */
#define MOST_ROUNDS 5

/**
 * Create a LayerNorm, and look at its gain and its shift.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result create_layer_norm(void *context) {
  (void)context;
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  const double *gain = layer_norm_gain(layer_norm);
  const double *shift = layer_norm_shift(layer_norm);
  if (gain == NULL || shift == NULL) {
    layer_norm_destroy(layer_norm);
    return ALLOCATOR_JOB_WRONG;
  }
  int is_gain_right = gain[0] == 1.0 && gain[1] == 1.0;
  int is_shift_right = shift[0] == 0.0 && shift[1] == 0.0;
  layer_norm_destroy(layer_norm);
  return (is_gain_right != 0 && is_shift_right != 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Create a LayerNorm, and run all passes, which need no memory: 1 and 2 become -1 and 1, a
 * little less for LAYER_NORM_EPSILON.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_passes(void *context) {
  (void)context;
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  static const double input[] = {1.0, 2.0};
  static const double d_output[] = {1.0, 0.0};
  double output[2];
  double d_input[2];
  double d_gain[2];
  double d_shift[2];
  const struct layer_norm_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_gain = d_gain, .d_shift = d_shift};
  int status = layer_norm_forward(layer_norm, input, output);
  status += layer_norm_forward_rows(layer_norm, input, output, 1);
  status += layer_norm_backward(layer_norm, &pass);
  status += layer_norm_backward_rows(layer_norm, &pass, 1);
  layer_norm_destroy(layer_norm);
  int is_output_right = output[0] == -output[1] && output[1] > 0.9999 && output[1] < 1.0;
  return (status == 0 && is_output_right != 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Let each request of a job fail in turn: once alone, and once with all requests after it.
 *
 * @param const char *subject
 *   What the job is.
 * @param const char *subject_without_memory
 *   The same, when no request after the failing one is granted.
 * @param allocator_job_function job
 *   The job.
 *
 * @return int
 *   How many checks failed.
 */
static int check_job(const char *subject, const char *subject_without_memory, allocator_job_function job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  struct allocator_counter_report report = allocator_counter_fail_each(counter, job, NULL, MOST_ROUNDS);
  int is_right = allocator_counter_describe(&report, REQUEST_COUNT, text, sizeof(text));
  int failure_count = unit_test_report(subject, is_right, text);
  report = allocator_counter_fail_from_each(counter, job, NULL, MOST_ROUNDS);
  is_right = allocator_counter_describe(&report, REQUEST_COUNT, text, sizeof(text));
  return failure_count + unit_test_report(subject_without_memory, is_right, text);
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  int failure_count = check_job("layer_norm_create()", "layer_norm_create(), with no memory after that", create_layer_norm);
  failure_count += check_job("layer_norm_create() and all passes", "layer_norm_create() and all passes, with no memory after that", run_passes);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
