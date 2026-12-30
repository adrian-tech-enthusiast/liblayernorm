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
 * @file allocation_unit_tests.c
 * @brief The tests in which memory is missing.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/layernorm.h"
#include "allocation_unit_tests.h"
#include "test_layer_norms.h"

/**
 * How often a new LayerNorm asks for memory: for itself, for its gain and for its shift.
 */
#define REQUEST_COUNT 3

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
  struct pass_results results;
  const struct layer_norm_backward_pass pass = make_backward_pass(input, d_output, &results);
  int status = layer_norm_forward(layer_norm, input, results.output);
  status += layer_norm_forward_rows(layer_norm, input, results.output, 1);
  status += layer_norm_backward(layer_norm, &pass);
  status += layer_norm_backward_rows(layer_norm, &pass, 1);
  layer_norm_destroy(layer_norm);
  const double *output = results.output;
  int is_output_right = output[0] == -output[1] && output[1] > 0.9999 && output[1] < 1.0;
  return (status == 0 && is_output_right != 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Let each request of a job fail in turn: once alone, and once with all requests after it.
 *
 * @param const char *subject
 *   What the job is.
 * @param allocator_job_function job
 *   The job.
 *
 * @return int
 *   How many checks failed.
 */
static int check_job(const char *subject, allocator_job_function job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = job, .request_count = REQUEST_COUNT};
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
  return unit_test_report(subject, is_right, text);
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  int failure_count = check_job("layer_norm_create()", create_layer_norm);
  failure_count += check_job("layer_norm_create() and all passes", run_passes);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
