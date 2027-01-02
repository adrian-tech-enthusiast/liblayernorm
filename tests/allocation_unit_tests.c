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

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include <test.h>
#include "../include/layernorm.h"
#include "allocation_unit_tests.h"
#include "test_layer_norms.h"

/**
 * How often a new LayerNorm asks for memory: for itself, and for its four arrays.
 */
#define REQUEST_COUNT 5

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
  struct layer_norm *layer_norm = NULL;
  enum layer_norm_status status = layer_norm_create(2, &layer_norm);
  if (status == LAYER_NORM_NO_MEMORY && layer_norm == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  static const double ones[2] = {1.0, 1.0};
  static const double zeros[2] = {0.0, 0.0};
  const double *gain = layer_norm_gain(layer_norm);
  const double *shift = layer_norm_shift(layer_norm);
  bool has_arrays = (status == LAYER_NORM_OK && gain != NULL && shift != NULL);
  bool is_gain_right = (has_arrays && unit_test_are_same_numbers(gain, ones, 2));
  bool is_shift_right = (has_arrays && unit_test_are_same_numbers(shift, zeros, 2));
  layer_norm_destroy(&layer_norm);
  return (is_gain_right && is_shift_right) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Create a LayerNorm, run both passes and set it back, which need no memory: 1 and 2 become -1 and
 * 1, a little less for LAYER_NORM_EPSILON.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_passes(void *context) {
  (void)context;
  struct layer_norm *layer_norm = NULL;
  enum layer_norm_status status = layer_norm_create(2, &layer_norm);
  if (status == LAYER_NORM_NO_MEMORY) {
    return ALLOCATOR_JOB_FAILED;
  }
  static const double input[] = {1.0, 2.0};
  static const double d_output[] = {1.0, 0.0};
  const struct test_rows rows = {.input = input, .d_output = d_output, .row_count = 1};
  struct pass_results results;
  bool are_taken = run_both_passes(layer_norm, &rows, &results);
  enum layer_norm_status reset_status = layer_norm_reset(layer_norm);
  layer_norm_destroy(&layer_norm);
  const double *output = results.output;
  bool is_output_right = (output[0] == -output[1] && output[1] > 0.9999 && output[1] < 1.0);
  return (are_taken && is_output_right && reset_status == LAYER_NORM_OK) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Let each request of a job fail in turn: once alone, and once with all requests after it.
 *
 * @param const char *subject
 *   What the job is.
 * @param allocator_job_function job
 *   The job.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_job(const char *subject, allocator_job_function job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = job, .request_count = REQUEST_COUNT};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &counted_job);
  return unit_test_report(subject, result.text, result.is_right);
}

/**
 * Create the largest LayerNorm that can exist. Nobody has the memory for it, so the first request
 * fails here: it is not too large, and there is no memory.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_largest_layer_norm(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  struct layer_norm *layer_norm = NULL;
  allocator_counter_fail_once(counter, 1);
  enum layer_norm_status status = layer_norm_create((size_t)PTRDIFF_MAX / sizeof(double), &layer_norm);
  allocator_counter_fail_none(counter);
  size_t failure_count = unit_test_report("layer_norm_create()", "the most features that an array can have", status == LAYER_NORM_NO_MEMORY && layer_norm == NULL);
  layer_norm_destroy(&layer_norm);
  return failure_count;
}

/** {@inheritdoc} */
size_t run_allocation_unit_tests(void) {
  size_t failure_count = check_job("layer_norm_create()", create_layer_norm);
  failure_count += check_job("layer_norm_create() and all passes", run_passes);
  failure_count += check_largest_layer_norm();
  return failure_count;
}
