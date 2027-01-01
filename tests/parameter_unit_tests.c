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
 * @file parameter_unit_tests.c
 * @brief The tests of the list of a LayerNorm's parameters, and of setting it back.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <parameter.h>
#include <test.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "parameter_unit_tests.h"
#include "test_layer_norms.h"

/**
 * The number of features.
 */
#define FEATURES 3

/**
 * Check the function that collects the parameters: what it does wrong shows here, because
 * layer_norm_list_parameters() only gives a list without a block then.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return int
 *   How many checks failed.
 */
static int check_collection(struct layer_norm *layer_norm) {
  struct parameter_block blocks[2];
  enum parameter_status collection_status = parameter_check_collection(layer_norm_internal_collect_parameters, layer_norm, blocks, 2);
  enum parameter_status list_status = parameter_check(blocks, 2);
  int failure_count = unit_test_report("the parameters", collection_status == PARAMETER_OK, "can be collected");
  return failure_count + unit_test_report("the parameters", list_status == PARAMETER_OK, "make a complete list");
}

/**
 * Check what the two blocks say, and that they are the arrays that the LayerNorm gives to read.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return int
 *   How many checks failed.
 */
static int check_blocks(struct layer_norm *layer_norm) {
  struct parameter_block blocks[2];
  size_t block_count = layer_norm_list_parameters(layer_norm, blocks, 2);
  if (block_count != 2) {
    return unit_test_report("layer_norm_list_parameters()", 0, "gives two blocks");
  }
  const struct parameter_block *gain = &blocks[0];
  const struct parameter_block *shift = &blocks[1];
  const struct layer_norm *reader = layer_norm;
  const double *gain_to_read = layer_norm_gain(reader);
  const double *shift_to_read = layer_norm_shift(reader);
  int failure_count = unit_test_text("the name of the first block", gain->name, "gain");
  failure_count += unit_test_text("the name of the second block", shift->name, "shift");
  failure_count += unit_test_report("the gain", gain->count == FEATURES && !gain->takes_decay, "has three numbers, and takes no weight decay");
  failure_count += unit_test_report("the shift", shift->count == FEATURES && !shift->takes_decay, "has three numbers, and takes no weight decay");
  failure_count += unit_test_report("layer_norm_gain()", gain_to_read == gain->values, "gives the array of the first block");
  failure_count += unit_test_report("layer_norm_shift()", shift_to_read == shift->values, "gives the array of the second block");
  return failure_count + unit_test_report("the two blocks", !gain->is_without_effect && !shift->is_without_effect, "both have an effect on the loss");
}

/**
 * Check how many blocks there are for no array, for one that is too small, and for no LayerNorm.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 *
 * @return int
 *   How many checks failed.
 */
static int check_rooms(struct layer_norm *layer_norm) {
  size_t needed_count = layer_norm_list_parameters(layer_norm, NULL, 0);
  struct parameter_block blocks[3];
  memset(blocks, '#', sizeof(blocks));
  size_t small_count = layer_norm_list_parameters(layer_norm, blocks, 1);
  size_t missing_count = layer_norm_list_parameters(NULL, blocks, 3);
  bool is_untouched = (blocks[0].name[0] == '#' && blocks[1].name[0] == '#');
  size_t large_count = layer_norm_list_parameters(layer_norm, blocks, 3);
  int failure_count = unit_test_report("layer_norm_list_parameters()", needed_count == 2, "says for no array how many blocks it needs");
  failure_count += unit_test_report("layer_norm_list_parameters()", small_count == 0, "refuses an array for one block");
  failure_count += unit_test_report("layer_norm_list_parameters()", missing_count == 0, "gives 0 for no LayerNorm");
  failure_count += unit_test_report("layer_norm_list_parameters()", is_untouched, "leaves the array as it is then");
  return failure_count + unit_test_report("layer_norm_list_parameters()", large_count == 2 && blocks[2].name[0] == '#', "takes an array with more room");
}

/**
 * Check that a LayerNorm is set back to a gain of 1, with zeros for the rest.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm, whose numbers are lost.
 *
 * @return int
 *   How many checks failed.
 */
static int check_reset(struct layer_norm *layer_norm) {
  static const double ones[FEATURES] = {1.0, 1.0, 1.0};
  static const double zeros[FEATURES] = {0.0};
  struct layer_norm_arrays arrays = find_arrays(layer_norm);
  unit_test_mark_values(arrays.gain, FEATURES, sizeof(double));
  unit_test_mark_values(arrays.shift, FEATURES, sizeof(double));
  unit_test_mark_values(arrays.d_gain, FEATURES, sizeof(double));
  unit_test_mark_values(arrays.d_shift, FEATURES, sizeof(double));
  enum layer_norm_status status = layer_norm_reset(layer_norm);
  enum layer_norm_status missing_status = layer_norm_reset(NULL);
  int failure_count = unit_test_report("layer_norm_reset()", status == LAYER_NORM_OK, "takes a LayerNorm");
  failure_count += unit_test_report("layer_norm_reset()", missing_status == LAYER_NORM_BAD_ARGUMENT, "refuses no LayerNorm");
  failure_count += unit_test_identical("the gain of a LayerNorm that is set back", arrays.gain, ones, FEATURES);
  failure_count += unit_test_identical("the shift of a LayerNorm that is set back", arrays.shift, zeros, FEATURES);
  failure_count += unit_test_identical("the gradient of its gain", arrays.d_gain, zeros, FEATURES);
  return failure_count + unit_test_identical("the gradient of its shift", arrays.d_shift, zeros, FEATURES);
}

/** {@inheritdoc} */
int run_parameter_unit_tests(void) {
  struct layer_norm *layer_norm = create_plain_layer_norm(FEATURES);
  if (layer_norm == NULL) {
    return EXIT_FAILURE;
  }
  int failure_count = check_collection(layer_norm);
  failure_count += check_blocks(layer_norm);
  failure_count += check_rooms(layer_norm);
  failure_count += check_reset(layer_norm);
  layer_norm_destroy(&layer_norm);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
