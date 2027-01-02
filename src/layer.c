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
 * @file layer.c
 * @brief The life of a LayerNorm, its first values, and the way to its parameters.
 */

#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator.h>
#include <allocator_arrays.h>
#include <allocator_size.h>
#include <num.h>
#include <parameter.h>
#include "../include/layernorm.h"
#include "layer.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise stops here with the
 * message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "liblayernorm needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * The most numbers that an array can have. Each pass asks for its rows, so their limit is
 * calculated once, when the LayerNorm is made.
 */
#define MOST_VALUES ((size_t)PTRDIFF_MAX / sizeof(double))

/**
 * How many arrays a LayerNorm has.
 */
#define ARRAY_COUNT 4

/** {@inheritdoc} */
enum layer_norm_status layer_norm_internal_check_rows(const struct layer_norm *layer_norm, size_t row_count) {
  if (row_count == 0) {
    return LAYER_NORM_BAD_ARGUMENT;
  }
  return (row_count <= layer_norm->most_rows) ? LAYER_NORM_OK : LAYER_NORM_TOO_LARGE;
}

/**
 * List the arrays of a LayerNorm with their sizes. Whatever is done with all of them goes through
 * this list, so another array needs one line here.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm, whose number of features is set.
 * @param struct allocator_array arrays_out[static ARRAY_COUNT]
 *   Receives the list.
 */
static void list_arrays(struct layer_norm *layer_norm, struct allocator_array arrays_out[static ARRAY_COUNT]) {
  size_t features = layer_norm->features;
  arrays_out[0] = (struct allocator_array){.doubles = &layer_norm->gain, .count = features};
  arrays_out[1] = (struct allocator_array){.doubles = &layer_norm->shift, .count = features};
  arrays_out[2] = (struct allocator_array){.doubles = &layer_norm->gain_gradient, .count = features};
  arrays_out[3] = (struct allocator_array){.doubles = &layer_norm->shift_gradient, .count = features};
}

/**
 * Get the memory of a LayerNorm.
 *
 * @param size_t features
 *   How many numbers a row has, at least 1 and at most MOST_VALUES.
 *
 * @return struct layer_norm*
 *   The LayerNorm, with every number 0, or NULL when there is no memory.
 */
static struct layer_norm* get_memory(size_t features) {
  struct layer_norm *layer_norm = allocator_allocate_zeroed(1, sizeof(*layer_norm));
  if (layer_norm == NULL) {
    return NULL;
  }
  layer_norm->features = features;
  layer_norm->most_rows = MOST_VALUES / features;
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(layer_norm, arrays);
  enum allocator_status status = allocator_create_arrays(arrays, ARRAY_COUNT);
  if (status != ALLOCATOR_OK) {
    layer_norm_destroy(&layer_norm);
  }
  return layer_norm;
}

/**
 * Set every number to 0, and the gain to 1.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 */
static void set_first_values(struct layer_norm *layer_norm) {
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(layer_norm, arrays);
  for (size_t i = 0; i < ARRAY_COUNT; i++) {
    num_clear(*arrays[i].doubles, arrays[i].count);
  }
  num_fill(1.0, layer_norm->gain, layer_norm->features);
}

/** {@inheritdoc} */
enum layer_norm_status layer_norm_create(size_t features, struct layer_norm **layer_norm_out) {
  if (layer_norm_out == NULL) {
    return LAYER_NORM_BAD_ARGUMENT;
  }
  *layer_norm_out = NULL;
  if (features == 0) {
    return LAYER_NORM_BAD_ARGUMENT;
  }
  if (!allocator_is_possible(features, sizeof(double))) {
    return LAYER_NORM_TOO_LARGE;
  }
  struct layer_norm *layer_norm = get_memory(features);
  if (layer_norm == NULL) {
    return LAYER_NORM_NO_MEMORY;
  }
  set_first_values(layer_norm);
  *layer_norm_out = layer_norm;
  return LAYER_NORM_OK;
}

/** {@inheritdoc} */
void layer_norm_destroy(struct layer_norm **layer_norm) {
  if (layer_norm == NULL || *layer_norm == NULL) {
    return;
  }
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(*layer_norm, arrays);
  allocator_free_arrays(arrays, ARRAY_COUNT);
  allocator_free(*layer_norm);
  *layer_norm = NULL;
}

/** {@inheritdoc} */
enum layer_norm_status layer_norm_reset(struct layer_norm *layer_norm) {
  if (layer_norm == NULL) {
    return LAYER_NORM_BAD_ARGUMENT;
  }
  set_first_values(layer_norm);
  return LAYER_NORM_OK;
}

/** {@inheritdoc} */
void layer_norm_internal_collect_parameters(struct parameter_collector *collector, void *context) {
  const struct layer_norm *layer_norm = context;
  const struct parameter_block gain = {.name = "gain", .values = layer_norm->gain, .gradient = layer_norm->gain_gradient, .count = layer_norm->features};
  const struct parameter_block shift = {.name = "shift", .values = layer_norm->shift, .gradient = layer_norm->shift_gradient, .count = layer_norm->features};
  parameter_collect_block(collector, &gain);
  parameter_collect_block(collector, &shift);
}

/** {@inheritdoc} */
size_t layer_norm_list_parameters(struct layer_norm *layer_norm, struct parameter_block *blocks_out, size_t room) {
  return parameter_fill_list(layer_norm_internal_collect_parameters, layer_norm, blocks_out, room);
}

/** {@inheritdoc} */
size_t layer_norm_features(const struct layer_norm *layer_norm) {
  return (layer_norm == NULL) ? 0 : layer_norm->features;
}

/** {@inheritdoc} */
const double* layer_norm_gain(const struct layer_norm *layer_norm) {
  return (layer_norm == NULL) ? NULL : layer_norm->gain;
}

/** {@inheritdoc} */
const double* layer_norm_shift(const struct layer_norm *layer_norm) {
  return (layer_norm == NULL) ? NULL : layer_norm->shift;
}
