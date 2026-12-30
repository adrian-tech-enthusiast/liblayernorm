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
 * @brief A LayerNorm: its memory, the start of its gain and its shift, and the access to both.
 */

#include <float.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator.h>
#include <num.h>
#include "../include/layernorm.h"
#include "layer.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "liblayernorm needs an int of 32 bits: it counts the features and the rows");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "liblayernorm needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/** {@inheritdoc} */
size_t layer_norm_internal_find_most_rows(size_t features) {
  return SIZE_MAX / sizeof(double) / features;
}

/** {@inheritdoc} */
int layer_norm_internal_can_take_rows(const struct layer_norm *layer_norm, int rows) {
  return rows >= 1 && (size_t)rows <= layer_norm->most_rows;
}

/**
 * Set the gains to 1 and the shifts to 0: the start of Ba, Kiros and Hinton, section 6.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm.
 */
static void start_parameters(struct layer_norm *layer_norm) {
  size_t features = (size_t)layer_norm->features;
  num_fill(1.0, layer_norm->gain, features);
  num_fill(0.0, layer_norm->shift, features);
}

/** {@inheritdoc} */
struct layer_norm* layer_norm_create(int features) {
  if (features <= 0) {
    return NULL;
  }
  struct layer_norm *layer_norm = allocator_allocate(1, sizeof(*layer_norm));
  if (layer_norm == NULL) {
    return NULL;
  }
  layer_norm->features = features;
  layer_norm->most_rows = layer_norm_internal_find_most_rows((size_t)features);

  // The allocator refuses a size that no size_t can hold.
  layer_norm->gain = allocator_allocate((size_t)features, sizeof(double));
  layer_norm->shift = allocator_allocate((size_t)features, sizeof(double));
  if (layer_norm->gain == NULL || layer_norm->shift == NULL) {
    layer_norm_destroy(layer_norm);
    return NULL;
  }
  start_parameters(layer_norm);
  return layer_norm;
}

/** {@inheritdoc} */
void layer_norm_destroy(struct layer_norm *layer_norm) {
  if (layer_norm == NULL) {
    return;
  }
  allocator_free(layer_norm->gain);
  allocator_free(layer_norm->shift);
  allocator_free(layer_norm);
}

/** {@inheritdoc} */
int layer_norm_features(const struct layer_norm *layer_norm) {
  return (layer_norm == NULL) ? 0 : layer_norm->features;
}

/** {@inheritdoc} */
double* layer_norm_gain(const struct layer_norm *layer_norm) {
  return (layer_norm == NULL) ? NULL : layer_norm->gain;
}

/** {@inheritdoc} */
double* layer_norm_shift(const struct layer_norm *layer_norm) {
  return (layer_norm == NULL) ? NULL : layer_norm->shift;
}
