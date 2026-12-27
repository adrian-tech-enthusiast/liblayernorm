/**
 * @file test_layer_norms.c
 * @brief LayerNorms for the tests.
 */

#include <stddef.h>
#include <string.h>
#include <test.h>
#include "test_layer_norms.h"

/** {@inheritdoc} */
struct layer_norm *create_plain_layer_norm(int features) {
  struct layer_norm *layer_norm = layer_norm_create(features);
  const double *gain = layer_norm_gain(layer_norm);
  const double *shift = layer_norm_shift(layer_norm);
  if (gain == NULL || shift == NULL) {
    layer_norm_destroy(layer_norm);
    (void)unit_test_report("layer_norm_create()", 0, "gives a small LayerNorm with a gain and a shift");  // The caller counts it: it gets no LayerNorm.
    return NULL;
  }
  return layer_norm;
}

/** {@inheritdoc} */
struct layer_norm *create_test_layer_norm(int features, const double *gain, const double *shift) {
  struct layer_norm *layer_norm = create_plain_layer_norm(features);
  if (layer_norm == NULL) {
    return NULL;
  }
  size_t size = (size_t)features * sizeof(double);
  double *own_gain = layer_norm_gain(layer_norm);
  double *own_shift = layer_norm_shift(layer_norm);
  memcpy(own_gain, gain, size);
  memcpy(own_shift, shift, size);
  return layer_norm;
}
