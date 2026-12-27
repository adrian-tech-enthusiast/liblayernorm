/**
 * @file forward.c
 * @brief The forward pass, for one row and for many.
 */

#include <stddef.h>
#include "../include/layernorm.h"
#include "statistics.h"

/**
 * Normalize one row, scale it by the gain and add the shift: formula 15 of Ba, Kiros and
 * Hinton. The caller has checked the pointers.
 *
 * @param const struct layer_norm *layer_norm
 *   The LayerNorm.
 * @param const double *input
 *   The row's input, one value per feature.
 * @param double *output
 *   The row's output, one value per feature.
 */
static void normalize_row(const struct layer_norm *layer_norm, const double *input, double *output) {
  struct row_statistics statistics = layer_norm_find_statistics(input, layer_norm->features);
  for (int i = 0; i < layer_norm->features; i++) {
    double deviation = input[i] - statistics.mean;
    double normalized = deviation * statistics.reciprocal_deviation;
    double scaled = layer_norm->gain[i] * normalized;
    output[i] = scaled + layer_norm->shift[i];
  }
}

/** {@inheritdoc} */
int layer_norm_forward(const struct layer_norm *layer_norm, const double *input, double *output) {
  if (layer_norm == NULL || input == NULL || output == NULL) {
    return 1;
  }
  normalize_row(layer_norm, input, output);
  return 0;
}

/** {@inheritdoc} */
int layer_norm_forward_rows(const struct layer_norm *layer_norm, const double *input, double *output, int rows) {
  if (layer_norm == NULL || input == NULL || output == NULL) {
    return 1;
  }
  if (rows < 1) {
    return 1;
  }
  for (int t = 0; t < rows; t++) {
    size_t row_start = (size_t)t * (size_t)layer_norm->features;
    normalize_row(layer_norm, &input[row_start], &output[row_start]);
  }
  return 0;
}
