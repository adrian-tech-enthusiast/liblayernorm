/**
 * @file test_layer_norms.h
 * @brief LayerNorms for the tests.
 */

#ifndef TEST_LAYER_NORMS_H
#define TEST_LAYER_NORMS_H

#include "../include/layernorm.h"

/**
 * Create a LayerNorm as layer_norm_create() makes it, and look at the places of its gain and
 * its shift: a test that writes to them doesn't have to ask again.
 *
 * @param int features
 *   The number of features.
 *
 * @return struct layer_norm*
 *   The LayerNorm, which layer_norm_destroy() frees. NULL when the memory or a place is
 *   missing, and a failed check says so.
 */
struct layer_norm* create_plain_layer_norm(int features);

/**
 * Create a LayerNorm with this gain and this shift.
 *
 * @param int features
 *   The number of features.
 * @param const double *gain
 *   The gain, one value per feature.
 * @param const double *shift
 *   The shift, one value per feature.
 *
 * @return struct layer_norm*
 *   The LayerNorm, as create_plain_layer_norm() gives it.
 */
struct layer_norm* create_test_layer_norm(int features, const double *gain, const double *shift);

#endif // TEST_LAYER_NORMS_H
