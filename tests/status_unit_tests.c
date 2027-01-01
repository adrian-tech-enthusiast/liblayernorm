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
 * @file status_unit_tests.c
 * @brief The tests of the sentences for the statuses.
 */

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/layernorm_status_codes.h"
#include "status_unit_tests.h"

/**
 * A status and its sentence.
 */
struct status_test {

  /**
   * What it is, for the line of the check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The status.
   *
   * @var enum layer_norm_status status.
   */
  enum layer_norm_status status;

  /**
   * Its sentence.
   *
   * @var const char *expected.
   */
  const char *expected;
};

/**
 * Every status, and the numbers right before and behind them, which are none.
 */
static const struct status_test status_tests[] = {
  {"the sentence for LAYER_NORM_OK", LAYER_NORM_OK, "It is done."},
  {"the sentence for LAYER_NORM_BAD_ARGUMENT", LAYER_NORM_BAD_ARGUMENT, "A pointer is NULL, a count is 0, or two arrays share memory."},
  {"the sentence for LAYER_NORM_NO_MEMORY", LAYER_NORM_NO_MEMORY, "There is no memory for the LayerNorm."},
  {"the sentence for LAYER_NORM_TOO_LARGE", LAYER_NORM_TOO_LARGE, "An array with so many numbers is too large."},
  {"the sentence for the number behind them", (enum layer_norm_status)(LAYER_NORM_TOO_LARGE + 1), "This isn't a status of liblayernorm."},
  {"the sentence for the number before them", (enum layer_norm_status)-1, "This isn't a status of liblayernorm."},
};

/** {@inheritdoc} */
int run_status_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(status_tests) / sizeof(status_tests[0]); i++) {
    const char *text = layer_norm_status_text(status_tests[i].status);
    failure_count += unit_test_text(status_tests[i].name, text, status_tests[i].expected);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
