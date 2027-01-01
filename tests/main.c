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
 * @file main.c
 * @brief The unit tests of liblayernorm.
 */

#include <allocator_counter_groups.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "creation_unit_tests.h"
#include "difference_unit_tests.h"
#include "known_answer_unit_tests.h"
#include "number_unit_tests.h"
#include "parameter_unit_tests.h"
#include "refusal_unit_tests.h"
#include "shared_memory_unit_tests.h"
#include "status_unit_tests.h"

/**
 * Run every group. A group that leaves a block of memory or an open file fails.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  static const struct unit_test_group groups[] = {
    {"a new LayerNorm", run_creation_unit_tests, NULL},
    {"the list of the parameters, and setting them back", run_parameter_unit_tests, NULL},
    {"the sentence for each status", run_status_unit_tests, NULL},
    {"results that were calculated by hand", run_known_answer_unit_tests, NULL},
    {"gradients and finite differences", run_difference_unit_tests, NULL},
    {"far rows, equal values, NaN and infinities", run_number_unit_tests, NULL},
    {"what the functions refuse", run_refusal_unit_tests, NULL},
    {"arrays that share memory", run_shared_memory_unit_tests, NULL},
    {"missing memory", run_allocation_unit_tests, NULL},
  };
  return allocator_counter_run_groups(groups, sizeof(groups) / sizeof(groups[0]));
}
