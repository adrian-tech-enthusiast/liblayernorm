/**
 * @file main.c
 * @brief The unit tests of liblayernorm.
 */

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "allocation_unit_tests.h"
#include "creation_unit_tests.h"
#include "difference_unit_tests.h"
#include "known_answer_unit_tests.h"
#include "number_unit_tests.h"
#include "refusal_unit_tests.h"
#include "shared_memory_unit_tests.h"

/**
 * Run every group. A group that leaves a block of memory or an open file fails.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  if (allocator_counter_install(counter) != 0) {
    (void)unit_test_report("the counter", 0, "stands before malloc()");  // The program ends with a failure anyway.
    return EXIT_FAILURE;
  }
  static const struct unit_test_group groups[] = {
    {"a new LayerNorm", run_creation_unit_tests},
    {"results that were calculated by hand", run_known_answer_unit_tests},
    {"gradients and finite differences", run_difference_unit_tests},
    {"far rows, equal values, NaN and infinities", run_number_unit_tests},
    {"what the functions refuse", run_refusal_unit_tests},
    {"arrays that share memory", run_shared_memory_unit_tests},
    {"missing memory", run_allocation_unit_tests},
  };
  return unit_test_run_groups(groups, sizeof(groups) / sizeof(groups[0]), allocator_counter_blocks_of_context, counter);
}
