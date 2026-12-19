#include <stdlib.h>
#include "layernorm_unit_tests.h"

/**
 * Main Unit Testing controller function.
 *
 * @return int
 *   EXIT_SUCCESS when every test passed, otherwise EXIT_FAILURE.
 */
int main(void) {
  if (run_layer_norm_unit_tests() != EXIT_SUCCESS) {
    // Unit tests failed.
    return EXIT_FAILURE;
  }
  // Unit tests succeeded.
  return EXIT_SUCCESS;
}
