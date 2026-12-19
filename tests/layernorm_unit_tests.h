#ifndef LAYERNORM_UNIT_TESTS_H
#define LAYERNORM_UNIT_TESTS_H

/**
 * Runs the unit tests of the LayerNorm.
 *
 * The tests cover the create validation and the standard initialization, the
 * forward pass with hand-computed known answers, the backward pass with
 * hand-computed gradients and with finite differences of the sum of the
 * outputs, the rows forward and backward with hand-computed known answers,
 * finite differences and their argument validation, and the validation of
 * the arguments.
 *
 * @return int
 *   Returns EXIT_SUCCESS if every check passes, otherwise EXIT_FAILURE.
 */
int run_layer_norm_unit_tests(void);

#endif // LAYERNORM_UNIT_TESTS_H
