#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include <allocator_counter.h>
#include "../include/layernorm.h"

/**
 * Prints whether the library refused a call.
 *
 * The line goes to the standard error, where the messages of a library go too. On
 * the standard output it could be written over one of them, because each stream
 * has its own place in the file.
 *
 * @param const char *name
 *   What the call is.
 * @param int is_refused
 *   1 when it was refused, otherwise 0.
 */
static void print_refusal(const char *name, int is_refused) {
  fprintf(stderr, "%s: %s\n", name, (is_refused == 1) ? "refused" : "accepted");
}

/**
 * Prints whether the library refused to create a LayerNorm, and frees one that it
 * created.
 *
 * @param const char *name
 *   What the call is.
 * @param struct layer_norm *layer_norm
 *   What the call gave.
 */
static void print_creation(const char *name, struct layer_norm *layer_norm) {
  print_refusal(name, layer_norm == NULL);
  layer_norm_destroy(layer_norm);
}

/**
 * Asks for a LayerNorm with each argument that is refused, and then without memory.
 *
 * @param struct allocator_counter *counter
 *   The counter behind the allocator.
 */
static void refuse_creation(struct allocator_counter *counter) {
  struct layer_norm *layer_norm = layer_norm_create(0);
  print_creation("layer_norm_create() for no features", layer_norm);
  layer_norm = layer_norm_create(-1);
  print_creation("layer_norm_create() for a negative number of features", layer_norm);

  // The first allocation fails with all that follow, and then only the last one.
  allocator_counter_fail_from(counter, 1);
  layer_norm = layer_norm_create(2);
  allocator_counter_fail_none(counter);
  print_creation("layer_norm_create() without any memory", layer_norm);
  allocator_counter_fail_once(counter, 3);
  layer_norm = layer_norm_create(2);
  allocator_counter_fail_none(counter);
  print_creation("layer_norm_create() without memory for the last block", layer_norm);
}

/**
 * Calls both forward functions with each argument that is refused.
 *
 * @param const struct layer_norm *layer_norm
 *   A LayerNorm of two features.
 */
static void refuse_forward(const struct layer_norm *layer_norm) {
  const double values[] = {1.0, 2.0};
  double output[] = {0.0, 0.0};
  int status = layer_norm_forward(NULL, values, output);
  print_refusal("layer_norm_forward() without a LayerNorm", status);
  status = layer_norm_forward(layer_norm, NULL, output);
  print_refusal("layer_norm_forward() without an input", status);
  status = layer_norm_forward(layer_norm, values, NULL);
  print_refusal("layer_norm_forward() without an output", status);
  status = layer_norm_forward_rows(NULL, values, output, 1);
  print_refusal("layer_norm_forward_rows() without a LayerNorm", status);
  status = layer_norm_forward_rows(layer_norm, NULL, output, 1);
  print_refusal("layer_norm_forward_rows() without an input", status);
  status = layer_norm_forward_rows(layer_norm, values, NULL, 1);
  print_refusal("layer_norm_forward_rows() without an output", status);
  status = layer_norm_forward_rows(layer_norm, values, output, 0);
  print_refusal("layer_norm_forward_rows() for no rows", status);
}

/**
 * Calls layer_norm_backward() without each of its arguments.
 *
 * @param const struct layer_norm *layer_norm
 *   A LayerNorm of two features.
 */
static void refuse_backward(const struct layer_norm *layer_norm) {
  const double values[] = {1.0, 2.0};
  double d_gain[] = {0.0, 0.0};
  double d_shift[] = {0.0, 0.0};
  double d_input[] = {0.0, 0.0};
  int status = layer_norm_backward(NULL, values, values, d_gain, d_shift, d_input);
  print_refusal("layer_norm_backward() without a LayerNorm", status);
  status = layer_norm_backward(layer_norm, NULL, values, d_gain, d_shift, d_input);
  print_refusal("layer_norm_backward() without an input", status);
  status = layer_norm_backward(layer_norm, values, NULL, d_gain, d_shift, d_input);
  print_refusal("layer_norm_backward() without the output's gradient", status);
  status = layer_norm_backward(layer_norm, values, values, NULL, d_shift, d_input);
  print_refusal("layer_norm_backward() without a place for the gain's gradient", status);
  status = layer_norm_backward(layer_norm, values, values, d_gain, NULL, d_input);
  print_refusal("layer_norm_backward() without a place for the shift's gradient", status);
  status = layer_norm_backward(layer_norm, values, values, d_gain, d_shift, NULL);
  print_refusal("layer_norm_backward() without a place for the input's gradient", status);
}

/**
 * Calls layer_norm_backward_rows() with each argument that is refused.
 *
 * @param const struct layer_norm *layer_norm
 *   A LayerNorm of two features.
 */
static void refuse_backward_rows(const struct layer_norm *layer_norm) {
  const double values[] = {1.0, 2.0};
  double d_gain[] = {0.0, 0.0};
  double d_shift[] = {0.0, 0.0};
  double d_input[] = {0.0, 0.0};
  double gain_scratch[] = {0.0, 0.0};
  double shift_scratch[] = {0.0, 0.0};
  int status = layer_norm_backward_rows(NULL, values, values, d_gain, d_shift, d_input, gain_scratch, shift_scratch, 1);
  print_refusal("layer_norm_backward_rows() without a LayerNorm", status);
  status = layer_norm_backward_rows(layer_norm, NULL, values, d_gain, d_shift, d_input, gain_scratch, shift_scratch, 1);
  print_refusal("layer_norm_backward_rows() without an input", status);
  status = layer_norm_backward_rows(layer_norm, values, NULL, d_gain, d_shift, d_input, gain_scratch, shift_scratch, 1);
  print_refusal("layer_norm_backward_rows() without the output's gradient", status);
  status = layer_norm_backward_rows(layer_norm, values, values, NULL, d_shift, d_input, gain_scratch, shift_scratch, 1);
  print_refusal("layer_norm_backward_rows() without a place for the gain's gradient", status);
  status = layer_norm_backward_rows(layer_norm, values, values, d_gain, NULL, d_input, gain_scratch, shift_scratch, 1);
  print_refusal("layer_norm_backward_rows() without a place for the shift's gradient", status);
  status = layer_norm_backward_rows(layer_norm, values, values, d_gain, d_shift, NULL, gain_scratch, shift_scratch, 1);
  print_refusal("layer_norm_backward_rows() without a place for the input's gradient", status);
  status = layer_norm_backward_rows(layer_norm, values, values, d_gain, d_shift, d_input, NULL, shift_scratch, 1);
  print_refusal("layer_norm_backward_rows() without the scratch for the gain", status);
  status = layer_norm_backward_rows(layer_norm, values, values, d_gain, d_shift, d_input, gain_scratch, NULL, 1);
  print_refusal("layer_norm_backward_rows() without the scratch for the shift", status);
  status = layer_norm_backward_rows(layer_norm, values, values, d_gain, d_shift, d_input, gain_scratch, shift_scratch, 0);
  print_refusal("layer_norm_backward_rows() for no rows", status);
}

/**
 * Calls every other function with each argument that is refused.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when there is no LayerNorm to call them with.
 */
static int refuse_calls(void) {
  struct layer_norm *layer_norm = layer_norm_create(2);
  if (layer_norm == NULL) {
    return EXIT_FAILURE;
  }
  refuse_forward(layer_norm);
  refuse_backward(layer_norm);
  refuse_backward_rows(layer_norm);
  layer_norm_destroy(layer_norm);

  const double *values = layer_norm_gain(NULL);
  print_refusal("layer_norm_gain() without a LayerNorm", values == NULL);
  values = layer_norm_shift(NULL);
  print_refusal("layer_norm_shift() without a LayerNorm", values == NULL);
  return EXIT_SUCCESS;
}

/**
 * Makes every call that the library must refuse, and prints whether it was
 * refused.
 *
 * The standard error goes where the standard output goes, and what comes there is
 * compared with tests/expected/refusals.txt. So a message of the library is seen,
 * wherever it was printed.
 *
 * @return int
 *   EXIT_SUCCESS, or EXIT_FAILURE when the test can't start.
 */
int main(void) {
  static struct allocator_counter counter;
  const FILE *errors = freopen("/dev/stdout", "a", stderr);
  if (errors == NULL || allocator_counter_start(&counter, NULL) != 0) {
    return EXIT_FAILURE;
  }
  const struct allocator counting_allocator = allocator_counter_functions(&counter);
  if (allocator_set(&counting_allocator) != 0) {
    return EXIT_FAILURE;
  }
  refuse_creation(&counter);
  return refuse_calls();
}
