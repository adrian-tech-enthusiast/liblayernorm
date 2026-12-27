/**
 * @file shared_memory_unit_tests.c
 * @brief The tests of calls whose arrays share memory.
 *
 * An array that a call writes may not share a value with another one: a result would be
 * written over a number that is still needed. Only the output of the forward pass can be the
 * input's own array. All arrays stand in one room here, those of the LayerNorm too, so each
 * one can begin inside each other one.
 */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <test.h>
#include "../include/layernorm.h"
#include "../src/layer.h"
#include "shared_memory_unit_tests.h"

/**
 * The number of features, and of rows. They are different, so that no size is right by
 * accident.
 */
#define FEATURES 3
#define ROWS 4

/**
 * The most arrays of one call.
 */
#define MOST_ARRAYS 7

/**
 * The values between the starts of two arrays in the room: more than two arrays need when one
 * begins at the last value of the other.
 */
#define PLACE_SIZE 32

/**
 * The number of values in the room.
 */
#define ROOM_SIZE (MOST_ARRAYS * PLACE_SIZE)

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * An array of a call.
 */
struct call_array {

  /**
   * What it is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number of its values.
   *
   * @var size_t size.
   */
  size_t size;
};

/**
 * A function, and the arrays of a call.
 */
struct array_call {

  /**
   * The name of the function.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Call the function with its arrays at these places.
   *
   * @var int (*run)(double *const *places).
   */
  int (*run)(double *const *places);

  /**
   * The arrays, first those that the function only reads.
   *
   * @var struct call_array arrays[MOST_ARRAYS].
   */
  struct call_array arrays[MOST_ARRAYS];

  /**
   * The number of arrays.
   *
   * @var size_t array_count.
   */
  size_t array_count;

  /**
   * The first array that the function writes.
   *
   * @var size_t first_written.
   */
  size_t first_written;
};

/**
 * Give a LayerNorm whose parameters stand in the room.
 *
 * @param double *gain
 *   The place of the gain.
 * @param double *shift
 *   The place of the shift.
 *
 * @return struct layer_norm
 *   The LayerNorm.
 */
static struct layer_norm layer_of(double *gain, double *shift) {
  return (struct layer_norm){.features = FEATURES, .most_rows = ROWS, .gain = gain, .shift = shift};
}

/**
 * Run the forward pass for one row.
 *
 * @param double *const *places
 *   The places of the input, the gain, the shift and the output.
 *
 * @return int
 *   What the function returned.
 */
static int run_forward(double *const *places) {
  struct layer_norm layer_norm = layer_of(places[1], places[2]);
  return layer_norm_forward(&layer_norm, places[0], places[3]);
}

/**
 * Run the forward pass for several rows.
 *
 * @param double *const *places
 *   The places of the input, the gain, the shift and the output.
 *
 * @return int
 *   What the function returned.
 */
static int run_forward_rows(double *const *places) {
  struct layer_norm layer_norm = layer_of(places[1], places[2]);
  return layer_norm_forward_rows(&layer_norm, places[0], places[3], ROWS);
}

/**
 * Give the arrays of a backward pass.
 *
 * @param double *const *places
 *   The places of the input, the output's gradient, the gain, the shift, and the three
 *   gradients.
 *
 * @return struct layer_norm_backward_pass
 *   The arrays.
 */
static struct layer_norm_backward_pass pass_of(double *const *places) {
  return (struct layer_norm_backward_pass){.input = places[0], .d_output = places[1], .d_input = places[4], .d_gain = places[5], .d_shift = places[6]};
}

/**
 * Run the backward pass for one row.
 *
 * @param double *const *places
 *   The places, as pass_of() takes them.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward(double *const *places) {
  struct layer_norm layer_norm = layer_of(places[2], places[3]);
  struct layer_norm_backward_pass pass = pass_of(places);
  return layer_norm_backward(&layer_norm, &pass);
}

/**
 * Run the backward pass for several rows.
 *
 * @param double *const *places
 *   The places, as pass_of() takes them.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward_rows(double *const *places) {
  struct layer_norm layer_norm = layer_of(places[2], places[3]);
  struct layer_norm_backward_pass pass = pass_of(places);
  return layer_norm_backward_rows(&layer_norm, &pass, ROWS);
}

/**
 * The calls.
 */
static const struct array_call calls[] = {
  {"layer_norm_forward()", run_forward, {{"the input", FEATURES}, {"the gain", FEATURES}, {"the shift", FEATURES}, {"the output", FEATURES}}, 4, 3},
  {"layer_norm_forward_rows()", run_forward_rows, {{"the input", ROWS * FEATURES}, {"the gain", FEATURES}, {"the shift", FEATURES}, {"the output", ROWS * FEATURES}}, 4, 3},
  {"layer_norm_backward()", run_backward, {{"the input", FEATURES}, {"d_output", FEATURES}, {"the gain", FEATURES}, {"the shift", FEATURES}, {"d_input", FEATURES}, {"d_gain", FEATURES}, {"d_shift", FEATURES}}, 7, 4},
  {"layer_norm_backward_rows()", run_backward_rows, {{"the input", ROWS * FEATURES}, {"d_output", ROWS * FEATURES}, {"the gain", FEATURES}, {"the shift", FEATURES}, {"d_input", ROWS * FEATURES}, {"d_gain", FEATURES}, {"d_shift", FEATURES}}, 7, 4},
};

/**
 * Give each array a place of its own, far from the others, and fill the room.
 *
 * @param double *room
 *   The room, ROOM_SIZE values.
 * @param double **places
 *   The places, MOST_ARRAYS of them.
 */
static void place_apart(double *room, double **places) {
  for (int i = 0; i < ROOM_SIZE; i++) {
    room[i] = 1.0 + (0.25 * i);
  }
  for (size_t i = 0; i < MOST_ARRAYS; i++) {
    places[i] = &room[i * PLACE_SIZE];
  }
}

/**
 * Tell whether a call is refused, and leaves every value as it is.
 *
 * @param const struct array_call *call
 *   The call.
 * @param const double *room
 *   The room, with all arrays.
 * @param double *const *places
 *   The places of the arrays.
 *
 * @return int
 *   1 when it does; otherwise 0.
 */
static int is_refused(const struct array_call *call, const double *room, double *const *places) {
  double before[ROOM_SIZE];
  memcpy(before, room, sizeof(before));
  int status = call->run(places);
  int change_count = 0;
  for (int i = 0; i < ROOM_SIZE; i++) {
    change_count += room[i] != before[i];
  }
  return status == 1 && change_count == 0;
}

/**
 * Check that two arrays of a call can't share memory: with the first one at the second value of
 * the second one, and the other way around, and with one value in common in both orders. The
 * same start is refused too, but for the input and the output of a forward pass.
 *
 * @param const struct array_call *call
 *   The call.
 * @param size_t written
 *   An array that the call writes.
 * @param size_t other
 *   An array before it.
 *
 * @return int
 *   How many checks failed.
 */
static int check_pair(const struct array_call *call, size_t written, size_t other) {
  double room[ROOM_SIZE];
  double *places[MOST_ARRAYS];
  int is_in_place = call->array_count == 4 && other == 0;
  place_apart(room, places);
  places[written] = places[other];
  int right_count = is_refused(call, room, places) == 1 - is_in_place;
  const size_t distances[] = {1, call->arrays[other].size - 1};
  for (size_t i = 0; i < 2; i++) {
    place_apart(room, places);
    places[written] = &places[other][distances[i]];
    right_count += is_refused(call, room, places);
  }
  const size_t distances_back[] = {1, call->arrays[written].size - 1};
  for (size_t i = 0; i < 2; i++) {
    place_apart(room, places);
    places[other] = &places[written][distances_back[i]];
    right_count += is_refused(call, room, places);
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s %s in the place of %s, and refuses each other common value", (is_in_place == 1) ? "takes" : "refuses", call->arrays[written].name, call->arrays[other].name);  // The room is enough for each name.
  return unit_test_report(call->name, right_count == 5, name);
}

/**
 * Check that two arrays of a call can stand side by side, in both orders.
 *
 * @param const struct array_call *call
 *   The call.
 * @param size_t written
 *   An array that the call writes.
 * @param size_t other
 *   An array before it.
 *
 * @return int
 *   How many checks failed.
 */
static int check_neighbours(const struct array_call *call, size_t written, size_t other) {
  double room[ROOM_SIZE];
  double *places[MOST_ARRAYS];
  place_apart(room, places);
  places[written] = &places[other][call->arrays[other].size];
  int status_behind = call->run(places);
  place_apart(room, places);
  places[other] = &places[written][call->arrays[written].size];
  int status_before = call->run(places);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "takes %s and %s side by side", call->arrays[written].name, call->arrays[other].name);  // The room is enough for each name.
  return unit_test_report(call->name, status_behind == 0 && status_before == 0, name);
}

/**
 * Check a call that reads two arrays at one place: nothing is written there.
 *
 * @param const struct array_call *call
 *   The call.
 *
 * @return int
 *   How many checks failed.
 */
static int check_shared_reading(const struct array_call *call) {
  double room[ROOM_SIZE];
  double *places[MOST_ARRAYS];
  place_apart(room, places);
  places[1] = places[0];
  int status = call->run(places);
  return unit_test_report(call->name, status == 0, "takes one place for two arrays that it only reads");
}

/**
 * Check that the forward pass gives the same bits with one array for the input and the output.
 *
 * @return int
 *   How many checks failed.
 */
static int check_same_place(void) {
  double room[ROOM_SIZE];
  double *places[MOST_ARRAYS];
  place_apart(room, places);
  double expected[ROWS * FEATURES];
  struct layer_norm layer_norm = layer_of(places[1], places[2]);
  int status = layer_norm_forward_rows(&layer_norm, places[0], expected, ROWS);
  status += layer_norm_forward_rows(&layer_norm, places[0], places[0], ROWS);
  int failure_count = unit_test_report("layer_norm_forward_rows()", status == 0, "takes the input's own array for the output");
  return failure_count + unit_test_identical("the output in the place of the input", places[0], expected, ROWS * FEATURES);
}

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  int failure_count = check_same_place();
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    const struct array_call *call = &calls[i];
    for (size_t written = call->first_written; written < call->array_count; written++) {
      for (size_t other = 0; other < written; other++) {
        failure_count += check_pair(call, written, other);
        failure_count += check_neighbours(call, written, other);
      }
    }
    failure_count += check_shared_reading(call);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
