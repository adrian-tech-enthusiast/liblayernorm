# Upgrading liblayernorm

What a program has to change for each new major version of liblayernorm, with the newest first.

## From version 3 to version 4

The compiler reports each call that has to change, apart from the ones in the next table. The
outputs and the gradients have the same bits as before, apart from the rows at the end of that table.

| Version 3 | Version 4 |
|---|---|
| `layer_norm = layer_norm_create(features);`, and the look at `NULL` | `status = layer_norm_create(features, &layer_norm);` |
| `layer_norm_destroy(layer_norm);` | `layer_norm_destroy(&layer_norm);`, which sets `layer_norm` to `NULL` |
| `layer_norm_forward(layer_norm, input, output)` | `layer_norm_forward(layer_norm, &pass)`, with `struct layer_norm_forward_pass pass = {.input = input, .output = output, .row_count = 1};` |
| `layer_norm_forward_rows(layer_norm, input, output, rows)` | the same, with `.row_count = rows` |
| `layer_norm_backward_rows(layer_norm, &pass, rows)` | `layer_norm_backward(layer_norm, &pass)`, with `.row_count = rows` in the pass |
| `.d_gain` and `.d_shift` in the pass | nothing: the LayerNorm has both arrays itself, and the list of its parameters gives them |
| `layer_norm_gain(layer_norm)` and `layer_norm_shift(layer_norm)`, to change them | the block `gain` and the block `shift` of `layer_norm_list_parameters(layer_norm, blocks, 2)`. The two functions give a `const double *` now |
| loops that set the gain to 1 and the shift to 0 again | `layer_norm_reset(layer_norm)` |
| `-llayernorm -lallocator -lm` | `-llayernorm -lparameter -lallocator -lm` |

**Look at these yourself,** because the compiler says nothing:

| Call | Version 3 | Version 4 |
|---|---|---|
| `layer_norm_backward(layer_norm, &pass)` for a single row | had no number of rows | needs `.row_count = 1`; without it, the status is `LAYER_NORM_BAD_ARGUMENT` |
| a forward pass whose output is the array of the input | was done, and the backward pass got a wrong input without a word | gives `LAYER_NORM_BAD_ARGUMENT`. Give the output an array of its own |
| a comparison of an answer with 1 | found each refusal | finds only `LAYER_NORM_BAD_ARGUMENT`. Compare with `LAYER_NORM_OK` |
| two threads that train one LayerNorm | worked, each with gradients of its own | mix their gradients, which stand in the LayerNorm now. Give each thread a LayerNorm |
| a row of equal numbers whose sum is above `DBL_MAX`, such as 7 times `1.1e300` | gave NaN for its output and for the gradients of its input and of the gain | gives what a row of zeros gives: the shift, a gradient of 0 for the gain, and the same gradient for its input |
| a row of more than a million equal numbers | seldom found a deviation that isn't 0, and gave a gradient of the input of nearly 0: 1,187,068 times `0x1.d2dfd6b781044p+387` did | gives the gradient that a row of zeros gives |
| a row of more than 90 million equal numbers | could leave a rest before the gain: 500,000,003 times `1e12 + 0.1` gave -0.012 | gives exactly 0 before the gain |

`-Wmissing-field-initializers`, which is part of `-Wextra`, doesn't report a pass without its
`.row_count` either, because its fields have names. The first call does, with its status.

Build your program again, also when it calls nothing that has changed: it asks for the file
`liblayernorm.so.4` then, and one that was built with version 4 never starts with another main
version.

Version 4 needs version 4 of [liballocator](https://github.com/adrian-tech-enthusiast/liballocator)
and version 1 of [libparameter](https://github.com/adrian-tech-enthusiast/libparameter).

## From version 2 to version 3

The compiler reports each use of a field that is gone, and each call with other arguments.

| Version 2 | Version 3 |
|---|---|
| `layer_norm_backward(layer_norm, input, d_output, d_gain, d_shift, d_input)` | `layer_norm_backward(layer_norm, &pass)`, with `struct layer_norm_backward_pass pass = {.input = input, .d_output = d_output, .d_input = d_input, .d_gain = d_gain, .d_shift = d_shift};` |
| `layer_norm_backward_rows(layer_norm, input, d_output, d_gain, d_shift, d_input, d_gain_scratch, d_shift_scratch, rows)` | `layer_norm_backward_rows(layer_norm, &pass, rows)`, with the same struct. The two scratch arrays are gone |
| `layer_norm->features` | `layer_norm_features(layer_norm)` |
| `layer_norm->gain`, `layer_norm->shift` | `layer_norm_gain(layer_norm)`, `layer_norm_shift(layer_norm)` |

These calls compile as before, or with the new struct, and answer otherwise:

| Call | Version 2 | Version 3 |
|---|---|---|
| any pass | rounded the mean, and lost digits for a row far from 0: values around 1e9 with differences of 3 had an error of 2e-6 | has an error below 1e-14 there for rows of up to 128 features, and below 1e-12 for 16,384 |
| a row of many equal values, such as 1000 times `1e12 + 0.1` | could give any number between -1 and 1 before the gain | gives 0 before the gain for up to 90 million values, so the output is the shift |
| a row whose variance isn't finite, such as one with `1e200` and `-1e200` | gave 0 before the gain, and gradients of 0 | gives NaN |
| a pass that writes an array which shares memory with another one | returned 0, mostly with wrong numbers | returns 1, and writes nothing. The output of the forward pass can still be the input's own array |
| `layer_norm_backward()` without a place for `d_input` | returned 1 | skips this gradient |
| `layer_norm_backward()` where `d_output` or a gradient of the gain is `-0.0` | gave `-0.0` | gives `0.0` |

**The last digits of ordinary results change too.** For rows of random numbers around 0 with a
standard deviation of 1, about one result in four is another number than in version 2, by less than
3e-15. So a training that starts again from the same numbers doesn't end with the same bits.

**One row at a time takes longer than in version 2,** because each call looks at its arrays first. A
program with many rows gives them to one call, and the table shows what that saves. For one row, in
ns, version 2 → version 3:

| Features | Forward, a call for each row | Forward, 32 rows in a call | Backward, a call for each row | Backward, 32 rows in a call |
|---|---|---|---|---|
| 2 | 11 → 33 | 10 → 13 | 19 → 68 | 20 → 23 |
| 16 | 35 → 63 | 35 → 49 | 70 → 117 | 79 → 80 |
| 512 | 1170 → 1220 | 1180 → 1205 | 1790 → 2200 | 1990 → 2060 |

Version 3 needs liballocator 3.2.1 or later.
