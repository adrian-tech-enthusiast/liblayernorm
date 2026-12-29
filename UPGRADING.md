# Upgrading liblayernorm

What a program has to change for each new major version of liblayernorm, with the newest first.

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
