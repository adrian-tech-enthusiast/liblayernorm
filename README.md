# liblayernorm

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/liblayernorm/actions/workflows/unit-tests.yml) |

A C library with the layer normalization of neural networks, as in
[Ba, Kiros and Hinton (2016)](https://arxiv.org/abs/1607.06450): it subtracts the mean of a row of
values, divides by their standard deviation, then scales and shifts them by a gain and a shift that
are learned.

## Features

- **Known answers and gradient checks:** the tests compare both passes with values computed by hand
  and with finite differences.
- **The usual start and divisor:** the gain starts at 1 and the shift at 0, and
  `LAYER_NORM_EPSILON` (1e-5) is added to the population variance.
- **Rows far from 0 keep their digits:** the mean and the variance come from a corrected algorithm,
  so a row of values around 1e12 is as exact as one around 0.
- **A backward pass without state:** it computes the mean and the standard deviation again from the
  input it is given, so it works after any forward pass.
- **Many rows at once:** `layer_norm_forward_rows()` and `layer_norm_backward_rows()` run over each
  row of a block. The gradients of the gain and the shift are summed over the rows.
- **Shared memory is refused:** a call whose result would be written over a value that is still
  needed returns 1 and writes nothing.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016), formulas 15 and 16 | the forward pass | `layer_norm_forward()` |
| the same paper, section 6 | the gain starts at 1, and the shift at 0 | `layer_norm_create()` |
| Tony F. Chan, Gene H. Golub and Randall J. LeVeque, [Algorithms for Computing the Sample Variance: Analysis and Recommendations](https://doi.org/10.1080/00031305.1983.10483115) (The American Statistician 37(3), 1983), the corrected two-pass algorithm | the mean and the variance of a row, without the error that the rounding of the mean leaves | both passes |

What is different:

- **The divisor:** the paper divides by the standard deviation. This library adds
  `LAYER_NORM_EPSILON` (1e-5) to the variance before it takes the square root, so a row of equal
  values doesn't divide by 0.
- **The name of the shift:** the paper calls it the bias.
- **The backward pass:** the paper doesn't write the gradients down. They follow from the two
  formulas by the chain rule: [docs/backward-pass.md](docs/backward-pass.md) has each step. The
  tests compare them with finite differences.

A transformer has this layer after each of its sub-layers:
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), section 3.1.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [3.2.1](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v3.2.1) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses liblayernorm doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.5.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.5.0) or later | has loops over arrays of numbers |

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/liblayernorm/releases). These commands
install version 3.0.3:

1. Download the library and its header:

   ```bash
   VERSION=v3.0.3
   sudo curl -fL https://github.com/adrian-tech-enthusiast/liblayernorm/releases/download/$VERSION/liblayernorm.so -o /usr/local/lib/liblayernorm.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/liblayernorm/$VERSION/include/layernorm.h -o /usr/local/include/layernorm.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep liblayernorm.so
   ```

To put the library into your program instead, link `liblayernorm.a` from the same release, and
`liballocator.a` after it:

```bash
gcc -o my_program my_program.c liblayernorm.a liballocator.a -lm
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`. It
compiles with `-ffp-contract=off`, so a row gives the same bits with every instruction set of a
64-bit x86 machine. Without this option, the last digits can differ.

## Usage

### Example

It normalizes one row of four values:

```c
#include <stdio.h>
#include <stdlib.h>
#include <layernorm.h>

int main(void) {
  // A 4-feature LayerNorm; the gain starts at 1 and the shift at 0.
  struct layer_norm *layer_norm = layer_norm_create(4);
  if (layer_norm == NULL) {
    fprintf(stderr, "Failed to create the LayerNorm.\n");
    return EXIT_FAILURE;
  }

  // The input vector of features; the forward pass writes the normalized
  // vector into output.
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double output[4];
  if (layer_norm_forward(layer_norm, input, output) != 0) {
    fprintf(stderr, "The forward pass failed.\n");
    layer_norm_destroy(layer_norm);
    return EXIT_FAILURE;
  }
  printf("normalized: %.6f %.6f %.6f %.6f\n", output[0], output[1], output[2], output[3]);

  layer_norm_destroy(layer_norm);
  return EXIT_SUCCESS;
}
```

It prints:

```text
normalized: -1.341635 -0.447212 0.447212 1.341635
```

### Training

A LayerNorm learns its gain and its shift from the gradients of the backward pass. This one learns
them from the output of another one:

```c
#include <stdio.h>
#include <stdlib.h>
#include <layernorm.h>

/**
 * Do one round with four rows.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm that learns.
 * @param const double *input
 *   The input, four rows of three values.
 * @param const double *target
 *   The output that it should give for them.
 *
 * @return int
 *   0 on success; 1 when the LayerNorm refuses a pass.
 */
static int train_once(struct layer_norm *layer_norm, const double *input, const double *target) {
  double output[12];
  double d_output[12];
  double d_gain[3];
  double d_shift[3];
  if (layer_norm_forward_rows(layer_norm, input, output, 4) != 0) {
    return 1;
  }
  for (int i = 0; i < 12; i++) {
    d_output[i] = output[i] - target[i];
  }

  // There is no d_input: nothing stands before this LayerNorm that needs the gradient of its input.
  const struct layer_norm_backward_pass pass = {
    .input = input,
    .d_output = d_output,
    .d_gain = d_gain,
    .d_shift = d_shift,
  };
  if (layer_norm_backward_rows(layer_norm, &pass, 4) != 0) {
    return 1;
  }
  double *gain = layer_norm_gain(layer_norm);
  double *shift = layer_norm_shift(layer_norm);
  for (int i = 0; i < 3; i++) {
    gain[i] -= 0.1 * d_gain[i];
    shift[i] -= 0.1 * d_shift[i];
  }
  return 0;
}

int main(void) {
  const double input[] = {1.0, 2.0, 4.0, 3.0, 0.0, 1.0, -1.0, 5.0, 2.0, 0.0, 1.0, -2.0};
  double target[12];
  struct layer_norm *teacher = layer_norm_create(3);
  struct layer_norm *student = layer_norm_create(3);
  if (teacher == NULL || student == NULL) {
    fprintf(stderr, "Error: there is no memory for the two.\n");
    layer_norm_destroy(teacher);
    layer_norm_destroy(student);
    return EXIT_FAILURE;
  }
  double *gain = layer_norm_gain(teacher);
  double *shift = layer_norm_shift(teacher);
  for (int i = 0; i < 3; i++) {
    gain[i] = 2.0 + i;
    shift[i] = 0.5 - i;
  }
  int status = layer_norm_forward_rows(teacher, input, target, 4);
  for (int round = 0; round < 500; round++) {
    status += train_once(student, input, target);
  }
  gain = layer_norm_gain(student);
  shift = layer_norm_shift(student);
  printf("the gain: %.4f %.4f %.4f\n", gain[0], gain[1], gain[2]);
  printf("the shift: %.4f %.4f %.4f\n", shift[0], shift[1], shift[2]);
  layer_norm_destroy(teacher);
  layer_norm_destroy(student);
  return (status == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

It prints:

```text
the gain: 2.0000 3.0000 4.0000
the shift: 0.5000 -0.5000 -1.5000
```

### Compiling

Save an example as `my_program.c`, and link it with both libraries:

```bash
gcc -o my_program my_program.c -llayernorm -lallocator -lm
```

## API

Each function is described in [`include/layernorm.h`](include/layernorm.h).

| Function | What it does |
|---|---|
| `struct layer_norm* layer_norm_create(int features)` | Creates a LayerNorm; the gain starts at 1 and the shift at 0; NULL for fewer than one feature, or when the memory is missing. |
| `void layer_norm_destroy(struct layer_norm *layer_norm)` | Frees a LayerNorm; NULL does nothing. |
| `int layer_norm_forward(const struct layer_norm *layer_norm, const double *input, double *output)` | The forward pass for one row. |
| `int layer_norm_forward_rows(const struct layer_norm *layer_norm, const double *input, double *output, int rows)` | The same for each of the `rows` rows of a row-major block. |
| `int layer_norm_backward(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass)` | The gradients of the input, the gain and the shift for one row. |
| `int layer_norm_backward_rows(const struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass, int rows)` | The same for `rows` rows: the gradients of the gain and the shift are the sums over the rows. |
| `int layer_norm_features(const struct layer_norm *layer_norm)` | The number of features; 0 for a NULL LayerNorm. |
| `double* layer_norm_gain(const struct layer_norm *layer_norm)` | The gain, one value per feature, to read and to write; NULL for a NULL LayerNorm. |
| `double* layer_norm_shift(const struct layer_norm *layer_norm)` | The shift, one value per feature, to read and to write; NULL for a NULL LayerNorm. |

A function that returns an `int` status gives 0 when it did its work. It gives 1 and writes
nothing when a pointer is NULL where one is needed, when the number of rows is below 1 or so large
that a `size_t` can't hold the size of an array, or when an array that it writes shares memory
with another array of the call or with the LayerNorm. One case is allowed: the output of the
forward pass can be the array of the input itself. The input is gone then, and the backward pass
needs it. So a program that trains uses two arrays: with one, `layer_norm_backward()` can't notice
it, and gives wrong gradients.

Several threads can use one LayerNorm at the same time, each with its own arrays, as long as nobody
writes a gain or a shift.

`struct layer_norm_backward_pass` names the arrays of a backward pass:

| Field | What it is |
|---|---|
| `input`, `d_output` | what goes in: the input of the forward pass, and the gradient of the loss with respect to the output |
| `d_input`, `d_gain`, `d_shift` | what comes out: the gradients of the input, the gain and the shift. Only `d_input` may be `NULL`, and is skipped then |

A row with NaN or an infinity in it, or with values so large that their variance isn't finite,
gives NaN for its whole output, and for the gradients of its input and of the gain. Values between
-1e149 and 1e149 are never too large.

`LAYER_NORM_EPSILON` is `1e-5`, the default of PyTorch. It is added to the variance, and keeps the
divisor away from zero. The value is compiled into the library, so a program can't change it.

## How it is built

The library has four parts, one file each in `src/`. Each file calls only those above it in this
table:

| File | Its part |
|---|---|
| `layer.c` | the memory of a LayerNorm, the start of its gain and its shift, and the way to both |
| `statistics.c` | the mean and the standard deviation of a row, with the correction that keeps the digits of a row far from 0 |
| `forward.c` | the forward pass: the output |
| `backward.c` | the backward pass: the gradients of the input, the gain and the shift |

This is the way of `layer_norm_forward_rows()`:

1. It asks `layer.c` whether the arrays of so many rows are possible, and liballocator whether the
   output shares memory with the input, the gain or the shift.
2. For one row after the other, `statistics.c` finds the mean and the deviation.
3. It takes the mean away from each value, divides it by the deviation, multiplies it by its gain,
   and adds its shift.

`layer_norm_backward_rows()` goes the same way, and finds the same mean and deviation again. So it
needs nothing from the forward pass but the input.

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

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

## License

This library is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
