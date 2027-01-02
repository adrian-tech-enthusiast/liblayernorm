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
- **Many rows at once:** each pass takes a block of rows, and a single one is a block of 1. The
  gradients of the gain and the shift are summed over the rows. A row gives the same bits alone and
  beside others.
- **One list for a training:** the LayerNorm has the gradient of its gain and of its shift itself,
  and `layer_norm_list_parameters()` lists each array with its name, its gradient and its size. An
  optimizer needs nothing else of it.
- **Several threads** can send rows forward through one LayerNorm at the same time, each with its
  own arrays. A thread that trains needs a LayerNorm of its own, because the backward pass writes
  the gradient into it.
- **Shared memory is refused:** a call whose result would be written over a value that is still
  needed writes nothing, and its status says what is wrong.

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

You need a C compiler, such as `gcc` or `clang`. These libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.0.0) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |
| [libparameter](https://github.com/adrian-tech-enthusiast/libparameter#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/libparameter/releases/tag/v1.0.0) or later | makes the list of the parameters, and has the functions for it |

The build also needs a header of each of these. `.github/build.sh` fetches them. A program that uses
liblayernorm doesn't need them:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.0.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.0.0) or later | has the loops over arrays of numbers |
| [libstats](https://github.com/adrian-tech-enthusiast/libstats#installation) | [3.0.0](https://github.com/adrian-tech-enthusiast/libstats/releases/tag/v3.0.0) or later | has the mean and the variance of a row |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/liblayernorm/releases). These commands
install version 4.0.0:

1. Download the library and its two headers:

   ```bash
   VERSION=v4.0.0
   sudo curl -fL https://github.com/adrian-tech-enthusiast/liblayernorm/releases/download/$VERSION/liblayernorm.so.4 -o /usr/local/lib/liblayernorm.so.4
   sudo ln -sf liblayernorm.so.4 /usr/local/lib/liblayernorm.so
   for header in layernorm layernorm_status_codes; do
     sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/liblayernorm/$VERSION/include/$header.h -o /usr/local/include/$header.h
   done
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep liblayernorm.so
   ```

To put the library into your program instead, link `liblayernorm.a` from the same release, and the
libraries that it needs after it:

```bash
gcc -o my_program my_program.c liblayernorm.a libparameter.a liballocator.a -lm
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
  // For rows of four numbers. The gain starts at 1, and the shift at 0.
  struct layer_norm *layer_norm = NULL;
  enum layer_norm_status status = layer_norm_create(4, &layer_norm);
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double output[4];
  const struct layer_norm_forward_pass pass = {.input = input, .output = output, .row_count = 1};
  if (status == LAYER_NORM_OK) {
    status = layer_norm_forward(layer_norm, &pass);
  }
  layer_norm_destroy(&layer_norm);
  if (status != LAYER_NORM_OK) {
    const char *reason = layer_norm_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    return EXIT_FAILURE;
  }
  printf("normalized: %.6f %.6f %.6f %.6f\n", output[0], output[1], output[2], output[3]);
  return EXIT_SUCCESS;
}
```

It prints:

```text
normalized: -1.341635 -0.447212 0.447212 1.341635
```

### Training

A LayerNorm learns its gain and its shift from the gradients of the backward pass. This one learns
them from the numbers that four rows should become. Each parameter goes a small step against its
gradient, and the list of the LayerNorm has both. The input is the data, so nobody needs its
gradient: `d_input` is left out, and the backward pass skips it.

```c
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <layernorm.h>
#include <parameter.h>

/**
 * Write what the LayerNorm should give: its first output times 2, 3 and 4, and 0.5, -0.5 and -1.5
 * added to it.
 *
 * @param const struct layer_norm *layer_norm
 *   A new LayerNorm.
 * @param const double *input
 *   The input, four rows of three numbers.
 * @param double *target_out
 *   Receives the twelve numbers.
 *
 * @return enum layer_norm_status
 *   LAYER_NORM_OK, or what the LayerNorm says when it refuses the pass.
 */
static enum layer_norm_status make_target(const struct layer_norm *layer_norm, const double *input, double *target_out) {
  const struct layer_norm_forward_pass pass = {.input = input, .output = target_out, .row_count = 4};
  enum layer_norm_status status = layer_norm_forward(layer_norm, &pass);
  if (status != LAYER_NORM_OK) {
    return status;
  }
  const double gain[] = {2.0, 3.0, 4.0};
  const double shift[] = {0.5, -0.5, -1.5};
  for (size_t i = 0; i < 12; i++) {
    target_out[i] = (target_out[i] * gain[i % 3]) + shift[i % 3];
  }
  return LAYER_NORM_OK;
}

/**
 * Do one round with four rows.
 *
 * @param struct layer_norm *layer_norm
 *   The LayerNorm, whose gain and shift change.
 * @param const double *input
 *   The input, four rows of three numbers.
 * @param const double *target
 *   The output that they should give.
 *
 * @return enum layer_norm_status
 *   LAYER_NORM_OK, or what the LayerNorm says when it refuses a pass.
 */
static enum layer_norm_status train_once(struct layer_norm *layer_norm, const double *input, const double *target) {
  double output[12];
  const struct layer_norm_forward_pass forward = {.input = input, .output = output, .row_count = 4};
  enum layer_norm_status status = layer_norm_forward(layer_norm, &forward);
  if (status != LAYER_NORM_OK) {
    return status;
  }
  double d_output[12];
  for (size_t i = 0; i < 12; i++) {
    d_output[i] = output[i] - target[i];
  }
  const struct layer_norm_backward_pass backward = {.input = input, .d_output = d_output, .row_count = 4};
  status = layer_norm_backward(layer_norm, &backward);
  struct parameter_block blocks[2];
  size_t block_count = layer_norm_list_parameters(layer_norm, blocks, 2);
  for (size_t i = 0; i < block_count; i++) {
    for (size_t j = 0; j < blocks[i].count; j++) {
      blocks[i].values[j] -= 0.1 * blocks[i].gradient[j];
    }
  }
  return status;
}

int main(void) {
  const double input[] = {1.0, 2.0, 4.0, 3.0, 0.0, 1.0, -1.0, 5.0, 2.0, 0.0, 1.0, -2.0};
  double target[12];
  struct layer_norm *layer_norm = NULL;
  enum layer_norm_status status = layer_norm_create(3, &layer_norm);
  if (status == LAYER_NORM_OK) {
    status = make_target(layer_norm, input, target);
  }
  for (int round = 0; round < 500 && status == LAYER_NORM_OK; round++) {
    status = train_once(layer_norm, input, target);
  }
  if (status != LAYER_NORM_OK) {
    const char *reason = layer_norm_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    layer_norm_destroy(&layer_norm);
    return EXIT_FAILURE;
  }
  const double *gain = layer_norm_gain(layer_norm);
  const double *shift = layer_norm_shift(layer_norm);
  printf("the gain: %.4f %.4f %.4f\n", gain[0], gain[1], gain[2]);
  printf("the shift: %.4f %.4f %.4f\n", shift[0], shift[1], shift[2]);
  layer_norm_destroy(&layer_norm);
  return EXIT_SUCCESS;
}
```

It prints:

```text
the gain: 2.0000 3.0000 4.0000
the shift: 0.5000 -0.5000 -1.5000
```

### Compiling

Save an example as `my_program.c`, and link it with the libraries:

```bash
gcc -o my_program my_program.c -llayernorm -lparameter -lallocator -lm
```

## API

Each function is described in [`include/layernorm.h`](include/layernorm.h).

| Function | What it does |
|---|---|
| `enum layer_norm_status layer_norm_create(size_t features, struct layer_norm **layer_norm_out)` | creates a LayerNorm with a gain of 1, a shift of 0 and a gradient of 0 |
| `void layer_norm_destroy(struct layer_norm **layer_norm)` | frees a LayerNorm, and sets your pointer to `NULL` |
| `enum layer_norm_status layer_norm_reset(struct layer_norm *layer_norm)` | sets the gain to 1, and the shift and the gradient to 0, as in a new LayerNorm |
| `enum layer_norm_status layer_norm_forward(const struct layer_norm *layer_norm, const struct layer_norm_forward_pass *pass)` | the forward pass for each row |
| `enum layer_norm_status layer_norm_backward(struct layer_norm *layer_norm, const struct layer_norm_backward_pass *pass)` | the gradient of the input for each row, and the gradients of the gain and the shift, summed over the rows, which the LayerNorm keeps |
| `size_t layer_norm_list_parameters(struct layer_norm *layer_norm, struct parameter_block *blocks_out, size_t room)` | lists the two blocks of a LayerNorm, `gain` and `shift`, each with its gradient. This is the way to change them |
| `size_t layer_norm_features(const struct layer_norm *layer_norm)` | the number of features |
| `const double* layer_norm_gain(const struct layer_norm *layer_norm)` | the gain, to read it: one number for each feature |
| `const double* layer_norm_shift(const struct layer_norm *layer_norm)` | the shift, to read it: one number for each feature |

The structs give each array its name:

| Struct | Its fields |
|---|---|
| `struct layer_norm_forward_pass` | `input`, `output` and `row_count` |
| `struct layer_norm_backward_pass` | `input`, `d_output` and `row_count`, and `d_input` for the gradient of the input. Without it, this gradient is skipped |

[`include/layernorm_status_codes.h`](include/layernorm_status_codes.h) has every status, and
`layer_norm_status_text()`, which gives the sentence for one:

| Status | When |
|---|---|
| `LAYER_NORM_OK` | it is done |
| `LAYER_NORM_BAD_ARGUMENT` | a pointer is `NULL`, a count is 0, or an array that is written shares memory with another one of the call or of the LayerNorm |
| `LAYER_NORM_NO_MEMORY` | there is no memory for a new LayerNorm |
| `LAYER_NORM_TOO_LARGE` | a count is too large, such as one that went below 0: no array can have so many numbers |

The output of the forward pass can't be the array of the input: the input would be gone, and the
backward pass needs it.

A row with NaN or an infinity in it, or with values so large that their variance isn't finite,
gives NaN for its whole output, and for the gradients of its input and of the gain. Values between
-1e149 and 1e149 are never too large. A row of equal numbers is normalized to 0, also when they are
larger.

`LAYER_NORM_EPSILON` is `1e-5`, the default of PyTorch. It is added to the variance, and keeps the
divisor away from zero. The value is compiled into the library, so a program can't change it.

## How it is built

The library has five parts, each with a file in `src/`. Each file calls only those above it in this
table:

| File | Its part |
|---|---|
| `status_codes.c` | the sentence for each status |
| `layer.c` | the memory of a LayerNorm, its first values, the list of its parameters, and the way to its gain and its shift |
| `statistics.h` | what a row is normalized with: the mean and the variance from libstats, with the correction that keeps the digits of a row far from 0 |
| `forward.c` | the forward pass: the output |
| `backward.c` | the backward pass: the gradients of the input, the gain and the shift |

This is the way of `layer_norm_forward()`:

1. It asks `layer.c` whether the arrays of so many rows are possible, and liballocator whether the
   output shares memory with the input or the LayerNorm.
2. For one row after the other, `statistics.h` finds the mean and the deviation.
3. It takes the mean away from each value, divides it by the deviation, multiplies it by its gain,
   and adds its shift.

`layer_norm_backward()` goes the same way, and finds the same mean and deviation again. So it needs
nothing from the forward pass but the input.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 3.1.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> liblayernorm by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/liblayernorm

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
