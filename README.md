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
- **A backward pass without state:** it computes the mean and the standard deviation again from the
  input it is given, so it works after any forward pass.
- **Many rows at once:** `layer_norm_forward_rows()` and `layer_norm_backward_rows()` run over each
  row of a block. The gradients of the gain and the shift are summed over the rows.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016), formulas 15 and 16 | the forward pass | `layer_norm_forward()` |
| the same paper, section 6 | the gain starts at 1, and the shift at 0 | `layer_norm_create()` |

What is different:

- **The divisor:** the paper divides by the standard deviation. This library adds
  `LAYER_NORM_EPSILON` (1e-5) to the variance before it takes the square root, so a row of equal
  values doesn't divide by 0.
- **The name of the shift:** the paper calls it the bias.
- **The backward pass:** the paper doesn't write the gradients down. They follow from the two formulas
  by the chain rule, and the tests compare them with finite differences.

A transformer has this layer after each of its sub-layers:
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), section 3.1.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v1.0.0) or later | gives the memory, and lets your program replace where it comes from |

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/liblayernorm/releases). These commands
install version 2.0.0:

1. Download the library and its header:

   ```bash
   VERSION=v2.0.0
   sudo curl -fL https://github.com/adrian-tech-enthusiast/liblayernorm/releases/download/$VERSION/liblayernorm.so -o /usr/local/lib/liblayernorm.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/liblayernorm/$VERSION/include/layernorm.h -o /usr/local/include/layernorm.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep liblayernorm.so
   ```

To put the library into your program instead, link `liblayernorm.a` from the same release, and
`liballocator.a` after it. To build both yourself, clone the repository and run
`.github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`.

## Usage

### Example

It normalizes one row of four values:

```c
#include <layernorm.h>
#include <stdio.h>
#include <stdlib.h>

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

### Compiling

Save an example as `my_program.c`, and link it with both libraries:

```bash
gcc -o my_program my_program.c -llayernorm -lallocator -lm
```

## API

Each function is described in [`include/layernorm.h`](include/layernorm.h).

| Function | What it does |
|---|---|
| `struct layer_norm *layer_norm_create(int features)` | Creates a LayerNorm over `features` features; the gain starts at 1 and the shift at 0; NULL for fewer than one feature, or when the memory is missing. |
| `void layer_norm_destroy(struct layer_norm *layer_norm)` | Frees a LayerNorm and its gain and shift; NULL does nothing. |
| `int layer_norm_forward(const struct layer_norm *layer_norm, const double *input, double *output)` | The forward pass over one vector of `features` values: y = gain * (x - mean) / sqrt(variance + eps) + shift; returns 0 on success, 1 on a NULL argument. |
| `int layer_norm_backward(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input)` | The backward pass: writes the gradients of the gain, the shift and the input into the three caller-provided buffers of `features` values each; it is stateless, recomputing the mean and the standard deviation from `input`; returns 0 on success, 1 on a NULL argument. |
| `int layer_norm_forward_rows(const struct layer_norm *layer_norm, const double *input, double *output, int rows)` | The forward pass over each of the `rows` rows of a row-major block, in order; returns 0 on success, 1 on a NULL argument or on `rows` below 1. |
| `int layer_norm_backward_rows(const struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input, double *d_gain_scratch, double *d_shift_scratch, int rows)` | The backward pass over each of the `rows` rows: zeroes `d_gain` and `d_shift`, adds each row's parameter gradients to them, and writes each row's own input gradient; the two scratch buffers hold `features` values each; returns 0 on success, 1 on a NULL argument or on `rows` below 1. |
| `double *layer_norm_gain(struct layer_norm *layer_norm)` | The pointer to the `features` gain values; NULL for a NULL LayerNorm. |
| `double *layer_norm_shift(struct layer_norm *layer_norm)` | The pointer to the `features` shift values; NULL for a NULL LayerNorm. |

The named constant: `LAYER_NORM_EPSILON` is `1e-5`, the value the common implementations use by
default; it is added to the variance, keeping the divisor away from zero.

The LayerNorm is public: `struct layer_norm` holds `int features`, the gain `double *gain` and the
shift `double *shift`, one value per feature. The layer owns its gain and shift;
`layer_norm_destroy` releases both. A program reads and writes the parameter values through the
accessors, so the storage can change without breaking it.

One forward pass, over the features of one input vector `x` with the gain `g` and the shift `b`:

```text
mean                 = (1/N) * sum_i x_i
variance             = (1/N) * sum_i (x_i - mean)^2
reciprocal_deviation = 1 / sqrt(variance + epsilon)
y_i                  = g_i * (x_i - mean) * reciprocal_deviation + b_i
```

The backward pass, over the output gradient `d_output` of the sum of the outputs:

```text
d_shift_i = d_output_i
d_gain_i  = d_output_i * x_hat_i
d_input_i = reciprocal_deviation * (dx_hat_i - mean_d - x_hat_i * mean_dx)
```

where `x_hat_i = (x_i - mean) * reciprocal_deviation` is the normalized input, `dx_hat_i = d_output_i * g_i`,
`mean_d = (1/N) * sum_i dx_hat_i` and `mean_dx = (1/N) * sum_i dx_hat_i * x_hat_i`.

## License

All rights are reserved: nobody may use, copy, change, merge, publish or distribute this library, or
a part of it, without a separate written agreement with the copyright holder. See
[LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
