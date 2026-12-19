## liblayernorm: A Small C Library for Layer Normalization.

`liblayernorm` gives deep networks a layer normalization (Ba, Kiros and Hinton,
2016) as a small library of its own: each vector of features is normalized by
subtracting its mean and dividing by its standard deviation, then scaled and
shifted by a learned gain and shift. The tests pin the forward and backward
passes with hand-computed known answers and finite-difference gradient checks,
so the same inputs always give the same outputs on every machine.

### Key Features

- **Known values**: the forward pass and the three gradients of the backward
  pass are pinned by hand-computed known answers and checked against finite
  differences in the tests, so the arithmetic is exact and reproducible on
  every machine.
- **The standard LayerNorm**: the mean and the biased (population) variance
  of the input over its features, the variance epsilon `LAYER_NORM_EPSILON`
  (1e-5) added to the variance, and the standard initialization, the gain at
  1 and the shift at 0 (see API).
- **Stateless backward**: the backward pass recomputes the mean and the
  standard deviation from the input it is given, so it works after any
  forward; it writes the gradients into caller-provided buffers.
- **Rows**: `layer_norm_forward_rows` and `layer_norm_backward_rows` run the
  same passes over each row of a row-major block of rows; the parameter
  gradients are summed over the rows, and each row's input gradient is that
  row's own, since the normalization couples a row's features, never two rows.

### Prerequisites

Ensure you have a C compiler installed on your system, such as `gcc` or `clang`.

### Installation

To make sure you obtain the most updated stable version of the
[shared library](https://en.wikipedia.org/wiki/Library_(computing)#Shared_libraries)
(a .so in Unix/Linux), download it from its
[official GitHub repository](https://github.com/adrian-tech-enthusiast/liblayernorm).

First, confirm the latest version available in its
[releases page](https://github.com/adrian-tech-enthusiast/liblayernorm/releases). At
the time of this writing, the most current stable version is `1.0.0`, the first
release.

1. The following command will download the `1.0.0` release and save the shared
   library file at /usr/local/lib/liblayernorm.so, which will make this library
   globally accessible to clients:

    ```bash
    sudo curl -L "https://github.com/adrian-tech-enthusiast/liblayernorm/releases/download/v1.0.0/liblayernorm.so" -o /usr/local/lib/liblayernorm.so
    ```

2. Next, we need to tell the loader it is available for use, so let us update
   the cache, invoking the `ldconfig` utility, which configures the system's
   dynamic loader. This configuration ensures that the loader will find the
   newly published library:

    ```bash
    sudo ldconfig;
    ```

   That should create a link to our shared library and update the cache so it
   is available for immediate use. To verify you can run:

    ```bash
    ldconfig -p | grep layernorm
    ```

3. Copy the library header file (`layernorm.h`) to where it can be included in
   one of the C compiler's search paths. Typical locations are `/usr/include`
   and `/usr/local/include`:

    ```bash
    sudo curl -L "https://raw.githubusercontent.com/adrian-tech-enthusiast/liblayernorm/v1.0.0/include/layernorm.h" -o /usr/local/include/layernorm.h;
    ```

   This allows the library header file to be included in your C project as
   follows:

    ```c
    #include <layernorm.h> /* liblayernorm functions */
    ```

   Without this `#include`, the compiler would complain about missing
   declarations for the functions liblayernorm provides.

4. Finally, in order to compile your code with the library, add the link flag
   to the library during the compilation of your C project:

    ```bash
    gcc -o my_program my_program.c -llayernorm
    ```

The release also attaches the static library `liblayernorm.a`, built for the
same portable CPU target; link it directly if you prefer static linking:

```bash
gcc -o my_program my_program.c liblayernorm.a -lm
```

### Example Usage

##### Normalizing One Vector of Features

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

##### Compiling the Code

To compile your program, you might use a command like this, depending on your
setup:

```bash
gcc -o my_program my_program.c -llayernorm
```

Replace `my_program.c` with the name of your source file. Make sure that
liblayernorm is correctly linked (see Installation). The program prints:

```text
normalized: -1.341635 -0.447212 0.447212 1.341635
```

### API

| Function | Description |
|---|---|
| `struct layer_norm *layer_norm_create(int features)` | Creates a LayerNorm over `features` features; the gain starts at 1 and the shift at 0; NULL on failure (a non-positive count). |
| `void layer_norm_destroy(struct layer_norm *layer_norm)` | Frees a LayerNorm and its gain and shift; NULL does nothing. |
| `int layer_norm_forward(struct layer_norm *layer_norm, const double *input, double *output)` | The forward pass over one vector of `features` values: y = gain * (x - mean) / sqrt(var + eps) + shift; returns 0 on success, 1 on a NULL argument. |
| `int layer_norm_backward(struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input)` | The backward pass: writes the gradients of the gain, the shift and the input into the three caller-provided buffers of `features` values each; it is stateless, recomputing the mean and the standard deviation from `input`; returns 0 on success, 1 on a NULL argument. |
| `int layer_norm_forward_rows(struct layer_norm *layer_norm, const double *input, double *output, int rows)` | The forward pass over each of the `rows` rows of a row-major block, in order; returns 0 on success, 1 on a NULL argument or on `rows` below 1. |
| `int layer_norm_backward_rows(struct layer_norm *layer_norm, const double *input, const double *d_output, double *d_gain, double *d_shift, double *d_input, double *d_gain_scratch, double *d_shift_scratch, int rows)` | The backward pass over each of the `rows` rows: zeroes `d_gain` and `d_shift`, adds each row's parameter gradients to them, and writes each row's own input gradient; the two scratch buffers hold `features` values each; returns 0 on success, 1 on a NULL argument or on `rows` below 1. |
| `double *layer_norm_gain(struct layer_norm *layer_norm)` | The pointer to the `features` gain values; NULL for a NULL LayerNorm. |
| `double *layer_norm_shift(struct layer_norm *layer_norm)` | The pointer to the `features` shift values; NULL for a NULL LayerNorm. |

The named constant: `LAYER_NORM_EPSILON` is `1e-5`, the value the common
implementations use by default; it is added to the variance, keeping the
divisor away from zero.

The LayerNorm is public: `struct layer_norm` holds `int features`, the gain
`double *gain` and the shift `double *shift`, one value per feature. The layer
owns its gain and shift; `layer_norm_destroy` releases both. A program reads
and writes the parameter values through the accessors, so the storage can
change without breaking it.

One forward pass, over the features of one input vector `x` with the gain `g`
and the shift `b`:

```text
mean = (1/N) * sum_i x_i
var  = (1/N) * sum_i (x_i - mean)^2
rstd = 1 / sqrt(var + epsilon)
y_i  = g_i * (x_i - mean) * rstd + b_i
```

The backward pass, over the output gradient `d_output` of the sum of the
outputs:

```text
d_shift_i = d_output_i
d_gain_i  = d_output_i * x_hat_i
d_input_i = rstd * (dx_hat_i - mean_d - x_hat_i * mean_dx)
```

where `x_hat_i = (x_i - mean) * rstd` is the normalized input,
`dx_hat_i = d_output_i * g_i`, `mean_d = (1/N) * sum_i dx_hat_i` and
`mean_dx = (1/N) * sum_i dx_hat_i * x_hat_i`.

### References

- Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton, "Layer Normalization"
  (2016). <https://arxiv.org/abs/1607.06450>
- Ashish Vaswani et al., "Attention Is All You Need" (2017).
  <https://arxiv.org/abs/1706.03762> (section 3.1.3)

### License

This library is proprietary and all rights are reserved. See the LICENSE file
for details.

### Contact

Mr. Adrián Morelos - adrian.tech.enthusiast@gmail.com
