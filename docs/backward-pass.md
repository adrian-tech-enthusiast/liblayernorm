# The backward pass, step by step

The paper of Ba, Kiros and Hinton gives the forward pass, and leaves the gradients to the reader.
Here they are derived, with the names that [`src/backward.c`](../src/backward.c) uses.

## The forward pass

One row `x` of `N` features is normalized over its features:

```text
mean     = (1/N) * sum_i x_i
variance = (1/N) * sum_i (x_i - mean)^2
r        = 1 / sqrt(variance + eps)          eps = LAYER_NORM_EPSILON
x_hat_i  = (x_i - mean) * r
y_i      = gain_i * x_hat_i + shift_i
```

`r` is the `reciprocal_deviation` of the code. `L` is the loss, and `d_output_i = dL/dy_i` is what
the caller gives. We look for `d_gain_i = dL/dgain_i`, `d_shift_i = dL/dshift_i` and
`d_input_i = dL/dx_i`.

## The gain and the shift

Each of them changes only its own output:

```text
d_shift_i = d_output_i
d_gain_i  = d_output_i * x_hat_i
```

For many rows, these are sums over the rows, because all rows share the gain and the shift.

## The input

A value `x_i` changes every `x_hat_k` of its row: it is a part of the mean, and of the variance.
With `dx_hat_k = dL/dx_hat_k = d_output_k * gain_k`, the chain rule gives

```text
d_input_i = sum_k dx_hat_k * (x_hat_k by x_i)
```

where "a by b" is the derivative of a with respect to b.

**The variance.** The mean changes by `1/N`, but this has no effect on the variance, because the
deviations add up to 0. What is left is

```text
variance by x_i = (2/N) * (x_i - mean)
```

**The reciprocal deviation.** From `r = (variance + eps)^(-1/2)` follows

```text
r by x_i = -(1/2) * (variance + eps)^(-3/2) * (2/N) * (x_i - mean)
         = -(r^3 / N) * (x_i - mean)
         = -(r^2 / N) * x_hat_i
```

**The normalized value.** `x_hat_k = (x_k - mean) * r` is a product, so there are two parts. With
`[k = i]` for 1 when `k` is `i`, and 0 otherwise:

```text
x_hat_k by x_i = ([k = i] - 1/N) * r  +  (x_k - mean) * (r by x_i)
               = ([k = i] - 1/N) * r  -  (r / N) * x_hat_k * x_hat_i
```

**The sum.** Each `x_hat_k` counts with its `dx_hat_k`:

```text
d_input_i = r * dx_hat_i
            - r * (1/N) * sum_k dx_hat_k
            - r * x_hat_i * (1/N) * sum_k dx_hat_k * x_hat_k
```

The two sums are the same for each `i`. As means over the features, they are the
`struct gradient_means` of the code:

```text
d_input_i = r * (dx_hat_i - mean(dx_hat) - x_hat_i * mean(dx_hat * x_hat))
```

## The correction of the deviations

The code doesn't calculate `x_i - mean` in one step, because the mean is rounded. For a row far from
0, this rounding can be as large as the differences between its values. With `m` for the rounded
mean, `stats_measure_spread()` of libstats finds how far it is off, and
[`src/statistics.h`](../src/statistics.h) takes both from there:

```text
c = (1/N) * sum_i (x_i - m)
```

This is `mean - m`, so both terms of the formulas above can be had without the exact mean:

```text
x_i - mean = (x_i - m) - c
variance   = (1/N) * sum_i (x_i - m)^2 - c^2
```

The second line follows from the first one: the square of `(x_i - m) - c` has the three parts
`(x_i - m)^2`, `-2 * c * (x_i - m)` and `c^2`, and their means are the first sum, `-2 * c^2` and
`c^2`.

So the correction changes the rounding, and not the formula. The gradients above are those of the
code as it stands.

## An example by hand

Take two features, `x = (1, 3)`, with the gain 1 and `d_output = (1, -1)`. The mean is 2 and the
variance 1, so `x_hat = (-r, r)` with `r = 1 / sqrt(1 + eps)`. Then `mean(dx_hat)` is 0, and
`mean(dx_hat * x_hat)` is `-r`. This gives

```text
d_input_1 = r * (1 - 0 - (-r) * (-r)) = r * (1 - r^2) = eps * r^3 = 0.00000999985
```

and `d_input_2` is the same with the other sign. They are that small for a good reason: two features
that are clearly apart, by much more than `sqrt(eps)`, are normalized to nearly -1 and 1, whatever
their values are. Without `eps`, no small change of the input could change the output, and both
gradients would be 0.

`tests/difference_unit_tests.c` compares the gradients with finite differences, for rows with more
features.

## Sources

- Jimmy Lei Ba, Jamie Ryan Kiros and Geoffrey E. Hinton,
  [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016), formulas 15 and 16: the forward
  pass.
- Tony F. Chan, Gene H. Golub and Randall J. LeVeque,
  [Algorithms for Computing the Sample Variance: Analysis and Recommendations](https://doi.org/10.1080/00031305.1983.10483115)
  (The American Statistician 37(3), 1983): the correction.
