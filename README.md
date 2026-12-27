# NArray

[![build](https://github.com/kojix2/narray/actions/workflows/test.yml/badge.svg)](https://github.com/kojix2/narray/actions/workflows/test.yml)

Typed multidimensional arrays for Crystal with broadcasting, reductions, and linear algebra. Inspired by NumPy and [numo-narray-alt](https://github.com/yoshoku/numo-narray-alt).

## Installation

Add NArray to `shard.yml` and run `shards install`.

```yaml
dependencies:
  narray:
    github: kojix2/narray
```

## Quick start

```crystal
require "narray"

a = NArray(Float64)[[1, 2, 3], [4, 5, 6]]
offset = NArray(Float64)[10, 20, 30]

a[1, true].to_a          # => [4.0, 5.0, 6.0]
(a + offset).to_a        # => [11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
a.sum(axis: 1).to_a      # => [6.0, 15.0]
a[a.gt(3)].to_a          # => [4.0, 5.0, 6.0]
a.dot(a.transpose).to_a  # => [14.0, 32.0, 32.0, 77.0]
```

Use `NArray(T)` to choose the element type, or `NArray.new(shape, data)` to infer it from a Crystal array. `shape` and `data` return copies.

Use `==` and `!=` for whole-array comparisons, and `eq` and `ne` for element-wise masks. A zero-dimensional NArray can also compare with a scalar.

The API guide covers [indexing and slicing](https://kojix2.github.io/narray/NArray.html#indexing-and-slicing), [views, copies, and in-place updates](https://kojix2.github.io/narray/NArray.html#views-copies-and-in-place-updates), and [reductions along an axis](https://kojix2.github.io/narray/NArray.html#reductions-along-an-axis). See also the [sample programs](https://github.com/kojix2/narray/tree/main/examples).

The [broadcasting and matrix products example](https://kojix2.github.io/narray/NArray.html#broadcasting-and-matrix-products) puts these operations together by centering rows and comparing them with a matrix product. The [array math reference](https://kojix2.github.io/narray/NArray/Math.html) shows element-wise functions and their in-place variants.

## Scoped arenas (Experimental)

Use `NArray::Arena.open` to group temporary arrays with the same lifetime. See the [Arena guide](https://kojix2.github.io/narray/NArray/Arena.html) for examples of keeping a result after the block ends and reusing memory across loop iterations.

## Optional BLAS acceleration

NArray uses Crystal kernels by default. Enable CBLAS with `-D narray_blas` and pass the provider's linker flags with `--link-flags`. For example, with OpenBLAS installed:

```sh
crystal build app.cr -D narray_blas --link-flags="-lopenblas"
crystal spec -D narray_blas --link-flags="-lopenblas"
```

Use a provider with the LP64 CBLAS interface (32-bit BLAS integers). `NArray.blas_enabled?` reports whether the build enables the CBLAS backend. The backend supports `Float32`, `Float64`, and `Complex` inner products and matrix multiplication through `dot` and `matmul`. On x86-64 Linux, dense floating-point products that fit the available AVX2 tiles and the L1 data cache can use the Crystal kernel directly. BLAS may round floating-point results differently because it can change the order of operations.

## Tests

Run `crystal spec`. The linear algebra comparisons require NumPy in the environment used by `python`.

## License

[MIT](https://github.com/kojix2/narray/blob/main/LICENSE). Maintained by [kojix2](https://github.com/kojix2).
