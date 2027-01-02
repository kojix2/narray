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

## Metal on Apple silicon

Build the backend using the Xcode command-line tools and enable it in your Crystal build. From the NArray checkout, run:

```sh
make metal
crystal build app.cr -D narray_metal --link-flags="\"$PWD/build/metal/libnarray_metal.a\""
```

For a Shards dependency, run `make -C lib/narray metal` and link `$PWD/lib/narray/build/metal/libnarray_metal.a`. Check `NArray::Metal.available?` at runtime before choosing the Metal path.

```crystal
require "narray"

a = NArray(Float32)[[1, 2, 3], [4, 5, 6]]
gpu = NArray::Metal.upload(a)
centered = gpu - gpu.mean(axis: 1, keepdims: true)
energy = centered.matmul(centered.transpose).trace
puts energy.to_cpu.extract # => 4.0
```

`upload` copies the logical elements into independent device storage. Operations return immutable `NArray::Metal::Tensor(T)` values, including rank-zero results from integer indexing and full reductions. `shape` reads metadata, `synchronize` checks completion and GPU errors without transferring elements, and `to_cpu` returns an independent CPU `NArray`. Use `Tensor#eq` and the other element-wise comparisons to build GPU masks. To use a condition in Crystal control flow, read the resulting rank-zero mask with `to_cpu.extract`.

The backend supports `Float32`, `Bool`, and signed and unsigned integers of 8, 16, 32, or 64 bits. Cast tensor operands to a common supported type when needed. Storage for `Float64`, `Complex`, arbitrary Crystal objects, mutable views and user-supplied blocks belongs on the CPU API. Metal statistical and spectral routines that use floating-point arithmetic return `Float32`. CPU and GPU rounding can differ, especially for parallel sums and ill-conditioned matrices.

| Area | Operations in Metal storage |
| --- | --- |
| Creation | Zeros, ones, fill, eye, ranges, linear and logarithmic spacing, uniform and normal samples |
| Element-wise | Broadcast arithmetic, powers, checked integer division and casts, bitwise operators, comparisons, masks, trigonometry, exponentials, logarithms, rounding and polynomials |
| Layout | Reshape, transpose, reverse, rotate, slice, gather, tile, repeat, append, concatenate, split and stack |
| Statistics | Full and axis reductions, extrema and indices, mean, variance, RMS, mask counts, cumulative operations, stable sort, quantiles, weighted and unweighted histograms |
| Linear algebra | Vector and broadcast batch products, inner, outer and Kronecker products, diagonals, trace, triangles, covariance, determinant, solve, inverse, real eigenpairs and reduced SVD |

`where(mask, yes, no)` selects element-wise with broadcasting. `tensor[mask]` and `mask.where` return a `Selection` containing a fixed-capacity GPU vector and a GPU-resident count. The selected items occupy its prefix. `Selection#to_cpu` returns that prefix. Pass an explicit `bins:` count to `bincount` so the histogram shape is known without reading a maximum back. Eigenpairs above order two require a symmetric matrix. Complex spectra and failed factorizations surface as `NArray::Metal::Error` on `synchronize` or readback.

Run `NARRAY_METAL_REQUIRE_DEVICE=1 make metal-test` on a physical Apple silicon Mac. `make metal-bench` compares the resident path with Accelerate. See [the benchmark notes](bench/README.md#metal) for measurement details.

## Tests

Run `crystal spec`. The linear algebra comparisons require NumPy in the environment used by `python`.

## License

[MIT](https://github.com/kojix2/narray/blob/main/LICENSE). Maintained by [kojix2](https://github.com/kojix2).
