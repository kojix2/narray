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

Use `NArray(T)` to choose the element type, or `NArray.new(shape, data)` to infer it from a Crystal array. `shape` and `data` return copies. Use `a[-1]` to read the last element or `a.view` to share element storage.

Use `==` and `!=` for whole-array comparisons, and `eq` and `ne` for element-wise masks. A zero-dimensional NArray can also compare with a scalar.

Use `inplace` to update the receiver with one of `+`, `-`, `*`, or `/`.

```crystal
a.inplace + offset # updates a and returns it
a.inplace * 2      # updates a again
```

The right operand can be a scalar or an array of the same element type. Later operators in the expression use ordinary array arithmetic.

For more examples, see the [sample programs](examples/).

## Scoped arenas (Experimental)

Use `NArray::Arena.open` to group temporary arrays with the same lifetime. Inside the block, new fixed-width numeric, complex, and packed boolean array data uses native memory released at block exit, including on exceptions.

```crystal
total = NArray::Arena.open do
  (a + offset).abs.sum
end

saved = NArray::Arena.open do
  (a + offset).copy
end
```

Use `copy` inside the block to keep an independent array afterward. Views retain the lifetime of their source, and accessing arena data after the block raises `NArray::Arena::ClosedError`. Arenas are local to the calling fiber and can be nested. Existing arrays retain their storage lifetime when updated inside an arena.

The optional `chunk_size:` keyword sets the minimum chunk size in bytes. For a loop, put `Arena.open` around the loop and use a nested `Arena.open` for each group of temporary arrays. Each inner scope invalidates its arrays and makes its chunks available for reuse. The outer scope releases the native memory when it ends. Array metadata and elements containing Crystal references use GC-managed memory.

## Optional BLAS acceleration

On Linux, macOS, and FreeBSD, NArray looks for a shared CBLAS library at runtime. It uses OpenBLAS or another compatible provider for `Float32`, `Float64`, and `Complex` inner products and matrix multiplication through `dot` and `matmul`. On x86-64 Linux, dense floating-point products that fit the available AVX2 tiles and the L1 data cache can use the Crystal kernel directly. Missing libraries or functions fall back to Crystal kernels. BLAS may round floating-point results differently because it can change the order of operations.

`NArray.blas_library` reports the loaded library, or `nil` if none is available. Set `NARRAY_BLAS` before starting the program to override discovery.

- `NARRAY_BLAS=/path/to/libopenblas.so` selects a shared library with the LP64 CBLAS interface (32-bit BLAS integers).
- `NARRAY_BLAS=0` uses the Crystal kernels.

Use the provider's thread settings, such as `OPENBLAS_NUM_THREADS`, to control its parallelism.

## Tests

Run `crystal spec`. The linear algebra comparisons require NumPy in the environment used by `python`.

## License

[MIT](LICENSE). Maintained by [kojix2](https://github.com/kojix2).
