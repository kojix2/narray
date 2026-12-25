# NArray

[![build](https://github.com/kojix2/narray/actions/workflows/test.yml/badge.svg)](https://github.com/kojix2/narray/actions/workflows/test.yml)

A multi-dimensional numerical array library for Crystal language. Inspired by NumPy and Numo::NArray, it can be used for scientific computing, data analysis, machine learning, and more.

## Features

- Support for multi-dimensional arrays (N-dimensional arrays)
- Various array creation functions (zeros, ones, arange, linspace, etc.)
- Array manipulation functions (reshape, transpose, concatenate, etc.)
- Mathematical operations (basic arithmetic operations, element-wise functions)
- Broadcasting support for operations between arrays of different shapes
- Linear algebra functions (matrix multiplication, determinant, inverse, eigenvalues, SVD)
- Statistical functions (mean, variance, standard deviation, etc.)
- Mask operations for conditional selection and modification of array elements

## Installation

1. Add the dependency to your `shard.yml`:

   ```yaml
   dependencies:
     narray:
       github: kojix2/narray
   ```

2. Run `shards install`

## Usage

### Typed arrays

Use `NArray(T)` with a Crystal element type such as `Int32`, `Float64`, `Complex`, or `Bool`. Supply the element type for constructors such as `NArray(Float64).zeros(2, 3)`. When you pass a Crystal array of data to `NArray.new(shape, data)`, Crystal infers the element type from the data.

```crystal
require "narray"

a : NArray(Float64) = NArray(Float64)[[1, 2, 3], [4, 5, 6]]
b = NArray(Int32).new(2, 3).seq
a[1, true].to_a                        # => [4.0, 5.0, 6.0]
a.slice(1, true).shape                 # => [1, 3]
a.sum(axis: -1).to_a                   # => [6.0, 15.0]
a.mean(axis: 0, keepdims: true).shape  # => [1, 3]
a.dot(a.transpose).to_a                # => [14.0, 32.0, 32.0, 77.0]
a[a.gt(3.0)].to_a                      # => [4.0, 5.0, 6.0]
```

The API includes typed creation and casts, indexed and mask assignment, shape manipulation (`repeat`, `tile`, `split`, `diff`), axis reductions and sorting, triangular and diagonal operations, covariance, and element-wise functions in `NArray::Math`. Reductions without an axis return a scalar. Passing an axis returns an NArray, including a rank-zero array when all dimensions are reduced. Use `extract` to read a rank-zero array, such as the result of a vector dot product. `std` uses population standard deviation, while `stddev` and `var` default to sample statistics.

Crystal conventions and storage choices affect a few APIs.

- `to_a` returns a flat Crystal array. Pass the desired nested type, such as `Array(Array(Float64))`, to reconstruct nested arrays.
- `NArray.new(shape, data)` copies its input arrays. The `shape` and `data` accessors return snapshots, so resizing or assigning into those Crystal arrays leaves the NArray unchanged.
- `a[[row, col]]` keeps the coordinate form. Use `a[row, col]` for the same lookup or `a.take(indices, axis: ...)` to gather indices along an axis.
- `view` shares contiguous storage. Slicing, reshape, diagonal extraction, and transpose return contiguous copies. Use bracket assignment, `fill`, or explicit mutation methods such as `add!` and `reshape!` to update an array.
- `==` produces an element-wise mask. Use `same_values?` to compare shape and data as a single boolean.
- Binary I/O uses `Bytes` and an explicit `IO::ByteFormat`. `NArray(Bool)` stores one Crystal `Bool` per element. Complex arrays use Crystal's double-precision `Complex`.
- Pass a seeded Crystal `Random` to `rand` or `rand_norm` for repeatable sampling.

The API follows the corresponding numerical operations in [numo-narray-alt](https://github.com/yoshoku/numo-narray-alt). Crystal's generic types, contiguous storage, explicit mutation, and byte formats serve the roles of Ruby-specific type dispatch, strided views, in-place flags, and binary state.

### Creating Arrays

```crystal
require "narray"

# Create arrays with different methods
zeros = NArray(Float64).zeros([2, 3])      # 2x3 array filled with zeros
ones = NArray(Float64).ones([2, 3])        # 2x3 array filled with ones
range = NArray(Int32).arange(0, 10, 2)     # [0, 2, 4, 6, 8]
linear = NArray(Float64).linspace(0, 1, 5) # [0.0, 0.25, 0.5, 0.75, 1.0]

# Create array from existing data
data = [1, 2, 3, 4, 5, 6]
arr = NArray.new([2, 3], data)            # 2x3 array with the given data
```

### Array Operations

```crystal
# Basic array information
arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
puts arr.shape                          # [2, 3]
puts arr.ndim                           # 2
puts arr.size                           # 6

# Accessing elements
puts arr.at([0, 0])                     # 1
puts arr.at(0, 0)                       # 1 (variadic indices)
puts arr[[0, 0]]                        # 1 (bracket notation)
puts arr[[1, 2]]                        # 6

# Slicing arrays
sub_arr = arr.slice([0..1, 1..2])       # Slice with range indices
row = arr.slice([0, true])              # Select entire row with its axis retained
col = arr.slice([true, 1])              # Select entire column
last_row = arr.slice([-1, true])        # Select last row (negative indices count from the end)
sub_matrix = arr.slice([-2..-1, 0..1])  # Select last two rows and first two columns

# Setting slices
new_data = NArray.new([2, 2], [100, 200, 300, 400])
arr.slice_set([0..1, 0..1], new_data)   # Replace top-left 2x2 submatrix
arr[[0..1, 0..1]] = new_data            # Same operation using bracket notation
row_data = NArray.new([1, 3], [100, 200, 300])
arr.slice_set([0, true], row_data)      # Replace entire first row
col_data = NArray.new([2, 1], [500, 600])
arr.slice_set([true, 1], col_data)      # Replace entire second column
arr.slice_set([-1, true], row_data)     # Replace last row (negative index)
single_element = NArray.new([1, 1], [999])
arr.slice_set([-2, -3], single_element) # Replace element at second-to-last row, third-to-last column

# Reshaping arrays
reshaped = arr.reshape([3, 2])          # 3x2 array with the same data
transposed = arr.transpose              # 3x2 array, transposed

# Combining arrays
a = NArray.new([2, 2], [1, 2, 3, 4])
b = NArray.new([2, 2], [5, 6, 7, 8])
vertical = NArray.vstack([a, b])        # Stack arrays vertically
horizontal = NArray.hstack([a, b])      # Stack arrays horizontally
combined = NArray.concatenate([a, b], 0) # Concatenate along first axis
```

### Mathematical Operations

```crystal
a = NArray.new([2, 2], [1, 2, 3, 4])
b = NArray.new([2, 2], [5, 6, 7, 8])

# Element-wise operations
sum = a + b                             # Element-wise addition
diff = a - b                            # Element-wise subtraction
product = a * b                         # Element-wise multiplication
quotient = a / b                        # Element-wise division

# Element-wise operations (in-place)
a.add!(b)                               # Element-wise addition (in-place)
a.subtract!(b)                          # Element-wise subtraction (in-place)
a.multiply!(b)                          # Element-wise multiplication (in-place)
a.divide!(b)                            # Element-wise division (in-place)

# Scalar operations
scaled = a * 2                          # Multiply each element by 2
offset = a + 5                          # Add 5 to each element

# Scalar operations (in-place)
a.add!(5)                               # Add 5 to each element (in-place)
a.multiply!(2)                          # Multiply each element by 2 (in-place)
```

### Mask Operations

```crystal
# Create a sample array
arr = NArray.new([5], [1, 2, 3, 4, 5])

# Create a mask using comparison operators
mask = arr.gt(3)                        # [false, false, false, true, true]
mask2 = arr.eq(2)                       # [false, true, false, false, false]

# Use the mask to select elements
result = arr.mask(mask)                 # [4, 5]

# Use a block to create a mask
even_numbers = arr.mask { |x| x.even? } # [2, 4]

# Update elements using a mask
arr.mask_set(mask, 0)                   # arr becomes [1, 2, 3, 0, 0]

# Update elements using a block
arr.mask_set(100) { |x| x < 3 }         # arr becomes [100, 100, 3, 0, 0]

# Compare arrays
a = NArray.new([3], [1, 2, 3])
b = NArray.new([3], [3, 2, 1])
eq_mask = a.eq(b)                 # [false, true, false]
common = a.mask(eq_mask)                # [2]

# Broadcasting with comparison operators
c = NArray.new([2, 1], [1, 2])
d = NArray.new([1, 3], [0, 1, 2])
broadcast_mask = c.gt(d)          # 2D boolean array with broadcasting
```

### Broadcasting Operations

```crystal
row = NArray.new([1, 3], [1, 2, 3])   # Row with shape [1, 3]
column = NArray.new([3, 1], [1, 2, 3]) # 2D array with shape [3, 1]
result = row + column                   # Broadcasting: result has shape [3, 3]

# You can also broadcast in-place operations
a = NArray.new([2, 2], [1, 2, 3, 4])
b = NArray.new([1, 2], [10, 20])      # Row with shape [1, 2]
a.add!(b)                               # Broadcasting: a becomes [[11, 22], [13, 24]]

# Matrix operations
dot_product = NArray.dot(a, b.transpose)  # Matrix multiplication
det = NArray.det(a)                     # Matrix determinant
inv = NArray.inv(a)                     # Matrix inverse
eigenvalues, eigenvectors = NArray.eig(a) # Eigenvalues and eigenvectors
u, s, vt = NArray.svd(a)                # Singular Value Decomposition

# Statistical operations
puts a.sum                              # Sum of all elements
puts a.mean                             # Mean value
puts a.min                              # Minimum value
puts a.max                              # Maximum value
puts a.std                              # Standard deviation
```

## Current Implementation Status

- ✅ Basic multi-dimensional array class
- ✅ Array access and slicing (element access, range slicing, dimension selection)
- ✅ Array manipulation functions (reshape, transpose, concatenate)
- ✅ Mathematical operations (arithmetic, statistics)
- ✅ Broadcasting support for operations between arrays of different shapes
- ✅ Basic linear algebra (dot product)
- ✅ Advanced linear algebra (determinant, inverse, eigenvalues, SVD)
- ✅ Mask operations for conditional selection and modification
- 🔄 Advanced features (in progress)

## Future Development

This library is being developed incrementally:

1. ✅ Implementation of basic multi-dimensional array class
2. ✅ Implementation of array access and slicing
   - ✅ Element access with indices
   - ✅ Range-based slicing
   - ✅ Negative indices (counting from the end)
   - ✅ Dimension selection with boolean flags
3. ✅ Implementation of array manipulation functions
4. ✅ Implementation of mathematical operations
5. ✅ Implementation of advanced linear algebra functions
   - ✅ Inverse matrices, determinants
   - ✅ Eigenvalues, eigenvectors
   - ✅ Matrix decompositions (SVD)
6. ✅ Implementation of mask operations
   - ✅ Conditional selection of elements
   - ✅ Conditional modification of elements
   - ✅ Comparison operators for creating masks
7. 🔄 Implementation of advanced features
   - Fourier transforms
   - Interpolation, extrapolation

## Verification

The test suite includes automatic verification against NumPy for linear algebra functions. The tests run Python code directly from Crystal to compare results with NumPy, ensuring numerical accuracy and consistency.

This approach allows for continuous verification of:
- Determinant calculation
- Matrix inversion
- Eigenvalue decomposition
- Singular Value Decomposition (SVD)

## Contributing

1. Fork it (<https://github.com/kojix2/narray/fork>)
2. Create your feature branch (`git checkout -b my-new-feature`)
3. Commit your changes (`git commit -am 'Add some feature'`)
4. Push to the branch (`git push origin my-new-feature`)
5. Create a new Pull Request
6. Consider adding verification scripts for new functionality

## Contributors

- [kojix2](https://github.com/kojix2) - creator and maintainer
