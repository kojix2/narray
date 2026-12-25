# Operations for NArray
#
# This module provides various array manipulation operations for NArray, including:
# - Reshaping arrays (reshape, reshape!)
# - Transposing arrays (transpose, transpose!)
# - Concatenating arrays (concatenate, vstack, hstack)
# - Masking operations (mask, mask_set)
class NArray(T)
  # Reshapes the array to the new shape.
  #
  # The total number of elements must remain the same.
  # Returns a new array with the same data but new shape.
  #
  # ```
  # arr = NArray(Int32).arange(0, 6)
  # reshaped = arr.reshape([2, 3])
  # reshaped.shape # => [2, 3]
  # reshaped.ndim  # => 2
  # reshaped.size  # => 6
  # reshaped.data  # => [0, 1, 2, 3, 4, 5]
  #
  # arr2 = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # reshaped2 = arr2.reshape([6])
  # reshaped2.shape # => [6]
  # reshaped2.ndim  # => 1
  # ```
  #
  # Raises `ArgumentError` if the new shape has a different number of elements.
  #
  # See also: `NArray#reshape!`.
  def reshape(new_shape : ::Array(Int32)) : NArray(T)
    NArray(T).from_storage(Layout.reshape(new_shape, size), elements.dup)
  end

  # Reshapes the array to the new shape in-place.
  #
  # The total number of elements must remain the same.
  # Modifies the array's shape in-place, keeping the same data.
  #
  # ```
  # arr = NArray(Int32).arange(0, 6)
  # arr.reshape!([2, 3])
  # arr.shape # => [2, 3]
  # arr.ndim  # => 2
  # arr.size  # => 6
  # arr.data  # => [0, 1, 2, 3, 4, 5]
  # ```
  #
  # Raises `ArgumentError` if the new shape has a different number of elements.
  #
  # See also: `NArray#reshape`.
  def reshape!(new_shape : ::Array(Int32)) : self
    @shape = Layout.reshape(new_shape, size)
    self
  end

  # Returns the transpose of the array.
  #
  # For 1D arrays, this returns a copy of the array.
  # For 2D arrays, this swaps rows and columns.
  # For higher dimensions, this reverses the order of dimensions.
  #
  # ```
  # # 1D array
  # arr = NArray(Int32).arange(0, 3)
  # transposed = arr.transpose
  # transposed.shape # => [3]
  # transposed.data  # => [0, 1, 2]
  #
  # # 2D array
  # arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # transposed = arr.transpose
  # transposed.shape # => [3, 2]
  # transposed.data  # => [1, 4, 2, 5, 3, 6]
  #
  # # 3D array
  # arr = NArray.new([2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8])
  # transposed = arr.transpose
  # transposed.shape # => [2, 2, 2]
  # transposed.data  # => [1, 5, 3, 7, 2, 6, 4, 8]
  # ```
  #
  # See also: `NArray#transpose!`.
  def transpose : NArray(T)
    transpose((0...ndim).to_a.reverse!)
  end

  def transpose(*axes : Int32) : NArray(T)
    transpose(axes.to_a)
  end

  def transpose(axes : ::Array(Int32)) : NArray(T)
    axes = axes.map { |axis| Layout.axis(axis, ndim) }
    unless axes.size == ndim && axes.uniq.size == ndim
      raise ArgumentError.new("Transpose axes must be a permutation of the dimensions")
    end

    unless size == Layout.size(@shape)
      raise ArgumentError.new("Array data does not match its shape")
    end
    return copy if axes.each_with_index.all? { |axis, index| axis == index }

    result_shape = axes.map { |axis| @shape[axis] }
    return NArray(T).from_storage(result_shape, [] of T) if empty?

    source = elements
    strides = Layout.strides(@shape)
    {% if T == Bool %}
      steps = axes.map { |axis| strides[axis] }
      bits = PackedBits.build_stream(size) do |writer|
        Layout.each_offset(result_shape, steps) { |_, offset| writer.push(source.unsafe_fetch(offset)) }
      end
      return NArray(T).from_storage(result_shape, bits)
    {% else %}
      input = source.to_unsafe
      result = ::Array(T).build(size) do |output|
        if axes.last == ndim - 1
          copy_transpose_runs(input, output, axes, result_shape, strides)
        else
          copy_transpose_planes(input, output, axes, result_shape, strides)
        end
        size
      end
      NArray(T).from_storage(result_shape, result)
    {% end %}
  end

  private def copy_transpose_runs(input, output, axes, result_shape, input_strides)
    width = 1
    outer_rank = ndim
    while outer_rank > 0 && axes[outer_rank - 1] == outer_rank - 1
      outer_rank -= 1
      width *= @shape[outer_rank]
    end

    outer_shape = result_shape.first(outer_rank)
    strides = axes.first(outer_rank).map { |axis| input_strides[axis] }
    Layout.each_offset(outer_shape, strides) do |run, offset|
      (output + run * width).copy_from(input + offset, width)
    end
  end

  private def copy_transpose_planes(input, output, axes, result_shape, input_strides)
    input_inner = ndim - 1
    output_inner = axes.last
    input_inner_position = axes.index(input_inner) || raise ArgumentError.new("Transpose axes must include the last dimension")
    output_strides = Layout.strides(result_shape)

    # Use the fastest axis of each layout as the axes of the tiled copy.
    # All remaining axes choose a plane in the input and the output.
    positions = (0...ndim - 1).reject { |position| position == input_inner_position }
    outer_shape = positions.map { |position| result_shape[position] }
    source_steps = positions.map { |position| input_strides[axes[position]] }
    output_steps = positions.map { |position| output_strides[position] }
    width, height = @shape[input_inner], @shape[output_inner]
    input_stride, output_stride = input_strides[output_inner], output_strides[input_inner_position]

    Layout.each_offset(outer_shape, source_steps) do |plane, input_offset|
      output_offset = 0
      (outer_shape.size - 1).downto(0) do |axis|
        plane, coordinate = plane.divmod(outer_shape[axis])
        output_offset += coordinate * output_steps[axis]
      end
      transpose_plane(input + input_offset, output + output_offset, width, height, input_stride, output_stride)
    end
  end

  private def transpose_plane(input, output, width, height, input_stride, output_stride)
    (0...width).step(16) do |first_column|
      (0...height).step(16) do |first_row|
        columns = {16, width - first_column}.min
        rows = {16, height - first_row}.min
        columns.times do |offset|
          column = first_column + offset
          source = input + first_row.to_i64 * input_stride + column
          target = output + column.to_i64 * output_stride + first_row
          rows.times { |row| target[row] = source[row.to_i64 * input_stride] }
        end
      end
    end
  end

  # Transposes the array in-place.
  #
  # For 1D arrays, this does nothing.
  # For 2D arrays, this swaps rows and columns.
  # For higher dimensions, this reverses the order of dimensions.
  # Note: This method creates a new data array and updates the shape.
  #
  # ```
  # # 1D array - no change
  # arr = NArray(Int32).arange(0, 3)
  # arr.transpose!
  # arr.shape # => [3]
  # arr.data  # => [0, 1, 2]
  #
  # # 2D array
  # arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # arr.transpose!
  # arr.shape # => [3, 2]
  # arr.data  # => [1, 4, 2, 5, 3, 6]
  # ```
  #
  # See also: `NArray#transpose`.
  def transpose! : self
    return self if ndim < 2
    transpose!((0...ndim).to_a.reverse!)
  end

  def transpose!(*axes : Int32) : self
    transpose!(axes.to_a)
  end

  def transpose!(axes : ::Array(Int32)) : self
    result = transpose(axes)
    @shape = result.dimensions
    @data = result.elements
    self
  end

  # Returns a new array containing only the elements where the mask is true.
  #
  # The mask must be a boolean array with the same shape as the original array.
  # The result is a 1D array containing only the elements where the mask is true.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # mask = NArray.new([5], [true, false, true, false, true])
  # result = arr.mask(mask)
  # result.shape # => [3]
  # result.data  # => [1, 3, 5]
  # ```
  #
  # Raises `ArgumentError` if the mask shape does not match the array shape.
  #
  # See also: `NArray#mask_set`, `NArray#mask(&block)`.
  def mask(mask : NArray(Bool)) : NArray(T)
    # Validate that the mask shape matches the array shape
    if mask.dimensions != @shape
      raise ArgumentError.new("Mask shape #{mask.dimensions} does not match array shape #{@shape}")
    end

    bits = mask.elements
    count = bits.count(true)
    source = elements
    result = {% if T == Bool %}
               PackedBits.build_stream(count) do |writer|
                 bits.each_true_run do |start, length|
                   length.times { |index| writer.push(source.unsafe_fetch(start + index)) }
                 end
               end
             {% else %}
               input = source.to_unsafe
               ::Array(T).build(count) do |output|
                 offset = 0
                 bits.each_true_run do |start, length|
                   if length == 1
                     output[offset] = input[start]
                   else
                     (output + offset).copy_from(input + start, length)
                   end
                   offset += length
                 end
                 count
               end
             {% end %}
    NArray(T).from_storage([count], result)
  end

  # Returns a new array containing only the elements that satisfy the given condition.
  #
  # The condition is specified as a block that takes an element and returns a boolean.
  # The result is a 1D array containing only the elements where the block returns true.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # result = arr.mask { |x| x > 2 }
  # result.shape # => [3]
  # result.data  # => [3, 4, 5]
  # ```
  #
  # See also: `NArray#mask(mask)`, `NArray#mask_set`.
  def mask(&block : T -> Bool) : NArray(T)
    # Create a boolean mask based on the block
    mask_array = map { |element| block.call(element) }

    # Use the mask method to get the result
    mask(mask_array)
  end

  # Updates elements in the array where the mask is true with the given value.
  #
  # The mask must be a boolean array with the same shape as the original array.
  # The array is modified in-place.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # mask = NArray.new([5], [true, false, true, false, true])
  # arr.mask_set(mask, 0)
  # arr.data # => [0, 2, 0, 4, 0]
  # ```
  #
  # Raises `ArgumentError` if the mask shape does not match the array shape.
  #
  # See also: `NArray#mask`, `NArray#mask_set(&block)`.
  def mask_set(mask : NArray(Bool), value : T) : self
    # Validate that the mask shape matches the array shape
    if mask.dimensions != @shape
      raise ArgumentError.new("Mask shape #{mask.dimensions} does not match array shape #{@shape}")
    end

    target = elements
    mask.elements.each_true_run do |start, length|
      length.times { |index| target[start + index] = value }
    end

    self
  end

  # Updates elements in the array where the mask is true with values from another array.
  #
  # The mask must be a boolean array with the same shape as the original array.
  # The values array must have the same number of elements as there are true values in the mask.
  # The array is modified in-place.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # mask = NArray.new([5], [true, false, true, false, true])
  # values = NArray.new([3], [10, 20, 30])
  # arr.mask_set(mask, values)
  # arr.data # => [10, 2, 20, 4, 30]
  # ```
  #
  # Raises `ArgumentError` if the mask shape does not match the array shape.
  # Raises `ArgumentError` if the values array does not have the correct number of elements.
  #
  # See also: `NArray#mask`, `NArray#mask_set(mask, value)`.
  def mask_set(mask : NArray(Bool), values : NArray(T)) : self
    # Validate that the mask shape matches the array shape
    if mask.dimensions != @shape
      raise ArgumentError.new("Mask shape #{mask.dimensions} does not match array shape #{@shape}")
    end

    bits = mask.elements
    true_count = bits.count(true)

    # Validate that the values array has the correct number of elements
    if values.size != true_count
      raise ArgumentError.new("Values array size (#{values.size}) does not match the number of true values in the mask (#{true_count})")
    end

    target = elements
    source = values.elements
    value_index = 0
    bits.each_true_run do |start, length|
      length.times do |index|
        target[start + index] = source[value_index]
        value_index += 1
      end
    end

    self
  end

  # Updates elements in the array that satisfy the given condition with the given value.
  #
  # The condition is specified as a block that takes an element and returns a boolean.
  # The array is modified in-place.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # arr.mask_set(0) { |x| x > 2 }
  # arr.data # => [1, 2, 0, 0, 0]
  # ```
  #
  # See also: `NArray#mask`, `NArray#mask_set(mask, value)`.
  def mask_set(value : T, &block : T -> Bool) : self
    # Create a boolean mask based on the block
    mask_array = map { |element| block.call(element) }

    # Use the mask_set method to update the values
    mask_set(mask_array, value)
  end

  # Concatenates arrays along the specified axis.
  #
  # The arrays must have the same shape except for the dimension corresponding to axis.
  #
  # ```
  # # 1D arrays
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [4, 5, 6])
  # c = NArray.concatenate([a, b])
  # c.shape # => [6]
  # c.data  # => [1, 2, 3, 4, 5, 6]
  #
  # # 2D arrays along axis 0 (rows)
  # a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # b = NArray.new([1, 3], [7, 8, 9])
  # c = NArray.concatenate([a, b])
  # c.shape # => [3, 3]
  # c.data  # => [1, 2, 3, 4, 5, 6, 7, 8, 9]
  #
  # # 2D arrays along axis 1 (columns)
  # a = NArray.new([2, 2], [1, 2, 3, 4])
  # b = NArray.new([2, 3], [5, 6, 7, 8, 9, 10])
  # c = NArray.concatenate([a, b], 1)
  # c.shape # => [2, 5]
  # c.data  # => [1, 2, 5, 6, 7, 3, 4, 8, 9, 10]
  # ```
  #
  # Raises `ArgumentError` if:
  # - The array of arrays is empty
  # - The axis is out of bounds
  # - The arrays have different numbers of dimensions
  # - The arrays have different shapes except for the concatenation axis
  #
  # See also: `NArray.vstack`, `NArray.hstack`.
  def self.concatenate(arrays : ::Array(NArray(T)), axis = 0) : NArray(T) forall T
    raise ArgumentError.new("Cannot concatenate an empty list") if arrays.empty?
    first_shape = arrays.first.dimensions
    axis = Layout.axis(axis, first_shape.size)
    arrays.each do |array|
      unless array.ndim == first_shape.size && first_shape.each_with_index.all? { |length, dim| dim == axis || array.dimensions[dim] == length }
        raise ArgumentError.new("All arrays must have the same shape except for the concatenation axis")
      end
    end

    result_shape = first_shape.dup
    result_shape[axis] = arrays.sum(&.dimensions[axis])
    count = Layout.size(result_shape)
    return NArray(T).from_storage(result_shape, [] of T) if count == 0

    # Each input contributes one contiguous run per block of axes before `axis`.
    inner = first_shape[(axis + 1)..].product
    outer = first_shape[...axis].product
    runs = arrays.map { |array| {array.elements, array.dimensions[axis] * inner} }
    result = {% if T == Bool %}
               PackedBits.build_stream(count) do |writer|
                 each_concatenation_run(runs, outer) do |source, offset, width|
                   width.times { |index| writer.push(source.unsafe_fetch(offset + index)) }
                 end
               end
             {% else %}
               ::Array(T).build(count) do |buffer|
                 output = buffer
                 each_concatenation_run(runs, outer) do |source, offset, width|
                   output.copy_from(source.to_unsafe + offset, width)
                   output += width
                 end
                 count
               end
             {% end %}
    NArray(T).from_storage(result_shape, result)
  end

  private def self.each_concatenation_run(runs, outer : Int32, &)
    outer.times do |block|
      runs.each do |source, width|
        yield source, block * width, width if width > 0
      end
    end
  end

  # Stacks arrays vertically (along the first axis).
  #
  # For 1D arrays, this converts them to 2D arrays with one row each.
  # For higher dimensions, this is equivalent to `concatenate(arrays, 0)`.
  #
  # ```
  # # 1D arrays
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [4, 5, 6])
  # c = NArray.vstack([a, b])
  # c.shape # => [2, 3]
  # c.data  # => [1, 2, 3, 4, 5, 6]
  #
  # # 2D arrays
  # a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # b = NArray.new([1, 3], [7, 8, 9])
  # c = NArray.vstack([a, b])
  # c.shape # => [3, 3]
  # c.data  # => [1, 2, 3, 4, 5, 6, 7, 8, 9]
  # ```
  #
  # See also: `NArray.hstack`, `NArray.concatenate`.
  def self.vstack(arrays : ::Array(NArray(T))) : NArray(T) forall T
    concatenate(arrays.map { |array| array.ndim < 2 ? array.reshape([1, array.size]) : array })
  end

  # Stacks arrays horizontally (along the second axis).
  #
  # For 1D arrays, this concatenates them along the first axis.
  # For 2D arrays, this concatenates them along the second axis (columns).
  # For higher dimensions, this is equivalent to `concatenate(arrays, 1)`.
  #
  # ```
  # # 1D arrays
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [4, 5, 6])
  # c = NArray.hstack([a, b])
  # c.shape # => [6]
  # c.data  # => [1, 2, 3, 4, 5, 6]
  #
  # # 2D arrays
  # a = NArray.new([2, 2], [1, 2, 3, 4])
  # b = NArray.new([2, 3], [5, 6, 7, 8, 9, 10])
  # c = NArray.hstack([a, b])
  # c.shape # => [2, 5]
  # c.data  # => [1, 2, 5, 6, 7, 3, 4, 8, 9, 10]
  # ```
  #
  # See also: `NArray.vstack`, `NArray.concatenate`.
  def self.hstack(arrays : ::Array(NArray(T))) : NArray(T) forall T
    vectors = arrays.map { |array| array.ndim == 0 ? array.flatten : array }
    concatenate(vectors, vectors.first?.try(&.ndim) == 1 ? 0 : 1)
  end

  # Returns a boolean mask for equality with a value.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 2, 1])
  # mask = arr.eq(2)
  # mask.data # => [false, true, false, true, false]
  # ```
  #
  # See also: `NArray#ne`, `NArray#==`.
  def eq(value : T | Number | Complex | Bool) : NArray(Bool)
    map { |element| element == value }
  end

  # Returns a boolean mask for equality with another array.
  #
  # The arrays must be broadcast compatible.
  #
  # ```
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [1, 3, 3])
  # mask = a.eq(b)
  # mask.data # => [true, false, true]
  # ```
  #
  # Raises `ArgumentError` if the arrays cannot be broadcast together.
  #
  # See also: `NArray#ne`, `NArray#==`.
  def eq(other : NArray(U)) : NArray(Bool) forall U
    zip_map(other) { |a, b| a == b }
  end

  # Returns a boolean mask for inequality with a value.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 2, 1])
  # mask = arr.ne(2)
  # mask.data # => [true, false, true, false, true]
  # ```
  #
  # See also: `NArray#eq`, `NArray#!=`.
  def ne(value : T | Number | Complex | Bool) : NArray(Bool)
    map { |element| element != value }
  end

  # Returns a boolean mask for inequality with another array.
  #
  # The arrays must be broadcast compatible.
  #
  # ```
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [1, 3, 3])
  # mask = a.ne(b)
  # mask.data # => [false, true, false]
  # ```
  #
  # Raises `ArgumentError` if the arrays cannot be broadcast together.
  #
  # See also: `NArray#eq`, `NArray#!=`.
  def ne(other : NArray(U)) : NArray(Bool) forall U
    zip_map(other) { |a, b| a != b }
  end

  # Returns a boolean mask for greater than a value.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # mask = arr.gt(3)
  # mask.data # => [false, false, false, true, true]
  # ```
  #
  # See also: `NArray#ge`, `NArray#>`.
  def gt(value : T | Number | Complex | Bool) : NArray(Bool)
    map { |element| element > value }
  end

  # Returns a boolean mask for greater than another array.
  #
  # The arrays must be broadcast compatible.
  #
  # ```
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [0, 2, 4])
  # mask = a.gt(b)
  # mask.data # => [true, false, false]
  # ```
  #
  # Raises `ArgumentError` if the arrays cannot be broadcast together.
  #
  # See also: `NArray#ge`, `NArray#>`.
  def gt(other : NArray(U)) : NArray(Bool) forall U
    zip_map(other) { |a, b| a > b }
  end

  # Returns a boolean mask for greater than or equal to a value.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # mask = arr.ge(3)
  # mask.data # => [false, false, true, true, true]
  # ```
  #
  # See also: `NArray#gt`, `NArray#>=`.
  def ge(value : T | Number | Complex | Bool) : NArray(Bool)
    map { |element| element >= value }
  end

  # Returns a boolean mask for greater than or equal to another array.
  #
  # The arrays must be broadcast compatible.
  #
  # ```
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [0, 2, 4])
  # mask = a.ge(b)
  # mask.data # => [true, true, false]
  # ```
  #
  # Raises `ArgumentError` if the arrays cannot be broadcast together.
  #
  # See also: `NArray#gt`, `NArray#>=`.
  def ge(other : NArray(U)) : NArray(Bool) forall U
    zip_map(other) { |a, b| a >= b }
  end

  # Returns a boolean mask for less than a value.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # mask = arr.lt(3)
  # mask.data # => [true, true, false, false, false]
  # ```
  #
  # See also: `NArray#le`, `NArray#<`.
  def lt(value : T | Number | Complex | Bool) : NArray(Bool)
    map { |element| element < value }
  end

  # Returns a boolean mask for less than another array.
  #
  # The arrays must be broadcast compatible.
  #
  # ```
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [0, 2, 4])
  # mask = a.lt(b)
  # mask.data # => [false, false, true]
  # ```
  #
  # Raises `ArgumentError` if the arrays cannot be broadcast together.
  #
  # See also: `NArray#le`, `NArray#<`.
  def lt(other : NArray(U)) : NArray(Bool) forall U
    zip_map(other) { |a, b| a < b }
  end

  # Returns a boolean mask for less than or equal to a value.
  #
  # ```
  # arr = NArray.new([5], [1, 2, 3, 4, 5])
  # mask = arr.le(3)
  # mask.data # => [true, true, true, false, false]
  # ```
  #
  # See also: `NArray#lt`, `NArray#<=`.
  def le(value : T | Number | Complex | Bool) : NArray(Bool)
    map { |element| element <= value }
  end

  # Returns a boolean mask for less than or equal to another array.
  #
  # The arrays must be broadcast compatible.
  #
  # ```
  # a = NArray.new([3], [1, 2, 3])
  # b = NArray.new([3], [0, 2, 4])
  # mask = a.le(b)
  # mask.data # => [false, true, true]
  # ```
  #
  # Raises `ArgumentError` if the arrays cannot be broadcast together.
  #
  # See also: `NArray#lt`, `NArray#<=`.
  def le(other : NArray(U)) : NArray(Bool) forall U
    zip_map(other) { |a, b| a <= b }
  end

  # Operator overloads for comparison operations

  # Compares shapes and all corresponding elements. Use `eq` for an element-wise mask.
  def ==(other : NArray) : Bool
    same_values?(other)
  end

  # Greater than operator (>)
  def >(other : NArray(T)) : NArray(Bool)
    gt(other)
  end

  # Greater than or equal to operator (>=)
  def >=(other : NArray(T)) : NArray(Bool)
    ge(other)
  end

  # Less than operator (<)
  def <(other : NArray(T)) : NArray(Bool)
    lt(other)
  end

  # Less than or equal to operator (<=)
  def <=(other : NArray(T)) : NArray(Bool)
    le(other)
  end

  # Compares a zero-dimensional array with a scalar. Numeric arrays cast the
  # scalar to their element type before comparison.
  def ==(value other : T | Number | Complex | Bool) : Bool
    return false unless ndim == 0

    {% if !T.union? && (T <= Number || T == Complex || T == Bool) %}
      elements[0] == self.class.convert(other)
    {% else %}
      elements[0] == other
    {% end %}
  end

  # Greater than operator (>) with scalar
  def >(value other : T | Number | Complex | Bool) : NArray(Bool)
    gt(other)
  end

  # Greater than or equal to operator (>=) with scalar
  def >=(value other : T | Number | Complex | Bool) : NArray(Bool)
    ge(other)
  end

  # Less than operator (<) with scalar
  def <(value other : T | Number | Complex | Bool) : NArray(Bool)
    lt(other)
  end

  # Less than or equal to operator (<=) with scalar
  def <=(value other : T | Number | Complex | Bool) : NArray(Bool)
    le(other)
  end
end
