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
    shape = Layout.reshape(new_shape, size)
    NArray(T).from_storage(shape, @buffer.snapshot)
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
    if ndim == 2 && !empty?
      rows, cols = @shape
      shape = [cols, rows]
      if (projection = @buffer.projection) && (storage = projection.untransposed_matrix_data(rows, cols))
        return NArray(T).from_storage(shape, Buffer(T).new(storage, true, arena: @buffer.arena))
      end
      return project(shape, [1, cols])
    end
    transpose((0...ndim).to_a.reverse!)
  end

  # Permutes the axes into the given order. Each old axis must appear once.
  #
  # ```
  # a = NArray(Int32).zeros(2, 3, 4)
  # a.transpose(2, 0, 1).shape # => [4, 2, 3]
  # ```
  def transpose(*axes : Int32) : NArray(T)
    transpose(axes.to_a)
  end

  # Permutes axes from an array of indices. Axis numbers can be negative.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.transpose([-1, 0]).to_a(Array(Array(Int32))) # => [[1, 3], [2, 4]]
  # ```
  def transpose(axes : ::Array(Int32)) : NArray(T)
    axes = axes.map { |axis| Layout.axis(axis, ndim) }
    unless axes.size == ndim && axes.uniq.size == ndim
      raise ArgumentError.new("Transpose axes must be a permutation of the dimensions")
    end

    return reshape(@shape) if axes.each_with_index.all? { |axis, index| axis == index }

    result_shape = axes.map { |axis| @shape[axis] }
    return NArray(T).from_storage(result_shape, [] of T) if empty?

    return transpose if ndim == 2 && axes[0] == 1

    strides = Layout.strides(@shape)
    project(result_shape, axes.map { |axis| strides[axis] })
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

  # Permutes the receiver's axes in place, using positional indices.
  #
  # ```
  # a = NArray(Int32).zeros(2, 3, 4)
  # a.transpose!(2, 0, 1)
  # a.shape # => [4, 2, 3]
  # ```
  def transpose!(*axes : Int32) : self
    transpose!(axes.to_a)
  end

  # Permutes the receiver's axes in place using an array of axis indices.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.transpose!([1, 0])
  # a.to_a # => [1, 3, 2, 4]
  # ```
  def transpose!(axes : ::Array(Int32)) : self
    result = transpose(axes)
    @shape = result.dimensions
    @buffer = result.buffer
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

    target = mutable_elements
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

    target = mutable_elements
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
               output = PackedBits.new(count)
               written = 0
               each_concatenation_run(runs, outer) do |source, offset, width|
                 output.copy_run_from(source, offset, written, width)
                 written += width
               end
               output
             {% else %}
               NArray(T).build_buffer(count) do |output|
                 each_concatenation_run(runs, outer) do |source, offset, width|
                   output.copy_from(source.to_unsafe + offset, width)
                   output += width
                 end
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

  # Only built-in comparisons can bypass per-element buffer access. Keep
  # projections lazy and preserve the usual comparison rules for mixed types.
  private def compare_scalar(value : U, & : T, U -> Bool) : NArray(Bool) forall U
    {% if T == U && (T == Float32 || T == Float64 || T == Int32) %}
      unless @buffer.projection
        source = elements
        return NArray(Bool).build(@shape.dup, source.size) do |i|
          yield source.unsafe_fetch(i), value
        end
      end
    {% end %}
    map { |element| yield element, value }
  end

  # For 32-bit inputs LLVM packs the existing zip_map loop more efficiently.
  private def compare_array(other : NArray(U), & : T, U -> Bool) : NArray(Bool) forall U
    {% if T == Float64 && U == Float64 %}
      if @shape == other.dimensions && size == other.size
        left = elements
        right = other.elements
        return NArray(Bool).build(@shape.dup, left.size) do |i|
          yield left.unsafe_fetch(i), right.unsafe_fetch(i)
        end
      end
    {% end %}
    zip_map(other) { |a, b| yield a, b }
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
    compare_scalar(value) { |a, b| a == b }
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
    {% if (T == Float32 || T == Int32) && U == T && flag?(:linux) && flag?(:x86_64) &&
            compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
      if @shape == other.dimensions && size == other.size && size >= 1024 && CpuFeatures::AVX2
        bits = equal_32bit_avx2(elements.to_unsafe, other.elements.to_unsafe, size)
        return NArray(Bool).from_storage(@shape.dup, bits)
      end
    {% end %}
    compare_array(other) { |a, b| a == b }
  end

  {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
    @[TargetFeature("+avx2")]
    private def equal_32bit_avx2(left : Pointer(T), right : Pointer(T), count : Int32) : PackedBits
      bits = PackedBits.build_full_words(count) do |offset|
        word = 0_u32
        \{% for lane in 0..3 %}
          first = left + offset + \{{8 * lane}}
          second = right + offset + \{{8 * lane}}
          mask = 0_u32
          \{% if T == Float32 %}
            # EQ_OQ compares ordered values and returns false for NaNs.
            asm("vmovups ($1), %ymm0
                 vmovups ($2), %ymm1
                 vcmpps $$0, %ymm1, %ymm0, %ymm0
                 vmovmskps %ymm0, $0"
                : "=r"(mask) : "r"(first), "r"(second) : "ymm0", "ymm1", "memory" : "volatile")
          \{% else %}
            asm("vmovups ($1), %ymm0
                 vmovups ($2), %ymm1
                 vpcmpeqd %ymm1, %ymm0, %ymm0
                 vmovmskps %ymm0, $0"
                : "=r"(mask) : "r"(first), "r"(second) : "ymm0", "ymm1", "memory" : "volatile")
          \{% end %}
          word |= mask << \{{8 * lane}}
        \{% end %}
        word
      end

      (count - count % PackedBits::WORD_BITS).upto(count - 1) do |i|
        bits.unsafe_put(i, left[i] == right[i])
      end
      bits
    end
  {% end %}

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
    compare_scalar(value) { |a, b| a != b }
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
    compare_array(other) { |a, b| a != b }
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
    compare_scalar(value) { |a, b| a > b }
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
    compare_array(other) { |a, b| a > b }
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
    compare_scalar(value) { |a, b| a >= b }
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
    compare_array(other) { |a, b| a >= b }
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
    compare_scalar(value) { |a, b| a < b }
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
    compare_array(other) { |a, b| a < b }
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
    compare_scalar(value) { |a, b| a <= b }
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
    compare_array(other) { |a, b| a <= b }
  end

  # Operator overloads for comparison operations

  # Compares shapes and all corresponding elements. Use `eq` for an element-wise mask.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # (a == NArray(Int32)[1, 2]) # => true
  # (a == NArray(Int32)[1, 3]) # => false
  # ```
  def ==(other : NArray) : Bool
    same_values?(other)
  end

  # Greater than operator (>)
  #
  # ```
  # a = NArray(Int32)[1, 3]
  # (a > NArray(Int32)[2, 2]).to_a # => [false, true]
  # ```
  def >(other : NArray(T)) : NArray(Bool)
    gt(other)
  end

  # Greater than or equal to operator (>=)
  #
  # ```
  # a = NArray(Int32)[1, 3]
  # (a >= NArray(Int32)[2, 3]).to_a # => [false, true]
  # ```
  def >=(other : NArray(T)) : NArray(Bool)
    ge(other)
  end

  # Less than operator (<)
  #
  # ```
  # a = NArray(Int32)[1, 3]
  # (a < NArray(Int32)[2, 2]).to_a # => [true, false]
  # ```
  def <(other : NArray(T)) : NArray(Bool)
    lt(other)
  end

  # Less than or equal to operator (<=)
  #
  # ```
  # a = NArray(Int32)[1, 3]
  # (a <= NArray(Int32)[1, 2]).to_a # => [true, false]
  # ```
  def <=(other : NArray(T)) : NArray(Bool)
    le(other)
  end

  # Compares a zero-dimensional array with a scalar. Numeric arrays cast the
  # scalar to their element type before comparison.
  #
  # ```
  # (NArray(Int32).cast(5) == 5) # => true
  # (NArray(Int32)[5] == 5)      # => false
  # ```
  def ==(value other : T | Number | Complex | Bool) : Bool
    return false unless ndim == 0

    {% if !T.union? && (T <= Number || T == Complex || T == Bool) %}
      elements[0] == self.class.convert(other)
    {% else %}
      elements[0] == other
    {% end %}
  end

  # Greater than operator (>) with scalar
  #
  # ```
  # a = NArray(Int32)[1, 2, 3]
  # (a > 2).to_a # => [false, false, true]
  # ```
  def >(value other : T | Number | Complex | Bool) : NArray(Bool)
    gt(other)
  end

  # Greater than or equal to operator (>=) with scalar
  #
  # ```
  # a = NArray(Int32)[1, 2, 3]
  # (a >= 2).to_a # => [false, true, true]
  # ```
  def >=(value other : T | Number | Complex | Bool) : NArray(Bool)
    ge(other)
  end

  # Less than operator (<) with scalar
  #
  # ```
  # a = NArray(Int32)[1, 2, 3]
  # (a < 2).to_a # => [true, false, false]
  # ```
  def <(value other : T | Number | Complex | Bool) : NArray(Bool)
    lt(other)
  end

  # Less than or equal to operator (<=) with scalar
  #
  # ```
  # a = NArray(Int32)[1, 2, 3]
  # (a <= 2).to_a # => [true, true, false]
  # ```
  def <=(value other : T | Number | Complex | Bool) : NArray(Bool)
    le(other)
  end
end
