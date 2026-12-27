class NArray(T)
  # Gives the same elements a new shape. The product of the dimensions must still match the element count.
  #
  # ```
  # a = NArray(Int32).arange(0, 6)
  # a.reshape(2, 3).to_a(Array(Array(Int32))) # => [[0, 1, 2], [3, 4, 5]]
  # ```
  def reshape(*dimensions : Int32) : NArray(T)
    reshape(dimensions.to_a)
  end

  # Changes the receiver's shape in place, using positional dimensions.
  #
  # ```
  # a = NArray(Int32).arange(0, 6)
  # a.reshape!(3, 2)
  # a.shape # => [3, 2]
  # ```
  def reshape!(*dimensions : Int32) : self
    reshape!(dimensions.to_a)
  end

  # Returns a one-dimensional array of the same elements in row-major order.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.flatten.shape # => [4]
  # a.flatten.to_a  # => [1, 2, 3, 4]
  # ```
  def flatten : NArray(T)
    reshape([size])
  end

  # Inserts an axis of length one. Use `-1` to insert it at the end.
  #
  # ```
  # a = NArray(Int32)[1, 2, 3]
  # a.expand_dims(-1).shape # => [3, 1]
  # ```
  def expand_dims(axis : Int32 = 0) : NArray(T)
    dimensions = @shape.dup
    dimensions.insert(Layout.axis(axis, ndim + 1), 1)
    reshape(dimensions)
  end

  # Swaps two axes. The other axes keep their order.
  #
  # ```
  # a = NArray(Int32).zeros(2, 3, 4)
  # a.swapaxes(0, -1).shape # => [4, 3, 2]
  # ```
  def swapaxes(first : Int32, second : Int32) : NArray(T)
    a = Layout.axis(first, ndim)
    b = Layout.axis(second, ndim)
    axes = (0...ndim).to_a
    axes.swap(a, b)
    transpose(axes)
  end

  # Reverses the element order along every axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.reverse.to_a(Array(Array(Int32))) # => [[4, 3], [2, 1]]
  # ```
  def reverse : NArray(T)
    reverse((0...ndim).to_a)
  end

  # Reverses the specified axes, given as positional arguments.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.reverse(0, 1).to_a # => [4, 3, 2, 1]
  # ```
  def reverse(*axes : Int32) : NArray(T)
    reverse(axes.to_a)
  end

  # Reverses the order of elements along a single axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.reverse(axis: 0).to_a # => [3, 4, 1, 2]
  # ```
  def reverse(*, axis : Int32) : NArray(T)
    reverse([axis])
  end

  # Reverses the axes listed in *axes*.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.reverse([1]).to_a # => [2, 1, 4, 3]
  # ```
  def reverse(axes : ::Array(Int32)) : NArray(T)
    axes = axes.map { |axis| Layout.axis(axis, ndim) }.uniq!
    return copy if empty?
    strides = Layout.strides(@shape)
    start = 0
    axes.each do |axis|
      start += (@shape[axis] - 1) * strides[axis]
      strides[axis] = -strides[axis]
    end
    result = ::Array(T).new(size)
    Layout.each_offset(@shape, strides) { |_, offset| result << elements[start + offset] }
    NArray(T).from_storage(@shape.dup, result)
  end

  # Reverses the first axis. For a matrix, this reverses the rows.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.flipud.to_a(Array(Array(Int32))) # => [[3, 4], [1, 2]]
  # ```
  def flipud : NArray(T)
    reverse(0)
  end

  # Reverses the second axis. For a matrix, this reverses the columns.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.fliplr.to_a(Array(Array(Int32))) # => [[2, 1], [4, 3]]
  # ```
  def fliplr : NArray(T)
    reverse(1)
  end

  # Rotates by *k* quarter turns in the plane of *axes*. The default is one counterclockwise turn in the first two axes.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.rot90.to_a(Array(Array(Int32))) # => [[2, 4], [1, 3]]
  # ```
  def rot90(k : Int32 = 1, axes : Tuple(Int32, Int32) | ::Array(Int32) = {0, 1}) : NArray(T)
    raise ArgumentError.new("Expected two rotation axes") unless axes.size == 2
    a, b = Layout.axis(axes[0], ndim), Layout.axis(axes[1], ndim)
    raise ArgumentError.new("Rotation axes must be distinct") if a == b
    case k % 4
    when 1 then reverse(b).swapaxes(a, b)
    when 2 then reverse(a, b)
    when 3 then swapaxes(a, b).reverse(b)
    else        copy
    end
  end

  # Yields one slice per position on *axis*. The yielded slices omit that axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # totals = [] of Int64
  # a.each_over_axis(0) { |row| totals << row.sum }
  # totals # => [3, 7]
  # ```
  def each_over_axis(axis : Int32 = 0, & : NArray(T) ->) : Nil
    axis = Layout.axis(axis, ndim)
    indices = ::Array(SliceIndex).new(ndim, true)
    @shape[axis].times do |i|
      indices[axis] = i
      yield select_slice(indices, false)
    end
  end

  # Joins the receiver and the supplied arrays along an existing axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # b = NArray(Int32)[[5, 6], [7, 8]]
  # a.concatenate(b, axis: 1).to_a(Array(Array(Int32))) # => [[1, 2, 5, 6], [3, 4, 7, 8]]
  # ```
  def concatenate(*arrays : NArray(T), axis : Int32 = 0) : NArray(T)
    NArray.concatenate([self, *arrays], axis)
  end

  # Appends an array along *axis*. Omitting the axis flattens both arrays first.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.append(NArray(Int32)[5, 6]).to_a # => [1, 2, 3, 4, 5, 6]
  # ```
  def append(other : NArray(T), *, axis : Int32? = nil) : NArray(T)
    axis ? concatenate(other, axis: axis) : flatten.concatenate(other.flatten)
  end

  # Appends one value to the flattened receiver and returns a new vector.
  #
  # ```
  # NArray(Int32)[1, 2].append(3).to_a # => [1, 2, 3]
  # ```
  def append(value : T) : NArray(T)
    flatten.concatenate(NArray(T).from_storage([1], [value]))
  end

  # Splits an axis into equally sized sections. The axis length must be divisible by *sections*.
  #
  # ```
  # NArray(Int32)[1, 2, 3, 4].split(2).map(&.to_a) # => [[1, 2], [3, 4]]
  # ```
  def split(sections : Int32, *, axis : Int32 = 0) : ::Array(NArray(T))
    axis = Layout.axis(axis, ndim)
    length = @shape[axis]
    if sections <= 0 || length % sections != 0
      raise ArgumentError.new("Axis length #{length} cannot be split into #{sections} equal sections")
    end
    step = length // sections
    split(::Array(Int32).new(sections - 1) { |i| (i + 1) * step }, axis: axis)
  end

  # Splits an axis at sorted cut positions. Negative positions count from the end.
  #
  # ```
  # NArray(Int32)[1, 2, 3, 4].split([1, -1]).map(&.to_a) # => [[1], [2, 3], [4]]
  # ```
  def split(indices : ::Array(Int32), *, axis : Int32 = 0) : ::Array(NArray(T))
    axis = Layout.axis(axis, ndim)
    length = @shape[axis]
    boundaries = [0]
    indices.each do |i|
      i += length if i < 0
      unless boundaries.last <= i <= length
        raise ArgumentError.new("Split indices must be sorted and within the axis")
      end
      boundaries << i
    end
    boundaries << length
    selectors = ::Array(SliceIndex).new(ndim, true)
    ::Array(NArray(T)).new(boundaries.size - 1) do |i|
      selectors[axis] = boundaries[i]...boundaries[i + 1]
      slice(selectors)
    end
  end

  # Splits along the first axis, by section count or by cut indices.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.vsplit(2).map(&.shape) # => [[1, 2], [1, 2]]
  # ```
  def vsplit(indices_or_sections)
    split(indices_or_sections, axis: 0)
  end

  # Splits a vector along its only axis or splits a higher-rank array along the second axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.hsplit(2).map(&.to_a) # => [[1, 3], [2, 4]]
  # ```
  def hsplit(indices_or_sections)
    split(indices_or_sections, axis: ndim == 1 ? 0 : 1)
  end

  # Splits along the third axis, by section count or by cut indices.
  #
  # ```
  # a = NArray(Int32).arange(1, 5).reshape(1, 2, 2)
  # a.dsplit(2).map(&.to_a) # => [[1, 3], [2, 4]]
  # ```
  def dsplit(indices_or_sections)
    split(indices_or_sections, axis: 2)
  end

  # Selects positions along *axis* in the order given. Omitting the axis indexes the flattened array.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.take([1, 0, 1], axis: 1).to_a(Array(Array(Int32))) # => [[2, 1, 2], [4, 3, 4]]
  # ```
  def take(indices : ::Array(Int32), *, axis : Int32? = nil) : NArray(T)
    return flatten.take(indices, axis: 0) if axis.nil?
    selectors = ::Array(SliceIndex).new(ndim, true)
    selectors[Layout.axis(axis, ndim)] = indices
    slice(selectors)
  end

  # Removes positions along *axis* and returns the remaining values in order. Omitting the axis flattens the array.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.delete(0, axis: 1).to_a # => [2, 4]
  # a.delete(0..1).to_a       # => [3, 4]
  # ```
  def delete(indices : Int32 | ::Array(Int32) | Range, axis : Int32? = nil) : NArray(T)
    source = axis.nil? ? flatten : self
    axis = Layout.axis(axis || 0, source.ndim)
    length = source.dimensions[axis]
    values = indices.is_a?(Int32) ? [indices] : indices.to_a
    removed = values.map { |i| normalize_index(i, length) }.to_set
    source.take((0...length).reject { |i| removed.includes?(i) }, axis: axis)
  end

  # Inserts *values* before *index* along *axis*. A value array of one lower rank supplies a single slice.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.insert(1, NArray(Int32)[8, 9], axis: 0).to_a(Array(Array(Int32))) # => [[1, 2], [8, 9], [3, 4]]
  # ```
  def insert(index : Int32, values : NArray(T), *, axis : Int32? = nil) : NArray(T)
    return flatten.insert(index, values.flatten, axis: 0) if axis.nil?
    axis = Layout.axis(axis, ndim)
    length = @shape[axis]
    index += length if index < 0
    raise IndexError.new("Insertion index is out of bounds") unless 0 <= index <= length
    if values.ndim == ndim - 1
      values = values.expand_dims(axis)
    end
    parts = split([index], axis: axis)
    NArray.concatenate([parts[0], values, parts[1]], axis)
  end

  # Inserts a scalar. With an axis, the scalar fills the inserted slice.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.insert(1, 9, axis: 1).to_a(Array(Array(Int32))) # => [[1, 9, 2], [3, 9, 4]]
  # ```
  def insert(index : Int32, value : T, *, axis : Int32? = nil) : NArray(T)
    return flatten.insert(index, NArray(T).from_storage([1], [value]), axis: 0) if axis.nil?
    dimensions = @shape.dup
    dimensions[Layout.axis(axis, ndim)] = 1
    insert(index, self.class.full(dimensions, value), axis: axis)
  end

  # Repeats each element or axis slice *count* times before advancing to the next one.
  #
  # ```
  # NArray(Int32)[1, 2, 3].repeat(2).to_a # => [1, 1, 2, 2, 3, 3]
  # ```
  def repeat(count : Int32, *, axis : Int32? = nil) : NArray(T)
    raise ArgumentError.new("Repeat count must be nonnegative") if count < 0
    if axis.nil?
      length = Layout.size([size, count])
      return NArray(T).from_storage([length], ::Array(T).new(length) { |i| elements[i // count] })
    end
    axis = Layout.axis(axis, ndim)
    length = Layout.size([@shape[axis], count])
    take(::Array(Int32).new(length) { |i| i // count }, axis: axis)
  end

  # Uses a separate repeat count for each position. A count of zero omits that position.
  #
  # ```
  # NArray(Int32)[1, 2, 3].repeat([2, 0, 3]).to_a # => [1, 1, 3, 3, 3]
  # ```
  def repeat(counts : ::Array(Int32), *, axis : Int32? = nil) : NArray(T)
    return flatten.repeat(counts, axis: 0) if axis.nil?
    axis = Layout.axis(axis, ndim)
    if counts.size != @shape[axis] || counts.any?(&.<(0))
      raise ArgumentError.new("Repeat counts must be nonnegative and match the axis length")
    end
    indices = ::Array(Int32).new(counts.sum)
    counts.each_with_index { |count, i| count.times { indices << i } }
    take(indices, axis: axis)
  end

  # Repeats the array as a block along each axis, using positional repetition counts.
  #
  # ```
  # NArray(Int32)[1, 2].tile(3).to_a # => [1, 2, 1, 2, 1, 2]
  # ```
  def tile(*repetitions : Int32) : NArray(T)
    tile(repetitions.to_a)
  end

  # Repeats the array as a block. Repetition counts align with the trailing axes.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.tile([2, 1]).to_a(Array(Array(Int32))) # => [[1, 2], [3, 4], [1, 2], [3, 4]]
  # ```
  def tile(repetitions : ::Array(Int32)) : NArray(T)
    dimensions = {ndim, repetitions.size}.max
    source = ::Array(Int32).new(dimensions - ndim, 1).concat(@shape)
    reps = ::Array(Int32).new(dimensions - repetitions.size, 1).concat(repetitions)
    raise ArgumentError.new("Tile counts must be nonnegative") if reps.any?(&.<(0))
    target = source.map_with_index { |length, axis| Layout.size([length, reps[axis]]) }
    length = Layout.size(target)
    return NArray(T).from_storage(target, [] of T) if length == 0

    strides = Layout.strides(source)
    result = ::Array(T).new(length) do |flat|
      offset = 0
      (dimensions - 1).downto(0) do |axis|
        flat, index = flat.divmod(target[axis])
        offset += (index % source[axis]) * strides[axis]
      end
      elements[offset]
    end
    NArray(T).from_storage(target, result)
  end

  # Computes *n* successive differences along *axis*. Each difference subtracts an element from its successor.
  #
  # ```
  # a = NArray(Int32)[1, 4, 9, 16]
  # a.diff.to_a    # => [3, 5, 7]
  # a.diff(2).to_a # => [2, 2]
  # ```
  def diff(n : Int32 = 1, axis : Int32 = -1) : NArray(T)
    raise ArgumentError.new("Difference order must be nonnegative") if n < 0
    return copy if n == 0
    axis = Layout.axis(axis, ndim)
    dimensions = @shape.dup
    return NArray(T).from_storage(dimensions.tap { |dims| dims[axis] = 0 }, [] of T) if n >= @shape[axis]

    result = self
    n.times do
      dimensions[axis] -= 1
      lengths = dimensions.dup
      values = ::Array(T).new(Layout.size(lengths))
      unless result.empty?
        strides = Layout.strides(result.dimensions)
        Layout.each_offset(lengths, strides) do |_, offset|
          values << result.elements[offset + strides[axis]] - result.elements[offset]
        end
      end
      result = NArray(T).from_storage(lengths, values)
    end
    result
  end

  # Stacks arrays along the third axis. Vectors first become arrays of shape `[1, length, 1]`.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # b = NArray(Int32)[3, 4]
  # result = NArray.dstack([a, b])
  # result.shape # => [1, 2, 2]
  # result.to_a  # => [1, 3, 2, 4]
  # ```
  def self.dstack(arrays : ::Array(NArray(T))) : NArray(T) forall T
    concatenate(arrays.map do |array|
      case array.ndim
      when 0 then array.reshape(1, 1, 1)
      when 1 then array.reshape(1, array.size, 1)
      when 2 then array.expand_dims(-1)
      else        array
      end
    end, axis: 2)
  end

  # Stacks vectors as columns and joins matrices along their column axis.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # b = NArray(Int32)[3, 4]
  # NArray.column_stack([a, b]).to_a(Array(Array(Int32))) # => [[1, 3], [2, 4]]
  # ```
  def self.column_stack(arrays : ::Array(NArray(T))) : NArray(T) forall T
    concatenate(arrays.map do |array|
      array.ndim < 2 ? array.reshape(array.size, 1) : array
    end, axis: 1)
  end
end
