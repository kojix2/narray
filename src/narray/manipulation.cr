module Narray
  class Array(T)
    def reshape(*dimensions : Int32) : Array(T)
      reshape(dimensions.to_a)
    end

    def reshape!(*dimensions : Int32) : self
      reshape!(dimensions.to_a)
    end

    def flatten : Array(T)
      reshape([size])
    end

    def expand_dims(axis : Int32 = 0) : Array(T)
      dimensions = @shape.dup
      dimensions.insert(Layout.axis(axis, ndim + 1), 1)
      reshape(dimensions)
    end

    def swapaxes(first : Int32, second : Int32) : Array(T)
      a = Layout.axis(first, ndim)
      b = Layout.axis(second, ndim)
      axes = (0...ndim).to_a
      axes.swap(a, b)
      transpose(axes)
    end

    def reverse : Array(T)
      reverse((0...ndim).to_a)
    end

    def reverse(*axes : Int32) : Array(T)
      reverse(axes.to_a)
    end

    def reverse(*, axis : Int32) : Array(T)
      reverse([axis])
    end

    def reverse(axes : ::Array(Int32)) : Array(T)
      axes = axes.map { |axis| Layout.axis(axis, ndim) }.uniq!
      return copy if empty?
      strides = Layout.strides(@shape)
      start = 0
      axes.each do |axis|
        start += (@shape[axis] - 1) * strides[axis]
        strides[axis] = -strides[axis]
      end
      result = ::Array(T).new(size)
      Layout.each_offset(@shape, strides) { |_, offset| result << @data[start + offset] }
      Array(T).from_storage(@shape.dup, result)
    end

    def flipud : Array(T)
      reverse(0)
    end

    def fliplr : Array(T)
      reverse(1)
    end

    def rot90(k : Int32 = 1, axes : Tuple(Int32, Int32) | ::Array(Int32) = {0, 1}) : Array(T)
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

    def each_over_axis(axis : Int32 = 0, & : Array(T) ->) : Nil
      axis = Layout.axis(axis, ndim)
      indices = ::Array(SliceIndex).new(ndim, true)
      @shape[axis].times do |i|
        indices[axis] = i
        yield select_slice(indices, false)
      end
    end

    def self.concatenate(arrays : ::Array(Array(T)), axis : Int32 = 0) : Array(T)
      Narray.concatenate(arrays, axis)
    end

    {% for name in %w[vstack hstack dstack column_stack] %}
      def self.{{ name.id }}(arrays : ::Array(Array(T))) : Array(T)
        Narray.{{ name.id }}(arrays)
      end
    {% end %}

    def concatenate(*arrays : Array(T), axis : Int32 = 0) : Array(T)
      Narray.concatenate([self, *arrays], axis)
    end

    def append(other : Array(T), *, axis : Int32? = nil) : Array(T)
      axis ? concatenate(other, axis: axis) : flatten.concatenate(other.flatten)
    end

    def append(value : T) : Array(T)
      flatten.concatenate(Array(T).from_storage([1], [value]))
    end

    def split(sections : Int32, *, axis : Int32 = 0) : ::Array(Array(T))
      axis = Layout.axis(axis, ndim)
      length = @shape[axis]
      if sections <= 0 || length % sections != 0
        raise ArgumentError.new("Axis length #{length} cannot be split into #{sections} equal sections")
      end
      step = length // sections
      split(::Array(Int32).new(sections - 1) { |i| (i + 1) * step }, axis: axis)
    end

    def split(indices : ::Array(Int32), *, axis : Int32 = 0) : ::Array(Array(T))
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
      ::Array(Array(T)).new(boundaries.size - 1) do |i|
        selectors[axis] = boundaries[i]...boundaries[i + 1]
        slice(selectors)
      end
    end

    def vsplit(indices_or_sections)
      split(indices_or_sections, axis: 0)
    end

    def hsplit(indices_or_sections)
      split(indices_or_sections, axis: ndim == 1 ? 0 : 1)
    end

    def dsplit(indices_or_sections)
      split(indices_or_sections, axis: 2)
    end

    def take(indices : ::Array(Int32), *, axis : Int32? = nil) : Array(T)
      return flatten.take(indices, axis: 0) if axis.nil?
      selectors = ::Array(SliceIndex).new(ndim, true)
      selectors[Layout.axis(axis, ndim)] = indices
      slice(selectors)
    end

    def delete(indices : Int32 | ::Array(Int32) | Range, axis : Int32? = nil) : Array(T)
      return flatten.delete(indices, 0) if axis.nil?
      axis = Layout.axis(axis, ndim)
      length = @shape[axis]
      values = indices.is_a?(Int32) ? [indices] : indices.to_a
      removed = values.map { |i| normalize_index(i, length) }.to_set
      take((0...length).reject { |i| removed.includes?(i) }, axis: axis)
    end

    def insert(index : Int32, values : Array(T), *, axis : Int32? = nil) : Array(T)
      return flatten.insert(index, values.flatten, axis: 0) if axis.nil?
      axis = Layout.axis(axis, ndim)
      length = @shape[axis]
      index += length if index < 0
      raise IndexError.new("Insertion index is out of bounds") unless 0 <= index <= length
      if values.ndim == ndim - 1
        values = values.expand_dims(axis)
      end
      parts = split([index], axis: axis)
      Narray.concatenate([parts[0], values, parts[1]], axis)
    end

    def insert(index : Int32, value : T, *, axis : Int32? = nil) : Array(T)
      return flatten.insert(index, Array(T).from_storage([1], [value]), axis: 0) if axis.nil?
      dimensions = @shape.dup
      dimensions[Layout.axis(axis, ndim)] = 1
      insert(index, self.class.full(dimensions, value), axis: axis)
    end

    def repeat(count : Int32, *, axis : Int32? = nil) : Array(T)
      raise ArgumentError.new("Repeat count must be nonnegative") if count < 0
      if axis.nil?
        length = Layout.size([size, count])
        return Array(T).from_storage([length], ::Array(T).new(length) { |i| @data[i // count] })
      end
      axis = Layout.axis(axis, ndim)
      length = Layout.size([@shape[axis], count])
      take(::Array(Int32).new(length) { |i| i // count }, axis: axis)
    end

    def repeat(counts : ::Array(Int32), *, axis : Int32? = nil) : Array(T)
      return flatten.repeat(counts, axis: 0) if axis.nil?
      axis = Layout.axis(axis, ndim)
      if counts.size != @shape[axis] || counts.any?(&.<(0))
        raise ArgumentError.new("Repeat counts must be nonnegative and match the axis length")
      end
      indices = ::Array(Int32).new(counts.sum)
      counts.each_with_index { |count, i| count.times { indices << i } }
      take(indices, axis: axis)
    end

    def tile(*repetitions : Int32) : Array(T)
      tile(repetitions.to_a)
    end

    def tile(repetitions : ::Array(Int32)) : Array(T)
      dimensions = {ndim, repetitions.size}.max
      source = ::Array(Int32).new(dimensions - ndim, 1).concat(@shape)
      reps = ::Array(Int32).new(dimensions - repetitions.size, 1).concat(repetitions)
      raise ArgumentError.new("Tile counts must be nonnegative") if reps.any?(&.<(0))
      target = source.map_with_index { |length, axis| Layout.size([length, reps[axis]]) }
      length = Layout.size(target)
      return Array(T).from_storage(target, [] of T) if length == 0

      strides = Layout.strides(source)
      result = ::Array(T).new(length) do |flat|
        offset = 0
        (dimensions - 1).downto(0) do |axis|
          flat, index = flat.divmod(target[axis])
          offset += (index % source[axis]) * strides[axis]
        end
        @data[offset]
      end
      Array(T).from_storage(target, result)
    end

    def diff(n : Int32 = 1, axis : Int32 = -1) : Array(T)
      raise ArgumentError.new("Difference order must be nonnegative") if n < 0
      return copy if n == 0
      axis = Layout.axis(axis, ndim)
      dimensions = @shape.dup
      return Array(T).from_storage(dimensions.tap { |dims| dims[axis] = 0 }, [] of T) if n >= @shape[axis]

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
        result = Array(T).from_storage(lengths, values)
      end
      result
    end
  end

  def self.dstack(arrays : ::Array(Array(T))) : Array(T) forall T
    concatenate(arrays.map do |array|
      case array.ndim
      when 0 then array.reshape(1, 1, 1)
      when 1 then array.reshape(1, array.size, 1)
      when 2 then array.expand_dims(-1)
      else        array
      end
    end, axis: 2)
  end

  def self.column_stack(arrays : ::Array(Array(T))) : Array(T) forall T
    concatenate(arrays.map do |array|
      array.ndim < 2 ? array.reshape(array.size, 1) : array
    end, axis: 1)
  end
end
