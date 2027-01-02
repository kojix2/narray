class NArray(T)
  module Metal
    def self.full(shape : ::Array(Int32), value : U) : Tensor(U) forall U
      return zeros(U, shape) if Layout.size(shape).zero?
      scalar(value).broadcast_to(shape)
    end

    def self.ones(type : U.class, shape : ::Array(Int32)) : Tensor(U) forall U
      value = {% if U == Bool %} true {% else %} U.new(1) {% end %}
      full(shape, value)
    end

    def self.eye(type : U.class, rows : Int32, cols : Int32 = rows, k : Int32 = 0) : Tensor(U) forall U
      launch("na_eye", [rows, cols], U, [dtype(U), cols.to_u32!, k.to_u32!])
    end

    def self.arange(type : U.class, start : Number, stop : Number, step : Number = 1) : Tensor(U) forall U
      raise ArgumentError.new("Step cannot be zero") if step.zero?
      size, first, increment = {% if U == Float32 %}
                                 count = ((stop.to_f64 - start.to_f64) / step.to_f64).ceil
                                 raise ArgumentError.new("Invalid Metal range length") unless count.finite? && count <= Int32::MAX
                                 size = {count, 0.0}.max.to_i32
                                 {size, start.to_f32.unsafe_as(UInt32).to_u64, step.to_f32.unsafe_as(UInt32).to_u64}
                               {% elsif U <= Int %}
                                 unless start.is_a?(Int) && stop.is_a?(Int) && step.is_a?(Int)
                                   raise ArgumentError.new("An integer Metal range requires integer bounds and step")
                                 end
                                 difference = stop.to_i128 - start.to_i128
                                 delta = step.to_i128
                                 count = difference.sign == delta.sign ? (difference.abs + delta.abs - 1) // delta.abs : 0_i128
                                 size = count.to_i32
                                 return zeros(U, [0]) if size == 0
                                 U.new(start)
                                 U.new(start.to_i128 + (size - 1).to_i128 * delta)
                                 {size, start.to_u64!, delta.to_u64!}
                               {% else %}
        {{ raise "A Metal range requires a numeric element type" }}
      {% end %}
      args = [dtype(U), first.to_u32!, (first >> 32).to_u32, increment.to_u32!, (increment >> 32).to_u32]
      launch("na_sequence", [size], U, args)
    end

    def self.linspace(start : Number, stop : Number, num : Int32 = 50) : Tensor(Float32)
      args = [num.to_u32!, start.to_f32.unsafe_as(UInt32), stop.to_f32.unsafe_as(UInt32)]
      launch("na_linspace", [num], Float32, args)
    end

    def self.logspace(start : Number, stop : Number, num : Int32 = 50, *, base : Number = 10) : Tensor(Float32)
      scalar(base.to_f32).pow(linspace(start, stop, num))
    end

    def self.rand(shape : ::Array(Int32), *, min : Number = 0, max : Number = 1,
                  seed : UInt64 = Random.rand(UInt64)) : Tensor(Float32)
      low, high = min.to_f32, max.to_f32
      unless low.finite? && high.finite? && low <= high
        raise ArgumentError.new("Uniform Metal bounds must be finite and ordered")
      end
      return full(shape, low) if low == high
      random(shape, low, high, seed, normal: false)
    end

    def self.rand_norm(shape : ::Array(Int32), *, mean : Number = 0, stddev : Number = 1,
                       seed : UInt64 = Random.rand(UInt64)) : Tensor(Float32)
      location, scale = mean.to_f32, stddev.to_f32
      unless location.finite? && scale.finite? && scale >= 0
        raise ArgumentError.new("Metal normal parameters must be finite with nonnegative deviation")
      end
      return full(shape, location) if scale == 0
      random(shape, location, scale, seed, normal: true)
    end

    private def self.random(shape : ::Array(Int32), location : Float32, scale : Float32,
                            seed : UInt64, *, normal : Bool) : Tensor(Float32)
      params = [seed.to_u32!, (seed >> 32).to_u32, location.unsafe_as(UInt32),
                scale.unsafe_as(UInt32), normal ? 1_u32 : 0_u32]
      launch("na_random", shape.dup, Float32, params)
    end

    def self.concatenate(arrays : ::Array(Tensor(U)), axis : Int32 = 0) : Tensor(U) forall U
      raise ArgumentError.new("Concatenation requires at least one tensor") if arrays.empty?
      axis = Layout.axis(axis, arrays.first.ndim)
      pending = arrays
      while pending.size > 1
        next_level = [] of Tensor(U)
        pending.each_slice(2) do |pair|
          left = pair.first
          right = pair[1]?
          next_level << (right ? left.concatenate(right, axis: axis) : left)
        end
        pending = next_level
      end
      pending.first
    end

    def self.vstack(arrays : ::Array(Tensor(U))) : Tensor(U) forall U
      concatenate(arrays.map { |array| array.ndim < 2 ? array.reshape(1, array.size) : array })
    end

    def self.hstack(arrays : ::Array(Tensor(U))) : Tensor(U) forall U
      vectors = arrays.map { |array| array.ndim == 0 ? array.flatten : array }
      concatenate(vectors, vectors.first?.try(&.ndim) == 1 ? 0 : 1)
    end

    def self.dstack(arrays : ::Array(Tensor(U))) : Tensor(U) forall U
      concatenate(arrays.map do |array|
        case array.ndim
        when 0 then array.reshape(1, 1, 1)
        when 1 then array.reshape(1, array.size, 1)
        when 2 then array.expand_dims(-1)
        else        array
        end
      end, 2)
    end

    def self.column_stack(arrays : ::Array(Tensor(U))) : Tensor(U) forall U
      concatenate(arrays.map { |array| array.ndim < 2 ? array.reshape(array.size, 1) : array }, 1)
    end

    # A data-dependent selection. The selected values occupy the first
    # `count` positions; further entries in the fixed-capacity tensor are zero.
    struct Selection(U)
      getter values : Tensor(U)
      getter count : Tensor(Int32)

      def initialize(@values, @count)
      end

      def to_cpu : NArray(U)
        values.download_prefix(count.to_cpu.extract)
      end
    end

    class Tensor(U)
      def take(indices : ::Array(Int32), *, axis : Int32? = nil) : self
        length = axis ? @shape[Layout.axis(axis, ndim)] : size
        positions = indices.map { |index| Layout.index(index, length) }
        take(Metal.upload(NArray(Int32).new([positions.size], positions)), axis: axis)
      end

      # Gathers with GPU-resident indices. A bad GPU index surfaces on readback.
      def take(indices : Tensor(Int32), *, axis : Int32? = nil) : self
        return flatten.take(indices, axis: 0) if axis.nil?
        axis = Layout.axis(axis, ndim)
        length = @shape[axis]
        output = @shape[...axis] + indices.shape + @shape[(axis + 1)..]
        stride = Layout.size(output).zero? ? 0 : Layout.size(@shape[(axis + 1)..])
        params = [Metal.dtype(U), length.to_u32, indices.size.to_u32, stride.to_u32]
        Metal.launch("na_take", output, U, params, self, indices, checked: true)
      end

      def [](indices : Tensor(Int32)) : self
        take(indices)
      end

      def [](mask : Tensor(Bool)) : Selection(U)
        select_values(mask)
      end

      def select_values(mask : Tensor(Bool)) : Selection(U)
        raise ArgumentError.new("Mask and tensor shapes must match") unless @shape == mask.dimensions

        prefix = mask.flatten.cast_to(Int32).cumsum
        count = empty? ? Metal.scalar(0_i32) : prefix[-1]
        values = Metal.launch("na_compact", [size], U, [Metal.dtype(U), size.to_u32], self, prefix)
        Selection(U).new(values, count)
      end

      def mask(values : Tensor(V)) : Selection(V) forall V
        {% unless U == Bool %}
          {{ raise "Use a boolean Metal tensor as the selection mask" }}
        {% end %}
        values.select_values(self)
      end

      def where : Selection(Int32)
        {% unless U == Bool %}
          {{ raise "Index selection requires a Metal mask" }}
        {% end %}
        Metal.arange(Int32, 0, size).select_values(flatten)
      end

      # Counts nonnegative integer values in the specified number of bins.
      def bincount(*, bins : Int32) : Tensor(UInt32)
        {% unless U <= Int %}
          {{ raise "A Metal histogram needs integer values" }}
        {% end %}
        raise ArgumentError.new("Invalid number of bins") if bins < 0 || (bins.zero? && !empty?)
        Metal.launch("na_histogram", [bins], UInt32, [Metal.dtype(U), bins.to_u32], self,
          groups: size, checked: true, clear: true)
      end

      def bincount(weights : Tensor, *, bins : Int32) : Tensor(Float32)
        {% unless U <= Int %}
          {{ raise "A Metal histogram needs integer values" }}
        {% end %}
        raise ArgumentError.new("Invalid number of bins") if bins < 0 || (bins.zero? && !empty?)
        raise ArgumentError.new("Histogram weights must match the values") unless weights.dimensions == @shape
        Metal.launch("na_weighted_histogram", [bins], Float32, [Metal.dtype(U), bins.to_u32], self,
          weights.cast_to(Float32), groups: size, checked: true, clear: true)
      end

      def concatenate(other : Tensor(U), *, axis : Int32 = 0) : self
        axis = Layout.axis(axis, ndim)
        right = other.dimensions
        unless ndim == right.size && @shape.each_with_index.all? { |length, i| i == axis || length == right[i] }
          raise ArgumentError.new("Concatenation shapes do not agree outside the selected axis")
        end
        output = shape
        output[axis] += right[axis]
        stride = Layout.size(output).zero? ? 0 : Layout.size(@shape[(axis + 1)..])
        params = [Metal.dtype(U), (@shape[axis] * stride).to_u32, (right[axis] * stride).to_u32]
        Metal.launch("na_concatenate", output, U, params, self, other)
      end

      def append(other : Tensor(U), *, axis : Int32? = nil) : self
        axis ? concatenate(other, axis: axis) : flatten.concatenate(other.flatten)
      end

      def append(value : U) : self
        append(Metal.scalar(value))
      end

      def repeat(count : Int32, *, axis : Int32? = nil) : self
        raise ArgumentError.new("Repeat count must be nonnegative") if count < 0
        return flatten.repeat(count, axis: 0) if axis.nil?
        axis = Layout.axis(axis, ndim)
        output = shape
        output[axis] = Layout.size([output[axis], count])
        stride = Layout.size(output).zero? ? 0 : Layout.size(@shape[(axis + 1)..])
        Metal.launch("na_repeat", output, U, [Metal.dtype(U), count.to_u32, stride.to_u32], self)
      end

      def repeat(counts : ::Array(Int32), *, axis : Int32? = nil) : self
        return flatten.repeat(counts, axis: 0) if axis.nil?
        axis = Layout.axis(axis, ndim)
        if counts.size != @shape[axis] || counts.any?(&.<(0))
          raise ArgumentError.new("Repeat counts must be nonnegative and match the axis length")
        end
        indices = ::Array(Int32).new(counts.sum(0_i64).to_i32)
        counts.each_with_index { |count, i| count.times { indices << i } }
        take(indices, axis: axis)
      end

      def tile(*repetitions : Int32) : self
        tile(repetitions.to_a)
      end

      def tile(repetitions : ::Array(Int32)) : self
        rank = {ndim, repetitions.size}.max
        source = ::Array(Int32).new(rank - ndim, 1).concat(@shape)
        reps = ::Array(Int32).new(rank - repetitions.size, 1).concat(repetitions)
        output = source.map_with_index { |length, dim| Layout.size([length, reps[dim]]) }
        params = [Metal.dtype(U), rank.to_u32].concat(source.map(&.to_u32)).concat(output.map(&.to_u32))
        Metal.launch("na_tile", output, U, params, self)
      end

      def split(sections : Int32, *, axis : Int32 = 0) : ::Array(self)
        axis = Layout.axis(axis, ndim)
        length = @shape[axis]
        unless sections > 0 && length % sections == 0
          raise ArgumentError.new("Axis length must be divisible by the number of sections")
        end
        step = length // sections
        ::Array(self).new(sections) { |index| axis_slice(axis, (index * step)...((index + 1) * step)) }
      end

      def split(indices : ::Array(Int32), *, axis : Int32 = 0) : ::Array(self)
        axis = Layout.axis(axis, ndim)
        length = @shape[axis]
        boundaries = [0]
        indices.each do |index|
          index += length if index < 0
          unless boundaries.last <= index <= length
            raise ArgumentError.new("Split indices must be sorted and within the axis")
          end
          boundaries << index
        end
        boundaries << length
        ::Array(self).new(boundaries.size - 1) { |i| axis_slice(axis, boundaries[i]...boundaries[i + 1]) }
      end

      def delete(indices : Int32 | ::Array(Int32) | Range, *, axis : Int32? = nil) : self
        return flatten.delete(indices, axis: 0) if axis.nil?
        axis = Layout.axis(axis, ndim)
        length = @shape[axis]
        removed = (indices.is_a?(Int32) ? [indices] : indices.to_a).map { |i| Layout.index(i, length) }.to_set
        take((0...length).reject { |i| removed.includes?(i) }, axis: axis)
      end

      def insert(index : Int32, values : Tensor(U), *, axis : Int32? = nil) : self
        return flatten.insert(index, values.flatten, axis: 0) if axis.nil?
        axis = Layout.axis(axis, ndim)
        left, right = split([index], axis: axis)
        values = values.expand_dims(axis) if values.ndim == ndim - 1
        Metal.concatenate([left, values, right], axis)
      end

      def insert(index : Int32, value : U, *, axis : Int32? = nil) : self
        return insert(index, Metal.scalar(value)) if axis.nil?

        dimensions = shape
        dimensions[Layout.axis(axis, ndim)] = 1
        insert(index, Metal.full(dimensions, value), axis: axis)
      end

      def diff(n : Int32 = 1, axis : Int32 = -1) : self
        raise ArgumentError.new("Difference order must be nonnegative") if n < 0
        return self if n == 0
        axis = Layout.axis(axis, ndim)
        return axis_slice(axis, 0...0) if n >= @shape[axis]

        result = self
        n.times do
          length = result.dimensions[axis]
          result = result.axis_slice(axis, 1...length) - result.axis_slice(axis, 0...(length - 1))
        end
        result
      end

      protected def axis_slice(axis : Int32, range : Range(Int32, Int32)) : self
        selectors = ::Array(Selector).new(ndim, true)
        selectors[axis] = range
        device_slice(selectors)
      end
    end
  end
end
