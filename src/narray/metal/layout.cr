class NArray(T)
  module Metal
    class Tensor(U)
      alias Selector = Int32 | Range(Int32?, Int32?) | Range(Int32, Int32) |
                       Range(Nil, Int32) | Range(Int32, Nil) | Range(Nil, Nil) | Bool

      # Reshapes immutable storage without moving its values.
      def flatten : self
        reshape(size)
      end

      def expand_dims(axis : Int32 = 0) : self
        dimensions = shape
        dimensions.insert(Layout.axis(axis, ndim + 1), 1)
        reshape(dimensions)
      end

      def broadcast_to(new_shape : ::Array(Int32)) : self
        unless NArray.can_broadcast?(@shape, new_shape)
          raise ArgumentError.new("Cannot broadcast #{@shape} to #{new_shape}")
        end
        return self if @shape == new_shape
        return Metal.zeros(U, new_shape) if Layout.size(new_shape) == 0

        remap(new_shape.dup, Layout.broadcast_strides(@shape, new_shape))
      end

      def transpose : self
        transpose((0...ndim).to_a.reverse!)
      end

      def transpose(*axes : Int32) : self
        transpose(axes.to_a)
      end

      def transpose(axes : ::Array(Int32)) : self
        order = axes.map { |axis| Layout.axis(axis, ndim) }
        unless order.size == ndim && order.uniq.size == ndim
          raise ArgumentError.new("Axes must be a permutation of #{ndim} dimensions")
        end
        strides = dense_strides
        remap(order.map { |axis| @shape[axis] }, order.map { |axis| strides[axis] })
      end

      def swapaxes(first : Int32, second : Int32) : self
        axes = (0...ndim).to_a
        axes.swap(Layout.axis(first, ndim), Layout.axis(second, ndim))
        transpose(axes)
      end

      def reverse : self
        reverse((0...ndim).to_a)
      end

      def reverse(*axes : Int32) : self
        reverse(axes.to_a)
      end

      def reverse(*, axis : Int32) : self
        reverse([axis])
      end

      def reverse(axes : ::Array(Int32)) : self
        order = axes.map { |axis| Layout.axis(axis, ndim) }
        raise ArgumentError.new("Repeated reverse axis") unless order.uniq.size == order.size
        return self if empty? || order.empty?

        start = 0
        strides = dense_strides
        order.each do |axis|
          start += (@shape[axis] - 1) * strides[axis]
          strides[axis] = -strides[axis]
        end
        remap(shape, strides, start)
      end

      def flipud : self
        reverse(axis: 0)
      end

      def fliplr : self
        reverse(axis: 1)
      end

      def rot90(k : Int32 = 1, axes : Tuple(Int32, Int32) | ::Array(Int32) = {0, 1}) : self
        raise ArgumentError.new("Expected two rotation axes") unless axes.size == 2
        a, b = Layout.axis(axes[0], ndim), Layout.axis(axes[1], ndim)
        raise ArgumentError.new("Rotation axes must be distinct") if a == b
        case k % 4
        when 1 then reverse(b).swapaxes(a, b)
        when 2 then reverse(a, b)
        when 3 then swapaxes(a, b).reverse(b)
        else        self
        end
      end

      # A single selector addresses flat, row-major data. Integer indexing
      # returns a zero-dimensional tensor so the value can remain on the GPU.
      def [](*selectors : Selector) : self
        return self if selectors.empty?
        return flatten.device_slice(selectors) if selectors.size == 1
        device_slice(selectors)
      end

      def slice(selectors : ::Array(Selector)) : self
        device_slice(selectors)
      end

      protected def device_slice(selectors) : self
        if selectors.size != ndim
          raise IndexError.new("Wrong number of indices (#{selectors.size} for #{ndim})")
        end

        strides = dense_strides
        result_shape = [] of Int32
        result_strides = [] of Int32
        start = 0
        selectors.each_with_index do |index, axis|
          length = @shape[axis]
          stride = strides[axis]
          case index
          when Int32
            start += Layout.index(index, length) * stride
          when Range
            selected = Layout.range_selection(index, length)
            start += selected.begin * stride
            result_shape << selected.size
            result_strides << stride
          when Bool
            raise ArgumentError.new("Boolean axis selector must be true") unless index
            result_shape << length
            result_strides << stride
          end
        end
        remap(result_shape, result_strides, start)
      end

      private def dense_strides : ::Array(Int32)
        empty? ? ::Array(Int32).new(ndim, 0) : Layout.strides(@shape)
      end

      private def remap(result_shape : ::Array(Int32), strides : ::Array(Int32), start : Int32 = 0) : self
        params = [Metal.dtype(U), start.to_u32!, result_shape.size.to_u32]
        params.concat(result_shape.map(&.to_u32))
        params.concat(strides.map(&.to_u32!))
        Metal.launch("na_remap", result_shape, U, params, self)
      end
    end
  end
end
