module Narray
  # :nodoc:
  module Layout
    def self.size(shape : ::Array(Int32)) : Int32
      raise ArgumentError.new("Negative dimension in #{shape}") if shape.any?(&.<(0))
      return 0 if shape.includes?(0)
      shape.product
    rescue OverflowError
      raise ArgumentError.new("Shape #{shape} exceeds the maximum array size")
    end

    def self.axis(axis : Int32, ndim : Int32) : Int32
      normalized = axis < 0 ? axis + ndim : axis
      unless 0 <= normalized < ndim
        raise ArgumentError.new("Axis #{axis} is out of bounds for #{ndim} dimensions")
      end
      normalized
    end

    def self.strides(shape : ::Array(Int32)) : ::Array(Int32)
      stride = 1
      strides = ::Array(Int32).new(shape.size, 0)
      (shape.size - 1).downto(0) do |dim|
        strides[dim] = stride
        stride *= shape[dim]
      end
      strides
    end

    def self.broadcast_strides(source : ::Array(Int32), target : ::Array(Int32)) : ::Array(Int32)
      source_strides = strides(source)
      padding = target.size - source.size
      ::Array(Int32).new(target.size) do |axis|
        dim = axis - padding
        dim < 0 || source[dim] == 1 ? 0 : source_strides[dim]
      end
    end

    def self.row(data : Pointer(T), start : Int32) forall T
      data + start
    end

    # Keep bounds checks for operations that call user-supplied blocks.
    def self.row(data : ::Array(T), start : Int32) forall T
      ArrayRow(T).new(data, start)
    end

    private struct ArrayRow(T)
      def initialize(@data : ::Array(T), @start : Int32)
      end

      def [](column : Int32) : T
        @data[@start + column]
      end

      def []=(column : Int32, value : T)
        @data[@start + column] = value
      end
    end

    # Walks the source offsets for a pair of broadcast operands.
    def self.each_broadcast_run(shape : ::Array(Int32), left : ::Array(Int32), right : ::Array(Int32), &)
      inner = shape.last
      outer = shape[...-1]
      left_step, right_step = left.last, right.last
      if outer.size == 1
        outer.first.times do |i|
          yield i * inner, i * left.first, i * right.first, inner, left_step, right_step
        end
      else
        coordinates = ::Array(Int32).new(outer.size, 0)
        a = b = 0
        size(outer).times do |i|
          yield i * inner, a, b, inner, left_step, right_step
          (outer.size - 1).downto(0) do |dim|
            coordinate = coordinates.unsafe_fetch(dim) + 1
            left_stride, right_stride = left.unsafe_fetch(dim), right.unsafe_fetch(dim)
            if coordinate < outer.unsafe_fetch(dim)
              coordinates.to_unsafe[dim] = coordinate
              a += left_stride
              b += right_stride
              break
            end
            coordinates.to_unsafe[dim] = 0
            a -= (coordinate - 1) * left_stride
            b -= (coordinate - 1) * right_stride
          end
        end
      end
    end

    # Walks a row-major result using the corresponding source strides.
    def self.each_offset(shape : ::Array(Int32), strides : ::Array(Int32), &)
      count = size(shape)
      return if count == 0
      coordinates = ::Array(Int32).new(shape.size, 0)
      offset = 0
      count.times do |flat|
        yield flat, offset
        (shape.size - 1).downto(0) do |dim|
          coordinate = coordinates.unsafe_fetch(dim) + 1
          step = strides.unsafe_fetch(dim)
          if coordinate < shape.unsafe_fetch(dim)
            coordinates.to_unsafe[dim] = coordinate
            offset += step
            break
          end
          coordinates.to_unsafe[dim] = 0
          offset -= (coordinate - 1) * step
        end
      end
    end

    def self.diagonal(rows : Int32, cols : Int32, offset : Int32)
      return {0, 0, 0} if offset <= -rows || offset >= cols
      row = offset < 0 ? -offset : 0
      col = offset > 0 ? offset : 0
      {row, col, {rows - row, cols - col}.min}
    end

    def self.reshape(shape : ::Array(Int32), count : Int32) : ::Array(Int32)
      result = shape.dup
      if axis = result.index(-1)
        result[axis] = 1
        known = size(result)
        if known == 0 || count % known != 0
          raise ArgumentError.new("Cannot infer shape #{shape} for #{count} elements")
        end
        result[axis] = count // known
      end
      unless size(result) == count
        raise ArgumentError.new("Cannot reshape array of size #{count} into shape #{shape}")
      end
      result
    end
  end
end
