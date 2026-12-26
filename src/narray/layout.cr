class NArray(T)
  private module Layout
    struct Strided
      getter size : Int32
      getter start : Int32

      def transposed_matrix? : Bool
        @shape.size == 2 && @strides[0] == 1 && @strides[1] == @shape[0]
      end

      def transpose_of?(rows : Int32, columns : Int32) : Bool
        transposed_matrix? && @shape[0] == rows && @shape[1] == columns
      end

      def initialize(@shape : ::Array(Int32), @strides : ::Array(Int32), @start : Int32)
        @size = Layout.size(@shape)
      end

      def matrix_row_stride(rows : Int32, columns : Int32) : Int32?
        @strides[0] if @shape.size == 2 && @shape[0] == rows && @shape[1] == columns && @strides[1] == 1
      end

      def offset(index : Int32) : Int32
        result = @start
        (@shape.size - 1).downto(0) do |axis|
          index, coordinate = index.divmod(@shape.unsafe_fetch(axis))
          result += coordinate * @strides.unsafe_fetch(axis)
        end
        result
      end

      def each_offset(&)
        Layout.each_offset(@shape, @strides) { |index, offset| yield index, @start + offset }
      end

      def copy(input : Pointer(U), output : Pointer(U)) : Nil forall U
        input += @start
        if @shape.size == 2 && @strides[1] == 1
          rows, columns = @shape
          if @strides[0] == columns
            output.copy_from(input, size)
          else
            {% if ((U <= Number::Primitive && !U.union?) || U == Complex) &&
                    flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
              row_bytes = columns.to_i64 * sizeof(U)
              if row_bytes * rows >= 1024 * 1024 && (row_bytes & 127) == 0 &&
                 (output.address & 31) == 0 && CpuFeatures::AVX2
                stream_rows(input.as(UInt8*), output.as(UInt8*), rows, row_bytes, @strides[0].to_i64 * sizeof(U))
                return
              end
            {% end %}
            rows.times do |row|
              (output + row * columns).copy_from(input + row * @strides[0], columns)
            end
          end
        elsif @strides.last? == 1
          copy_runs(input, output)
        elsif @shape.size == 2 && @strides[0] == 1
          rows, columns = @shape
          {% if U <= Number::Primitive && !U.union? && U != Int128 && U != UInt128 %}
            transpose_plane(input, output, rows, columns, @strides[1])
          {% else %}
            copy_plane(input, output, rows, columns, @strides[1], columns)
          {% end %}
        elsif inner = @strides.index(1)
          copy_planes(input, output, inner)
        else
          Layout.each_offset(@shape, @strides) { |index, offset| output[index] = input[offset] }
        end
      end

      {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
        # Large strided copies write a new contiguous destination. Streaming
        # complete blocks avoids fetching the destination cache lines first.
        @[TargetFeature("+avx2")]
        @[NoInline]
        private def stream_rows(input : UInt8*, output : UInt8*, rows : Int32, width : Int64, stride : Int64) : Nil
          rows.times do
            asm("xorq %rax, %rax
                 1:
                 vmovdqu ($0,%rax), %ymm0
                 vmovdqu 32($0,%rax), %ymm1
                 vmovdqu 64($0,%rax), %ymm2
                 vmovdqu 96($0,%rax), %ymm3
                 vmovntdq %ymm0, ($1,%rax)
                 vmovntdq %ymm1, 32($1,%rax)
                 vmovntdq %ymm2, 64($1,%rax)
                 vmovntdq %ymm3, 96($1,%rax)
                 addq $$128, %rax
                 cmpq $2, %rax
                 jb 1b"
                    :: "r"(input), "r"(output), "r"(width) : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "cc", "memory" : "volatile")
            input += stride
            output += width
          end
          asm("sfence" ::: "memory" : "volatile")
        end
      {% end %}

      def copy(input : PackedBits) : PackedBits
        unless @strides.last? == 1
          if transposed_matrix?
            return input.transpose_matrix(@start, @shape[1], @shape[0])
          end
          return PackedBits.build_stream(size) do |writer|
            each_offset { |_, offset| writer.push(input.unsafe_fetch(offset)) }
          end
        end

        output = PackedBits.new(size)
        rank, width = contiguous_run
        Layout.each_offset(@shape.first(rank), @strides.first(rank)) do |run, offset|
          output.copy_run_from(input, @start + offset, run * width, width)
        end
        output
      end

      # Visit the source by stride and write results in logical row-major order.
      def map_values(input : Pointer(U), output : Pointer(V), &) : Nil forall U, V
        input += @start
        if @strides.last? == 1
          width = @shape.last
          Layout.each_offset(@shape[...-1], @strides[...-1]) do |row, offset|
            source, target = input + offset, output + row * width
            width.times { |i| target[i] = yield source[i] }
          end
        else
          Layout.each_offset(@shape, @strides) { |index, offset| output[index] = yield input[offset] }
        end
      end

      private def contiguous_run : Tuple(Int32, Int32)
        width = 1
        rank = @shape.size
        while rank > 0 && @strides[rank - 1] == width
          rank -= 1
          width *= @shape[rank]
        end
        {rank, width}
      end

      private def copy_runs(input, output) : Nil
        rank, width = contiguous_run
        Layout.each_offset(@shape.first(rank), @strides.first(rank)) do |run, offset|
          (output + run * width).copy_from(input + offset, width)
        end
      end

      # Tile across the fastest input and output axes. The remaining axes
      # select a plane, including when neither axis is adjacent in the result.
      private def copy_planes(input, output, input_inner : Int32) : Nil
        output_inner = @shape.size - 1
        result_strides = Layout.strides(@shape)
        positions = (0...output_inner).reject { |axis| axis == input_inner }
        outer_shape = positions.map { |axis| @shape[axis] }
        source_steps = positions.map { |axis| @strides[axis] }
        output_steps = positions.map { |axis| result_strides[axis] }
        width, height = @shape[input_inner], @shape[output_inner]
        input_stride, output_stride = @strides[output_inner], result_strides[input_inner]

        Layout.each_offset(outer_shape, source_steps) do |plane, input_offset|
          output_offset = 0
          (outer_shape.size - 1).downto(0) do |axis|
            plane, coordinate = plane.divmod(outer_shape[axis])
            output_offset += coordinate * output_steps[axis]
          end
          copy_plane(input + input_offset, output + output_offset, width, height, input_stride, output_stride)
        end
      end

      private def transpose_plane(input, output, width : Int32, height : Int32, input_stride : Int32) : Nil
        # Tile in both directions and unpack the common 4x4 block. The loads
        # and the stores each visit four adjacent elements at a time.
        full_width = width & ~3
        full_height = height & ~3
        (0...full_width).step(16) do |first_column|
          last_column = {full_width, first_column + 16}.min
          (0...full_height).step(16) do |first_row|
            last_row = {full_height, first_row + 16}.min
            (first_column...last_column).step(4) do |column|
              (first_row...last_row).step(4) do |row|
                source = input + row.to_i64 * input_stride + column
                target = output + column.to_i64 * height + row
                {% for i in 0..3 %}
                  {% for j in 0..3 %}
                    v{{i}}_{{j}} = source[{{i}}.to_i64 * input_stride + {{j}}]
                  {% end %}
                {% end %}
                {% for j in 0..3 %}
                  {% for i in 0..3 %}
                    target[{{j}}.to_i64 * height + {{i}}] = v{{i}}_{{j}}
                  {% end %}
                {% end %}
              end
            end
          end
          (first_column...last_column).each do |column|
            (full_height...height).each do |row|
              output[column.to_i64 * height + row] = input[row.to_i64 * input_stride + column]
            end
          end
        end
        (full_width...width).each do |column|
          height.times do |row|
            output[column.to_i64 * height + row] = input[row.to_i64 * input_stride + column]
          end
        end
      end

      private def copy_plane(input, output, width, height, input_stride, output_stride) : Nil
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
    end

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
    def self.row(data, start : Int32)
      IndexedRow(typeof(data)).new(data, start)
    end

    private struct IndexedRow(S)
      def initialize(@data : S, @start : Int32)
      end

      def [](column : Int32)
        @data[@start + column]
      end

      def []=(column : Int32, value)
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
