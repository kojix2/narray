require "./math/scalar"
require "./math/trig"
require "./math/hyperbolic"
require "./math/exponential"

class NArray(T)
  private struct Inplace(U)
    def initialize(@target : NArray(U))
    end
  end

  # Applies the next `+`, `-`, `*`, or `/` to this array and returns the receiver.
  # The right operand can be a scalar or an array of the same element type.
  # Later operators in the expression use ordinary array arithmetic.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # updated = a.inplace + 3
  # updated.same?(a) # => true
  # a.to_a           # => [4, 5]
  # ```
  def inplace : Inplace(T)
    Inplace(T).new(self)
  end

  # Element-wise arithmetic. Array operands use trailing-dimension broadcasting.
  # Fixed-width integer addition, subtraction, and multiplication wrap in the result type.
  {% for op, operation in {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"} %}
    {% element_op = op == "/" ? "quotient".id : "element_#{operation.id}".id %}
    {% zip_op = op == "/" ? "zip_arithmetic".id : "zip_promoted_arithmetic".id %}

    {% if op != "/" %}
      private def {{ element_op }}(left : Int::Primitive, right : Int::Primitive)
        left {{ "&#{op.id}".id }} right
      end

      private def {{ element_op }}(left, right)
        left {{ op.id }} right
      end
    {% end %}

    {% description, array_result, scalar_result = {
         "+": {"Adds".id, "[3, 6]".id, "[4, 6]".id},
         "-": {"Subtracts".id, "[1, 2]".id, "[0, 2]".id},
         "*": {"Multiplies by".id, "[2, 8]".id, "[4, 8]".id},
         "/": {"Divides by".id, "[2, 2]".id, "[1, 2]".id},
       }[op.id.symbolize] %}
    # {{ description }} *other* element by element. The two shapes broadcast along their trailing axes.
    #
    # ```crystal
    # a = NArray(Int32)[2, 4]
    # b = NArray(Int32)[1, 2]
    # (a {{ op.id }} b).to_a # => {{ array_result }}
    # ```
    def {{ op.id }}(other : NArray(U)) forall U
      {{ zip_op }}(other, {{ operation }}) { |a, b| {{ element_op }}(a, b) }
    end

    # {{ description }} the same *scalar* for each element of the array.
    {% if op == "/" %}
      # Integer quotients truncate toward zero.
    {% end %}
    #
    # ```crystal
    # a = NArray(Int32)[2, 4]
    # (a {{ op.id }} 2).to_a # => {{ scalar_result }}
    # ```
    def {{ op.id }}(scalar : Number | Complex)
      {% if op == "/" && flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
        \{% if T == Float32 || T == Float64 %}
          if scalar.is_a?(T) && size >= AVX2_DIVISION_MIN_RUN && CpuFeatures::AVX2 && @buffer.materialized?
            return divide_avx2(scalar)
          end
        \{% end %}
      {% end %}
      map_numeric(primitive_operand: scalar.is_a?(Number::Primitive), transpose_result: {{ op != "/" }}) do |a|
        {{ element_op }}(a, scalar)
      end
    end

    struct Inplace(U)
      def {{ op.id }}(other : NArray(U) | Number | Complex) : NArray(U)
        @target.{{ "inplace_#{operation.id}".id }}(other)
      end
    end

    protected def {{ "inplace_#{operation.id}".id }}(other : NArray(T)) : self
      zip_update(other, {{ operation }}) { |a, b| {{ element_op }}(a, b) }
    end

    # Updates the receiver using its element type. Integer arrays require a
    # scalar that can be represented by that type without losing its fraction.
    protected def {{ "inplace_#{operation.id}".id }}(scalar : Number | Complex) : self
      value = in_place_operand(scalar)
      update_each { |a| {{ element_op }}(a, value) }
    end
  {% end %}

  private def in_place_operand(scalar : Number) : T
    value = self.class.convert(scalar)
    {% if T <= Int %}
      unless value == scalar
        raise ArgumentError.new("In-place integer arithmetic requires a whole-number scalar representable as #{T}")
      end
    {% end %}
    value
  end

  private def in_place_operand(scalar : Complex) : T
    {% if T == Complex %}
      scalar
    {% else %}
      in_place_operand(scalar.to_f64)
    {% end %}
  end

  private def quotient(a : Int, b : Int)
    a.tdiv(b)
  end

  private def quotient(a, b)
    a / b
  end

  # Negates each element and returns a new array of the same type.
  #
  # ```
  # (-NArray(Int32)[1, -2]).to_a # => [-1, 2]
  # ```
  def - : NArray(T)
    map { |value| T.new(-value) }
  end

  # Broadcasts two arrays and applies a block to each pair of elements.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # b = NArray(Int32)[10, 20]
  # a.zip_map(b) { |value, offset| value + offset }.to_a # => [11, 22, 13, 24]
  # ```
  def zip_map(other : NArray(U), & : T, U -> V) : NArray(V) forall U, V
    result_shape = zip_shape(other.dimensions, "combine")
    zip_values(other, result_shape, elements, other.elements) { |a, b| yield a, b }
  end

  private macro promoted_integer_type(operand_types)
    {% signed_types = [Int8, Int16, Int32, Int64, Int128] %}
    {% unsigned_types = [UInt8, UInt16, UInt32, UInt64, UInt128] %}
    {% operands = operand_types.map(&.resolve) %}
    {% signed_rank = -1 %}
    {% unsigned_rank = -1 %}
    {% for type, rank in signed_types %}
      {% signed_rank = rank if operands.includes?(type.resolve) %}
    {% end %}
    {% for type, rank in unsigned_types %}
      {% unsigned_rank = rank if operands.includes?(type.resolve) %}
    {% end %}

    # A signed type needs an extra bit to cover an unsigned operand's range.
    # Signed/UInt128 pairs use Int128 and compute modulo 2**128.
    {% if signed_rank < 0 %}
      {{ unsigned_types[unsigned_rank] }}
    {% elsif signed_rank > unsigned_rank %}
      {{ signed_types[signed_rank] }}
    {% elsif unsigned_rank < signed_types.size - 1 %}
      {{ signed_types[unsigned_rank + 1] }}
    {% else %}
      Int128
    {% end %}
  end

  private def zip_promoted_arithmetic(other : NArray(U), operation : String, &) forall U
    {% if T <= Int::Primitive && U <= Int::Primitive %}
      result_type = promoted_integer_type({{ T.union_types + U.union_types }})
      zip_arithmetic(other, operation) { |a, b| yield result_type.new!(a), result_type.new!(b) }
    {% else %}
      zip_arithmetic(other, operation) { |a, b| yield a, b }
    {% end %}
  end

  {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
    # Shorter runs did not consistently recover the cost of dispatch.
    private AVX2_DIVISION_MIN_RUN = 1024

    @[TargetFeature("+avx2")]
    private def divide_inplace_avx2(target : Slice(T), source : Slice(T)) : self
      target.each_with_index { |value, i| target[i] = value / source[i] }
      self
    end

    @[TargetFeature("+avx2")]
    private def divide_avx2(scalar : T) : NArray(T)
      map_numeric { |a| a / scalar }
    end

    @[TargetFeature("+avx2")]
    private def divide_avx2(other : NArray(T), shape : ::Array(Int32)) : NArray(T)
      zip_values(other, shape, elements.to_unsafe, other.elements.to_unsafe) { |a, b| a / b }
    end
  {% end %}

  private def zip_arithmetic(other : NArray(U), operation : String, & : T, U -> V) : NArray(V) forall U, V
    result_shape = zip_shape(other.dimensions, operation)
    unless size == Layout.size(@shape) && other.size == Layout.size(other.dimensions)
      raise ArgumentError.new("Array data does not match its shape")
    end

    {% if (T <= Int::Primitive || T <= Float || T == Complex) &&
            (U <= Int::Primitive || U <= Float || U == Complex) %}
      # Read a fresh matrix view directly when both operands have compatible rows.
      if operation == "add" && ndim == 2 && @shape == result_shape && size >= 1024
        if result = zip_left_matrix_view(other, result_shape) { |a, b| yield a, b }
          return result
        end
      end
      {% if T == U && (T == Float32 || T == Float64) && flag?(:linux) && flag?(:x86_64) &&
              compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
        if operation == "divide" && CpuFeatures::AVX2
          # A broadcast only processes the last dimension as one contiguous run.
          length = @shape == other.dimensions ? size : result_shape.last
          if length >= AVX2_DIVISION_MIN_RUN && @buffer.materialized? && other.buffer.materialized?
            return divide_avx2(other, result_shape)
          end
        end
      {% end %}
      # Primitive arithmetic cannot resize the input buffers. Verify their
      # lengths once so the compiler can vectorize the arithmetic loops.
      zip_values(other, result_shape, elements.to_unsafe, other.elements.to_unsafe) { |a, b| yield a, b }
    {% else %}
      zip_values(other, result_shape, elements, other.elements) { |a, b| yield a, b }
    {% end %}
  end

  private def zip_left_matrix_view(other : NArray(U), shape, & : T, U -> V) : NArray(V)? forall U, V
    return unless left = @buffer.projection
    return unless other.ndim == 2

    right_shape = other.dimensions
    if right_shape == shape
      return unless right = other.buffer.projection
      return zip_matching_matrix_views(left, right, shape) { |x, y| yield x, y }
    end

    rows, columns = shape
    by_column = right_shape == [1, columns]
    return unless by_column || right_shape == [rows, 1]
    b = other.elements.to_unsafe
    if a = left.transposed_matrix_data(rows, columns)
      row_stride, column_stride = by_column ? {1, 0} : {0, 1}
      data = zip_view_rows(a.to_unsafe, rows, b, row_stride, column_stride, columns, rows) { |x, y| yield x, y }
      return NArray(V).from_storage([columns, rows], data).transpose
    elsif a_rows = left.matrix_rows(rows, columns)
      a, a_stride = a_rows
      row_stride, column_stride = by_column ? {0, 1} : {1, 0}
      data = zip_view_rows(a, a_stride, b, row_stride, column_stride, rows, columns) { |x, y| yield x, y }
      return NArray(V).from_storage(shape, data)
    end
    nil
  end

  # Fuse the two copies on first use. Repeated reads can use cached storage.
  private def zip_matching_matrix_views(left : Projection(T), right : Projection(U), shape,
                                        & : T, U -> V) : NArray(V)? forall U, V
    rows, columns = shape
    if a = left.transposed_matrix_data(rows, columns)
      if b = right.transposed_matrix_data(rows, columns)
        first, second = a.to_unsafe, b.to_unsafe
        return NArray(V).build([columns, rows], size) { |i| yield first[i], second[i] }.transpose
      end
    elsif a_rows = left.matrix_rows(rows, columns)
      if b_rows = right.matrix_rows(rows, columns)
        a, a_stride = a_rows
        b, b_stride = b_rows
        data = zip_view_rows(a, a_stride, b, b_stride, 1, rows, columns) { |x, y| yield x, y }
        return NArray(V).from_storage(shape, data)
      end
    end
    nil
  end

  private def zip_view_rows(a : Pointer(T), a_stride : Int32, b : Pointer(U),
                            b_stride : Int32, b_column_stride : Int32, rows : Int32, columns : Int32,
                            & : T, U -> V) : Buffer(V) forall U, V
    NArray(V).build_buffer(rows * columns) do |output|
      rows.times do |row|
        left = a + row * a_stride
        right = b + row * b_stride
        target = output + row * columns
        if b_column_stride == 0
          value = right[0]
          columns.times { |column| target[column] = yield left[column], value }
        else
          columns.times { |column| target[column] = yield left[column], right[column] }
        end
      end
    end
  end

  private def zip_shape(other_shape : ::Array(Int32), operation : String)
    return @shape.dup if @shape == other_shape
    NArray.broadcast_shapes(@shape, other_shape) ||
      raise ArgumentError.new("Cannot #{operation} arrays with incompatible shapes: #{@shape} and #{other_shape}")
  end

  private def zip_values(other : NArray(U), result_shape : ::Array(Int32), left, right, & : T, U -> V) : NArray(V) forall U, V
    count = Layout.size(result_shape)
    return NArray(V).from_storage(result_shape, [] of V) if count == 0

    if @shape == other.dimensions
      return NArray(V).build(result_shape, count) { |i| yield left[i], right[i] }
    end

    left_strides = Layout.broadcast_strides(@shape, result_shape)
    right_strides = Layout.broadcast_strides(other.dimensions, result_shape)
    result = {% if V == Bool %}
               PackedBits.build_stream(count) do |writer|
                 Layout.each_broadcast_run(result_shape, left_strides, right_strides) do |_, a, b, length, left_step, right_step|
                   left_row = Layout.row(left, a)
                   right_row = Layout.row(right, b)
                   length.times do |index|
                     writer.push(yield left_row[index * left_step], right_row[index * right_step])
                   end
                 end
               end
             {% else %}
               NArray(V).build_buffer(count) do |buffer|
                 Layout.each_broadcast_run(result_shape, left_strides, right_strides) do |start, a, b, length, left_step, right_step|
                   output_row = buffer + start
                   left_row = Layout.row(left, a)
                   right_row = Layout.row(right, b)
                   if left_step == 0
                     item = left_row[0]
                     if right_step == 0
                       other_item = right_row[0]
                       length.times { |i| output_row[i] = yield item, other_item }
                     else
                       length.times { |i| output_row[i] = yield item, right_row[i] }
                     end
                   elsif right_step == 0
                     item = right_row[0]
                     length.times { |i| output_row[i] = yield left_row[i], item }
                   else
                     length.times { |i| output_row[i] = yield left_row[i], right_row[i] }
                   end
                 end
               end
             {% end %}
    NArray(V).from_storage(result_shape, result)
  end

  private def update_each(& : T -> T) : self
    {% if T <= Float || T == Complex %}
      mutable_elements.map! { |value| yield value }
    {% else %}
      result = elements.map { |value| yield value }
      {% if T == Bool %}
        mutable_elements.replace(result)
      {% else %}
        mutable_elements.move_from(result)
      {% end %}
    {% end %}
    self
  end

  private def zip_update(other : NArray(T), operation : String, & : T, T -> T) : self
    {% if T <= Int::Primitive && !T.union? %}
      # Integer division can fail midway; compute before changing its receiver.
      if operation != "divide" && @shape == other.dimensions && size == other.size
        target = mutable_elements.to_unsafe
        source = other.elements.to_unsafe
        size.times { |i| target[i] = yield target[i], source[i] }
        return self
      end
    {% elsif T <= Float || T == Complex %}
      if @shape == other.dimensions
        target = mutable_elements
        source = other.elements
        {% if (T == Float32 || T == Float64) && flag?(:linux) && flag?(:x86_64) &&
                compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
          if operation == "divide" && target.size >= AVX2_DIVISION_MIN_RUN &&
             CpuFeatures::AVX2 && target.to_unsafe != source.to_unsafe
            return divide_inplace_avx2(target, source)
          end
        {% end %}
        target.each_with_index { |value, i| target[i] = yield value, source[i] }
        return self
      end
    {% end %}

    result = zip_arithmetic(other, operation) { |a, b| yield a, b }
    if @shape == result.dimensions
      {% if T == Bool %}
        mutable_elements.replace(result.elements)
      {% else %}
        mutable_elements.move_from(result.elements)
      {% end %}
    else
      arena = @buffer.arena
      storage = result.buffer
      @buffer = if storage.arena.same?(arena)
                  storage
                else
                  Buffer(T).new(storage.copy_data(arena), arena: arena)
                end
      @shape = result.dimensions
    end
    self
  end

  # Contracts vectors or multiplies matrices, like `NArray.dot`.
  #
  # ```
  # a = NArray(Int32)[2, 3]
  # a.dot(NArray(Int32)[4, 5]).extract # => 23
  # ```
  def dot(other : NArray(U)) forall U
    NArray.dot(self, other)
  end

  # Multiplies this array by a matrix or vector, using the same rules as `#dot`.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.matmul(NArray(Int32)[10, 20]).to_a # => [50, 110]
  # ```
  def matmul(other : NArray(U)) forall U
    dot(other)
  end

  # Multiplies the broadcast operands element by element and sums the products to a scalar.
  #
  # ```
  # a = NArray(Int32)[1, 2, 3]
  # a.mulsum(NArray(Int32)[2, 4, 6]) # => 28
  # ```
  def mulsum(other : NArray(U), *, nan : Bool = false) forall U
    {% if T == U && (T == Float32 || T == Float64) %}
      if !nan && dense_product?(other)
        return sum_products(elements.to_unsafe, other.elements.to_unsafe, size)
      end
    {% end %}
    product = self * other
    product.sum_values(product.elements, nan)
  end

  # Multiplies the broadcast operands and sums the products along *axis*.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.mulsum(NArray(Int32)[10, 20], axis: 1).to_a # => [50, 110]
  # ```
  def mulsum(other : NArray(U), *, axis, keepdims : Bool = false, nan : Bool = false) forall U
    {% if T == U && (T == Float32 || T == Float64) %}
      if axis.is_a?(Int32) && ndim == 2 && !nan && dense_product?(other)
        return matrix_mulsum(other, Layout.axis(axis, ndim), keepdims)
      end
    {% end %}
    product = self * other
    product.reduce_axis(axis, keepdims) { |group| product.sum_values(group, nan) }
  end

  private def dense_product?(other : NArray(T)) : Bool
    @shape == other.dimensions && size == other.size && size == Layout.size(@shape) &&
      @buffer.materialized? && other.buffer.materialized?
  end

  # Match the materialized product's rounding and left-to-right sum.
  private def sum_products(left : Pointer(T), right : Pointer(T), count : Int32) : T
    total = T.zero
    count.times { |i| total += left[i] * right[i] }
    total
  end

  private def matrix_mulsum(other : NArray(T), axis : Int32, keepdims : Bool) : NArray(T)
    rows, columns = @shape
    left = elements.to_unsafe
    right = other.elements.to_unsafe
    if axis == 1
      return NArray(T).build(keepdims ? [rows, 1] : [rows], rows) do |row|
        start = row * columns
        sum_products(left + start, right + start, columns)
      end
    end

    # Vectorize across independent columns, retaining row order within each sum.
    data = NArray(T).build_buffer(columns) do |output|
      output.clear(columns)
      rows.times do |row|
        start = row * columns
        a = left + start
        b = right + start
        columns.times { |j| output[j] += a[j] * b[j] }
      end
    end
    NArray(T).from_storage(keepdims ? [1, columns] : [columns], data)
  end

  # Computes the sum of element-wise products along one axis, defaulting to the last axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.inner(NArray(Int32)[2, 1]).to_a # => [4, 10]
  # ```
  def inner(other : NArray(U), *, axis : Int32 = -1) forall U
    mulsum(other, axis: axis)
  end

  # Forms an outer product. Two vectors produce a matrix with one value for each pair of elements.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # a.outer(NArray(Int32)[3, 4, 5]).to_a(Array(Array(Int32))) # => [[3, 4, 5], [6, 8, 10]]
  # ```
  def outer(other : NArray(U), *, axis : Int32? = nil) forall U
    if axis
      relative = Layout.axis(axis, ndim) - {ndim, other.ndim}.max
      if relative < -{ndim, other.ndim}.min
        raise ArgumentError.new("Outer-product axis has no corresponding dimension")
      end
      expand_dims(relative + ndim + 1) * other.expand_dims(relative + other.ndim)
    elsif other.ndim == 0
      self * other
    else
      expand_dims(-1) * other.expand_dims(-2)
    end
  end

  # Forms a Kronecker product by multiplying the right operand by each element of the left operand.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # b = NArray(Int32)[[0, 1], [1, 0]]
  # a.kron(b).shape         # => [4, 4]
  # a.kron(b)[0, true].to_a # => [0, 1, 0, 2]
  # ```
  def kron(other : NArray(U)) forall U
    rank = {ndim, other.ndim}.max
    left = ::Array(Int32).new(rank - ndim, 1).concat(@shape)
    right = ::Array(Int32).new(rank - other.ndim, 1).concat(other.dimensions)
    a = left.flat_map { |length| [length, 1] }
    b = right.flat_map { |length| [1, length] }
    dimensions = left.map_with_index { |length, dim| Layout.size([length, right[dim]]) }
    (reshape(a) * other.reshape(b)).reshape!(dimensions)
  end

  # Matrix multiplication with vector contraction and broadcasting of batch axes.
  # A vector-vector product returns a zero-dimensional array.
  # A CBLAS library can change the order of floating-point operations.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # b = NArray(Int32)[[5, 6], [7, 8]]
  # NArray.dot(a, b).to_a(Array(Array(Int32))) # => [[19, 22], [43, 50]]
  # ```
  def self.dot(a : NArray(T), b : NArray(U)) forall T, U
    {% if T <= Int::Primitive && U <= Int::Primitive %}
      dot_with_type(a, b, promoted_integer_type({{ T.union_types + U.union_types }}))
    {% elsif T == U %}
      dot_with_type(a, b, T)
    {% elsif T == Complex || U == Complex %}
      dot_with_type(a.cast_to(Complex), b.cast_to(Complex), Complex)
    {% else %}
      dot_with_type(a.cast_to(Float64), b.cast_to(Float64), Float64)
    {% end %}
  end

  {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
    private MATMUL_TILES = :avx2
  {% elsif flag?(:darwin) && flag?(:aarch64) && !flag?(:narray_blas) %}
    private MATMUL_TILES = :neon
  {% else %}
    private MATMUL_TILES = nil
  {% end %}

  private def self.dot_with_type(a : NArray(T), b : NArray(U), result_type : V.class) : NArray(V) forall T, U, V
    return a * b if a.ndim == 0 || b.ndim == 0
    a_vector = a.ndim == 1
    b_vector = b.ndim == 1
    rows = a_vector ? 1 : a.dimensions[-2]
    length = a.dimensions[-1]
    cols = b_vector ? 1 : b.dimensions[-1]
    unless length == (b_vector ? b.dimensions[0] : b.dimensions[-2])
      raise ArgumentError.new("Inner dimensions must match: #{a.dimensions} and #{b.dimensions}")
    end

    {% if T == V && U == V && (V == Float32 || V == Float64 || V == Complex) %}
      if a_vector && b_vector && a.size == length && b.size == length
        left = a.elements
        right = b.elements
        {% if flag?(:narray_blas) %}
          if length > 0
            total = BLAS.dot(left, right)
            return NArray(V).build([] of Int32, 1) { total }
          end
        {% end %}
        total = V.zero
        x, y = left.to_unsafe, right.to_unsafe
        length.times { |i| total += x[i] * y[i] }
        return NArray(V).build([] of Int32, 1) { total }
      end
    {% end %}

    a_batch = a_vector ? [] of Int32 : a.dimensions[...-2]
    b_batch = b_vector ? [] of Int32 : b.dimensions[...-2]
    batch = broadcast_shapes(a_batch, b_batch) ||
            raise ArgumentError.new("Incompatible matrix batch shapes: #{a_batch} and #{b_batch}")
    a_matches_batch = a_batch == batch
    b_matches_batch = b_batch == batch
    output_shape = batch.dup
    output_shape << rows unless a_vector
    output_shape << cols unless b_vector
    count = Layout.size(output_shape)
    return NArray(V).zeros(output_shape) if count == 0 || length == 0

    {% if T == V && U == V && (V == Float32 || V == Float64) && MATMUL_TILES %}
      {% width = V == Float32 ? 8 : 4 %}
      wide_tiles = (rows & 3) == 0 && cols % {{ width * 2 }} == 0
      tiled = rows >= 16 && cols >= 16 && (wide_tiles || ((rows & 7) == 0 && cols % {{ width }} == 0))
      {% if MATMUL_TILES == :avx2 %}
        tiled &&= CpuFeatures::AVX2
      {% end %}
    {% end %}

    {% if flag?(:narray_blas) && T == V && U == V && (V == Float32 || V == Float64 || V == Complex) %}
      use_blas = true
      {% if (V == Float32 || V == Float64) && MATMUL_TILES == :avx2 %}
        if tiled && a_matches_batch && b_matches_batch && !a.buffer.projection && !b.buffer.projection
          # The register-tiled kernel reads dense operands directly. Favor it
          # when one product fits in L1 and needs no packing or broadcasting.
          cells = rows.to_i64 * length + length.to_i64 * cols + rows.to_i64 * cols
          use_blas = cells * sizeof(V) > CpuFeatures::L1_DATA_CACHE_SIZE
        end
      {% end %}
      if use_blas
        unless a.size == Layout.size(a.dimensions) && b.size == Layout.size(b.dimensions)
          raise ArgumentError.new("Matrix data does not match its shape")
        end
        left_data, left_stride, left_transpose = a.blas_matrix_data(rows, length)
        right_data, right_stride, right_transpose = b.blas_matrix_data(length, cols)
        data = NArray(V).build_buffer(count) do |output|
          if batch.empty?
            BLAS.multiply(rows, cols, length, left_data, left_stride, left_transpose,
              right_data, right_stride, right_transpose, output)
          elsif a_matches_batch && b_matches_batch
            left_cells = rows * length
            right_cells = length * cols
            output_cells = rows * cols
            (count // output_cells).times do |i|
              BLAS.multiply(rows, cols, length, left_data + i * left_cells, left_stride, left_transpose,
                right_data + i * right_cells, right_stride, right_transpose, output + i * output_cells)
            end
          else
            left_batches = Layout.broadcast_strides(a_batch, batch)
            right_batches = Layout.broadcast_strides(b_batch, batch)
            Layout.each_broadcast_run(batch, left_batches, right_batches) do |start, first, second, planes, step_a, step_b|
              planes.times do |i|
                left_plane = left_data + (first + i * step_a) * rows * length
                right_plane = right_data + (second + i * step_b) * length * cols
                BLAS.multiply(rows, cols, length, left_plane, left_stride, left_transpose,
                  right_plane, right_stride, right_transpose, output + (start + i) * rows * cols)
              end
            end
          end
        end
        return NArray(V).from_storage(output_shape, data)
      end
    {% end %}

    left = a_vector ? a.reshape([1, length]) : a
    right = b_vector ? b.reshape([length, 1]) : b
    left = left.broadcast_to(batch + [rows, length]) unless a_matches_batch
    right = right.broadcast_to(batch + [length, cols]) unless b_matches_batch
    unless left.size == Layout.size(left.dimensions) && right.size == Layout.size(right.dimensions)
      raise ArgumentError.new("Matrix data does not match its shape")
    end

    {% if T == V && U == V && (V == Float32 || V == Float64) && MATMUL_TILES %}
      if tiled
        a_data = left.elements.to_unsafe
        b_data = right.elements.to_unsafe
        output = NArray(V).build_buffer(count) do |target|
          matrix_cells = rows * cols
          (count // matrix_cells).times do |matrix|
            a_plane = a_data + matrix.to_i64 * rows * length
            b_plane = b_data + matrix.to_i64 * length * cols
            destination = target + matrix * matrix_cells
            if wide_tiles
              matmul_float_tiles_2(a_plane, b_plane, destination, rows, length, cols)
            else
              matmul_float_tiles_1(a_plane, b_plane, destination, rows, length, cols)
            end
          end
        end
        return NArray(V).from_storage(output_shape, output)
      end
    {% end %}

    # Accumulate across contiguous rows of the right operand and the output.
    # Each output element visits the contraction dimension in increasing order.
    data = NArray(V).build_buffer(count) do |target|
      contents = target.to_slice(count).fill(V.zero)
      a_data, b_data, output = {% if V <= Int::Primitive || V <= Float || V == Complex %}
                                 {left.elements.to_unsafe, right.elements.to_unsafe, target}
                               {% else %}
                                 {left.elements, right.elements, contents}
                               {% end %}
      (count // (rows * cols)).times do |matrix|
        rows.times do |row|
          a_offset = (matrix * rows + row) * length
          out_start = (matrix * rows + row) * cols
          out_row = Layout.row(output, out_start)
          length.times do |k|
            value = a_data[a_offset + k]
            b_row = Layout.row(b_data, (matrix * length + k) * cols)
            {% if V <= Int::Primitive %}
              factor = V.new!(value)
              cols.times do |col|
                out_row[col] = out_row[col] &+ (factor &* V.new!(b_row[col]))
              end
            {% else %}
              cols.times { |col| out_row[col] += value * b_row[col] }
            {% end %}
          end
        end
      end
    end
    NArray(V).from_storage(output_shape, data)
  end

  {% if flag?(:narray_blas) %}
    protected def blas_matrix_data(rows : Int32, columns : Int32) : Tuple(T*, Int32, Int32)
      if ndim == 2 && (projection = @buffer.projection)
        if transposed = projection.transposed_matrix_data(rows, columns)
          return {transposed.to_unsafe, rows, BLAS::TRANS}
        end
        if strided = projection.matrix_rows(rows, columns)
          pointer, stride = strided
          return {pointer, stride, BLAS::NO_TRANS} if stride >= columns
        end
      end
      {elements.to_unsafe, columns, BLAS::NO_TRANS}
    end
  {% end %}

  {% if MATMUL_TILES %}
    # The same tile holds eight AVX2 or sixteen NEON vectors. Accumulate
    # independent columns in parallel, keeping each sum in contraction order.
    {% for vectors in 1..2 %}
      {% tile_rows = 8 // vectors %}
      {% if MATMUL_TILES == :avx2 %}
        @[TargetFeature("+avx2")]
      {% end %}
      private def self.matmul_float_tiles_{{ vectors }}(a : Pointer(V), b : Pointer(V), output : Pointer(V),
                                          rows : Int32, length : Int32, cols : Int32) : Nil forall V
        (0...rows).step({{ tile_rows }}) do |row|
          \{% for i in 0...{{ tile_rows }} %}
            left\{{i}} = a + (row + \{{i}}) * length
          \{% end %}
          (0...cols).step(\{{V == Float32 ? {{ vectors * 8 }} : {{ vectors * 4 }}}}) do |col|
            \{% for i in 0...{{ tile_rows }} %}
              \{% for j in 0...(V == Float32 ? {{ vectors * 8 }} : {{ vectors * 4 }}) %}
                total\{{i}}_\{{j}} = V.zero
              \{% end %}
            \{% end %}
            right = b + col
            length.times do |k|
              \{% for j in 0...(V == Float32 ? {{ vectors * 8 }} : {{ vectors * 4 }}) %}
                value\{{j}} = right[\{{j}}]
              \{% end %}
              \{% for i in 0...{{ tile_rows }} %}
                factor\{{i}} = left\{{i}}[k]
                \{% for j in 0...(V == Float32 ? {{ vectors * 8 }} : {{ vectors * 4 }}) %}
                  total\{{i}}_\{{j}} += factor\{{i}} * value\{{j}}
                \{% end %}
              \{% end %}
              right += cols
            end
            \{% for i in 0...{{ tile_rows }} %}
              row\{{i}} = output + (row + \{{i}}) * cols + col
              \{% for j in 0...(V == Float32 ? {{ vectors * 8 }} : {{ vectors * 4 }}) %}
                row\{{i}}[\{{j}}] = total\{{i}}_\{{j}}
              \{% end %}
            \{% end %}
          end
        end
      end
    {% end %}
  {% end %}

  # Multiplies two arrays using the same contraction and broadcasting rules as `.dot`.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # NArray.matmul(a, NArray(Int32).eye(2)).to_a # => [1, 2, 3, 4]
  # ```
  def self.matmul(a : NArray, b : NArray)
    dot(a, b)
  end
end
