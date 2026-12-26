require "complex"

class NArray(T)
  include Enumerable(T)

  def self.new
    zeros([] of Int32)
  end

  def self.new(*shape : Int32)
    zeros(shape.to_a)
  end

  def self.new(shape : ::Array(Int32))
    zeros(shape)
  end

  def self.[] : NArray(T)
    from_storage([0], [] of T)
  end

  def self.new_like(other : NArray)
    zeros(other.dimensions)
  end

  def self.zeros(shape : ::Array(Int32))
    {% if (T <= Number::Primitive && !T.union?) || T == Bool %}
      dimensions = shape.dup
      count = Layout.size(dimensions)
      bytes = {% if T == Bool %} (count.to_i64 + 7) // 8 {% else %} count.to_i64 * sizeof(T) {% end %}
      zero = {% if T == Bool %} false {% else %} T.zero {% end %}
      if bytes >= 4096
        return from_storage(dimensions, Buffer(T).new(ConstantData(T).new(count, zero)))
      end
      {% if T == Bool %}
        from_storage(dimensions, PackedBits.new(count, zero))
      {% else %}
        from_storage(dimensions, Slice(T).new(count, zero))
      {% end %}
    {% else %}
      full(shape, T.zero)
    {% end %}
  end

  def self.ones(shape : ::Array(Int32))
    full(shape, {% if T == Bool %} true {% else %} T.new(1) {% end %})
  end

  {% for method in %w[zeros ones] %}
    def self.{{ method.id }}
      {{ method.id }}([] of Int32)
    end

    def self.{{ method.id }}(*shape : Int32)
      {{ method.id }}(shape.to_a)
    end
  {% end %}

  def self.full(shape : ::Array(Int32), value : T)
    dimensions = shape.dup
    count = Layout.size(dimensions)
    {% if T == Bool %}
      from_storage(dimensions, PackedBits.new(count, value))
    {% else %}
      from_storage(dimensions, ::Array(T).new(count, value))
    {% end %}
  end

  def self.eye(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    zeros(rows, cols).eye(k)
  end

  # Creates equally spaced values in the half-open interval from *start* to *stop*.
  def self.arange(start : Number, stop : Number, step : Number = 1) : NArray(T)
    raise ArgumentError.new("Step cannot be zero") if step.zero?
    count = {0, ((stop - start) / step).ceil.to_i}.max
    values = ::Array(T).new(count) { |i| T.new(start + i * step) }
    from_storage([count], values)
  end

  # Creates *num* equally spaced values from *start* to *stop*, including both ends.
  # If *num* is 1, the result contains *start*.
  def self.linspace(start : Number, stop : Number, num : Int32 = 50) : NArray(T)
    values = ::Array(T).new(num) do |i|
      T.new(num == 1 ? start.to_f64 : start + (stop - start) * (i / (num - 1).to_f))
    end
    from_storage([num], values)
  end

  def self.logspace(start, stop, num : Int32 = 50, base : Number = 10)
    NArray(Float64).linspace(start, stop, num).map { |x| T.new(base ** x) }
  end

  def self.[](source : ::Array | Range)
    cast(source)
  end

  def self.[](*elements)
    cast(elements.to_a)
  end

  def self.cast(source : ::Array)
    values = [] of T
    from_storage(collect_elements(source, values), values)
  end

  def self.cast(source : Range)
    cast(source.to_a)
  end

  def self.cast(source : NArray)
    source.cast_to(T)
  end

  def self.cast(value)
    from_storage([] of Int32, [convert(value)])
  end

  def self.asarray(source : NArray(T)) : NArray(T)
    source.ndim == 0 ? source.expand_dims(0) : source
  end

  def self.asarray(source)
    asarray(cast(source))
  end

  private def self.collect_elements(source : ::Array(T), values : ::Array(T)) : ::Array(Int32)
    values.concat(source)
    [source.size]
  end

  private def self.collect_elements(source : ::Array(U), values : ::Array(T)) : ::Array(Int32) forall U
    {% if U <= Number || U == Bool || U == Complex %}
      source.each { |value| values << convert(value) }
      [source.size]
    {% else %}
      inner_shape = nil
      source.each do |element|
        current_shape = collect_elements(element, values)
        if inner_shape && inner_shape != current_shape
          raise ArgumentError.new("Nested arrays must have a rectangular shape")
        end
        inner_shape = current_shape
      end
      [source.size].concat(inner_shape || [] of Int32)
    {% end %}
  end

  private def self.collect_elements(value, values : ::Array(T)) : ::Array(Int32)
    values << convert(value)
    [] of Int32
  end

  # :nodoc:
  def self.convert(value : T) : T
    value
  end

  # :nodoc:
  def self.convert(value) : T
    {% if T == Bool %}
      !value.zero?
    {% else %}
      if value.is_a?(Bool)
        T.new(value ? 1 : 0)
      else
        T.new(value)
      end
    {% end %}
  end

  def cast_to(type : U.class) : NArray(U) forall U
    map_numeric(transpose_result: {{U == Float32 || U == Float64}}) { |value| NArray(U).convert(value) }
  end

  def to_i
    cast_to(Int32)
  end

  def to_f
    cast_to(Float64)
  end

  def to_c
    cast_to(Complex)
  end

  def size_bytes
    size.to_i64 * sizeof(T)
  end

  def byte_size
    size_bytes
  end

  def rank
    ndim
  end

  def length
    size
  end

  def total
    size
  end

  def empty?
    size == 0
  end

  def copy : NArray(T)
    copy = {% if T == Bool %}
             @buffer.copy_data.as(PackedBits)
           {% else %}
             @buffer.copy_data.as(Slice(T))
           {% end %}
    NArray(T).from_storage(@shape.dup, copy)
  end

  # Shares element updates with this array.
  def view : NArray(T)
    NArray(T).from_storage(@shape.dup, @buffer)
  end

  def dup : NArray(T)
    copy
  end

  def new_narray
    self.class.zeros(@shape)
  end

  def new_zeros
    self.class.zeros(@shape)
  end

  def new_ones
    self.class.ones(@shape)
  end

  def new_fill(value : T | Number | Complex | Bool)
    self.class.full(@shape, self.class.convert(value))
  end

  def fill(value : T | Number | Complex | Bool) : self
    converted = self.class.convert(value)
    mutable_elements.fill(converted)
    self
  end

  def store(other : NArray(T)) : self
    unless same?(other)
      source = other.broadcast_to(@shape).elements
      {% if T == Bool %}
        mutable_elements.replace(source)
      {% else %}
        mutable_elements.move_from(source)
      {% end %}
    end
    self
  end

  def store(value : T | Number | Complex | Bool) : self
    fill(value)
  end

  def seq(start : Number = 0, step : Number = 1) : self
    size.times { |i| self[i] = self.class.convert(start + step * i) }
    self
  end

  def indgen(start : Number = 0, step : Number = 1) : self
    seq(start, step)
  end

  def logseq(start : Number = 0, step : Number = 1, base : Number = 10) : self
    size.times { |i| self[i] = self.class.convert(base ** (start + step * i)) }
    self
  end

  def rand(random : Random = Random.new) : self
    {% if T <= Int %}
      rand(T::MIN..T::MAX, random)
    {% else %}
      rand(0...1, random)
    {% end %}
  end

  def rand(range : Range, random : Random = Random.new) : self
    {% if T <= Float || T == Complex %}
      low = range.begin.to_f64
      high = range.end.to_f64
      raise ArgumentError.new("Invalid random range") if !low.finite? || !high.finite? || high < low
      width = high - low
      {% if T == Complex %}
        size.times { |i| self[i] = Complex.new(low + width * random.rand, low + width * random.rand) }
      {% else %}
        size.times { |i| self[i] = T.new(low + width * random.rand) }
      {% end %}
    {% elsif T <= Int %}
      size.times { |i| self[i] = T.new(random.rand(range)) }
    {% else %}
      size.times { |i| self[i] = random.rand(2) == 1 }
    {% end %}
    self
  end

  def rand(max : Number, random : Random = Random.new) : self
    rand(0...max, random)
  end

  def rand(min : Number, max : Number, random : Random = Random.new) : self
    rand(min...max, random)
  end

  def rand_norm(mean : Number = 0, stddev : Number = 1, random : Random = Random.new) : self
    raise ArgumentError.new("Standard deviation must be finite and nonnegative") unless stddev.to_f64.finite? && stddev >= 0
    i = 0
    while i < size
      radius = ::Math.sqrt(-2 * ::Math.log(1.0 - random.rand))
      angle = 2 * ::Math::PI * random.rand
      real = stddev * radius * ::Math.cos(angle)
      imag = stddev * radius * ::Math.sin(angle)
      {% if T == Complex %}
        self[i] = Complex.new(mean + real, imag)
        i += 1
      {% else %}
        self[i] = self.class.convert(mean + real)
        i += 1
        if i < size
          self[i] = self.class.convert(mean + imag)
          i += 1
        end
      {% end %}
    end
    self
  end

  def eye(k : Int32 = 0) : self
    raise ArgumentError.new("eye requires at least two dimensions") if ndim < 2
    fill({% if T == Bool %} false {% else %} T.zero {% end %})
    rows, cols = @shape[-2], @shape[-1]
    return self if empty? || k <= -rows || k >= cols
    row = k < 0 ? -k : 0
    col = k > 0 ? k : 0
    width = {rows - row, cols - col}.min
    value = {% if T == Bool %} true {% else %} T.new(1) {% end %}
    stride = rows * cols
    target = mutable_elements
    (size // stride).times do |matrix|
      offset = matrix * stride + row * cols + col
      width.times { |i| target[offset + i * (cols + 1)] = value }
    end
    self
  end

  def extract : T
    raise ArgumentError.new("Expected a scalar array") unless ndim == 0
    @buffer.unsafe_fetch(0)
  end

  def each(& : T ->) : Nil
    source = @buffer
    source.size.times { |index| yield source.unsafe_fetch(index) }
  end

  def map(& : T -> U) : NArray(U) forall U
    source = @buffer
    count = source.size
    NArray(U).build(@shape.dup, count) { |index| yield source.unsafe_fetch(index) }
  end

  # Built-in unary functions can visit physical offsets out of order.
  protected def map_unary(& : T -> U) : NArray(U) forall U
    {% if T <= Number::Primitive && U <= Number::Primitive && !T.union? && !U.union? %}
      if projection = @buffer.projection
        # For tiny views, setting up the strided traversal costs more than indexing.
        if projection.size >= 32
          if transposed = map_transposed(projection) { |value| yield value }
            return transposed
          end
          storage = NArray(U).build_storage(projection.size) do |output|
            projection.map_into(output) { |value| yield value }
          end
          return NArray(U).from_storage(@shape.dup, storage)
        end
      else
        return map_numeric { |value| yield value }
      end
    {% end %}
    map { |value| yield value }
  end

  protected def map_bulk_unary(& : Pointer(T), Pointer(T), Int32 ->) : NArray(T)
    if ndim == 2 && (projection = @buffer.projection)
      rows, columns = @shape
      if source = projection.transposed_matrix_data(rows, columns)
        data = NArray(T).build_storage(source.size) do |output|
          yield output, source.to_unsafe, source.size
        end
        return NArray(T).from_storage([columns, rows], data).transpose
      end
    end
    source = elements
    data = NArray(T).build_storage(source.size) do |output|
      yield output, source.to_unsafe, source.size
    end
    NArray(T).from_storage(@shape.dup, data)
  end

  private def map_transposed(projection, & : T -> U) : NArray(U)? forall U
    return unless ndim == 2
    rows, columns = @shape
    if data = projection.transposed_matrix_data(rows, columns)
      input = data.to_unsafe
      return NArray(U).build([columns, rows], data.size) { |i| yield input[i] }.transpose
    end
    nil
  end

  # Internal primitive operations keep the source buffer stable across the loop.
  protected def map_numeric(*, primitive_operand = true, transpose_result = false, & : T -> U) : NArray(U) forall U
    {% if T <= Number::Primitive && U <= Number::Primitive && !T.union? && !U.union? %}
      if primitive_operand
        if transpose_result && size >= 32 && (projection = @buffer.projection)
          if transposed = map_transposed(projection) { |value| yield value }
            return transposed
          end
        end
        source = elements
        count = source.size
        input = source.to_unsafe
        return NArray(U).build(@shape.dup, count) { |index| yield input[index] }
      end
    {% end %}
    map { |value| yield value }
  end

  def map_with_index(& : T, Int32 -> U) : NArray(U) forall U
    source = @buffer
    count = source.size
    NArray(U).build(@shape.dup, count) { |index| yield source.unsafe_fetch(index), index }
  end

  # Like Array#to_a, returns a flat array in iteration order.
  def to_a : ::Array(T)
    data
  end

  # Builds nested Crystal arrays of the requested type, such as Array(Array(Float64)).
  def to_a(type : ::Array(U).class) : ::Array(U) forall U
    unless nesting(type) == ndim
      raise ArgumentError.new("Requested nesting does not match the array rank")
    end
    nested_array(type, 0, 0)
  end

  private def nesting(type : ::Array(U).class) : Int32 forall U
    1 + nesting(U)
  end

  private def nesting(type : T.class) : Int32
    0
  end

  private def nested_array(type : ::Array(U).class, axis : Int32, offset : Int32) : ::Array(U) forall U
    length = @shape[axis]? || raise ArgumentError.new("Requested nesting exceeds the array rank")
    return [] of U if length == 0
    stride = Layout.size(@shape[(axis + 1)..])
    ::Array(U).new(length) { |i| nested_array(U, axis + 1, offset + i * stride) }
  end

  private def nested_array(type : T.class, axis : Int32, offset : Int32) : T
    raise ArgumentError.new("Requested nesting does not match the array rank") unless axis == ndim
    elements[offset]
  end
end
