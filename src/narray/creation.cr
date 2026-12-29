require "complex"

class NArray(T)
  include Enumerable(T)

  # Creates a zero-dimensional array with one zero element.
  #
  # ```
  # a = NArray(Int32).new
  # a.shape   # => [] of Int32
  # a.extract # => 0
  # ```
  def self.new
    zeros([] of Int32)
  end

  # Creates a zero-filled array with the given dimensions.
  #
  # ```
  # NArray(Int32).new(2, 3).shape # => [2, 3]
  # ```
  def self.new(*shape : Int32)
    zeros(shape.to_a)
  end

  # Creates a zero-filled array from an array of dimensions.
  #
  # ```
  # NArray(Int32).new([2, 2]).to_a # => [0, 0, 0, 0]
  # ```
  def self.new(shape : ::Array(Int32))
    zeros(shape)
  end

  # Creates an empty one-dimensional array.
  #
  # ```
  # NArray(Int32)[].shape # => [0]
  # ```
  def self.[] : NArray(T)
    from_storage([0], [] of T)
  end

  # Creates a zero-filled array of type `T` with the shape of *other*.
  #
  # ```
  # input = NArray(Int32)[[1, 2], [3, 4]]
  # result = NArray(Float64).new_like(input)
  # result.shape # => [2, 2]
  # result.to_a  # => [0.0, 0.0, 0.0, 0.0]
  # ```
  def self.new_like(other : NArray)
    zeros(other.dimensions)
  end

  # Fills a shape with zeros, or with `false` for boolean arrays.
  #
  # ```
  # NArray(Bool).zeros([2, 2]).to_a # => [false, false, false, false]
  # ```
  def self.zeros(shape : ::Array(Int32))
    full(shape, {% if T == Bool %} false {% else %} T.zero {% end %})
  end

  # Fills a shape with ones, or with `true` for boolean arrays.
  #
  # ```
  # NArray(Bool).ones([1, 3]).to_a # => [true, true, true]
  # ```
  def self.ones(shape : ::Array(Int32))
    full(shape, {% if T == Bool %} true {% else %} T.new(1) {% end %})
  end

  {% for method in %w[zeros ones] %}
    {% value = method == "zeros" ? 0 : 1 %}
    # Creates a zero-dimensional array filled as described by `.{{ method.id }}(shape)`.
    #
    # ```crystal
    # NArray(Int32).{{ method.id }}.extract # => {{ value }}
    # ```
    def self.{{ method.id }}
      {{ method.id }}([] of Int32)
    end

    # Creates an array of the given dimensions filled as described by `.{{ method.id }}(shape)`.
    #
    # ```crystal
    # NArray(Int32).{{ method.id }}(1, 2).to_a # => [{{ value }}, {{ value }}]
    # ```
    def self.{{ method.id }}(*shape : Int32)
      {{ method.id }}(shape.to_a)
    end
  {% end %}

  # Creates an array with every element set to *value*.
  #
  # ```
  # NArray(Int32).full([2, 2], 7).to_a # => [7, 7, 7, 7]
  # ```
  def self.full(shape : ::Array(Int32), value : T)
    dimensions = shape.dup
    count = Layout.size(dimensions)
    {% if T == Bool %}
      from_storage(dimensions, PackedBits.new(count, value))
    {% else %}
      if arena = storage_arena
        buffer = build_buffer(count, arena: arena) { |output| output.to_slice(count).fill(value) }
        return from_storage(dimensions, buffer)
      end
      from_storage(dimensions, ::Array(T).new(count, value))
    {% end %}
  end

  # Creates a matrix of zeros with ones on diagonal *k*. Positive offsets select diagonals above the main diagonal.
  #
  # ```
  # NArray(Int32).eye(2, 3, 1).to_a(Array(Array(Int32))) # => [[0, 1, 0], [0, 0, 1]]
  # ```
  def self.eye(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    zeros(rows, cols).eye(k)
  end

  # Creates equally spaced values in the half-open interval from *start* to *stop*.
  #
  # ```
  # NArray(Int32).arange(1, 8, 3).to_a  # => [1, 4, 7]
  # NArray(Int32).arange(5, 0, -2).to_a # => [5, 3, 1]
  # ```
  def self.arange(start : Number, stop : Number, step : Number = 1) : NArray(T)
    raise ArgumentError.new("Step cannot be zero") if step.zero?
    count = {0, ((stop - start) / step).ceil.to_i}.max
    values = ::Array(T).new(count) { |i| T.new(start + i * step) }
    from_storage([count], values)
  end

  # Creates *num* equally spaced values from *start* to *stop*, including both ends.
  # If *num* is 1, the result contains *start*.
  #
  # ```
  # NArray(Float64).linspace(0, 1, 5).to_a         # => [0.0, 0.25, 0.5, 0.75, 1.0]
  # NArray(Float64).linspace(5_u32, 1_u32, 3).to_a # => [5.0, 3.0, 1.0]
  # ```
  def self.linspace(start : Number, stop : Number, num : Int32 = 50) : NArray(T)
    values = ::Array(T).new(num)
    values << T.new(start) if num > 0
    if num > 2
      span = begin
        stop - start
      rescue OverflowError
        stop.to_f64 - start.to_f64
      end
      # Opposite finite endpoints can have an infinite difference.
      weighted = span.is_a?(Float) && span.infinite? && start.to_f64.finite? && stop.to_f64.finite?
      (1...(num - 1)).each do |i|
        fraction = i / (num - 1).to_f
        value = weighted ? start * (1.0 - fraction) + stop * fraction : start + span * fraction
        values << T.new(value)
      end
    end
    values << T.new(stop) if num > 1
    from_storage([num], values)
  end

  # Raises *base* to *num* equally spaced exponents from *start* through *stop*.
  #
  # ```
  # NArray(Float64).logspace(0, 3, 4, base: 2).to_a # => [1.0, 2.0, 4.0, 8.0]
  # ```
  def self.logspace(start, stop, num : Int32 = 50, base : Number = 10)
    NArray(Float64).linspace(start, stop, num).map { |x| T.new(base ** x) }
  end

  # Builds an array from a rectangular nested array or a range, converting each element to `T`.
  #
  # ```
  # NArray(Int32)[[1, 2], [3, 4]].shape # => [2, 2]
  # NArray(Int32)[2..4].to_a            # => [2, 3, 4]
  # ```
  def self.[](source : ::Array | Range)
    cast(source)
  end

  # Builds an array from positional elements, converting them to `T`.
  #
  # ```
  # NArray(Float64)[1, 2, 3].to_a # => [1.0, 2.0, 3.0]
  # ```
  def self.[](*elements)
    cast(elements.to_a)
  end

  # Infers a shape from a rectangular Crystal array and converts its elements to `T`.
  #
  # ```
  # a = NArray(Float64).cast([[1, 2], [3, 4]])
  # a.shape # => [2, 2]
  # a.to_a  # => [1.0, 2.0, 3.0, 4.0]
  # ```
  def self.cast(source : ::Array)
    values = [] of T
    from_storage(collect_elements(source, values), values)
  end

  # Converts a finite range to a one-dimensional array.
  #
  # ```
  # NArray(Int32).cast(2...5).to_a # => [2, 3, 4]
  # ```
  def self.cast(source : Range)
    cast(source.to_a)
  end

  # Converts the elements of *source* to `T` and keeps its shape.
  #
  # ```
  # a = NArray(Float64).cast(NArray(Int32)[1, 2])
  # a.to_a # => [1.0, 2.0]
  # ```
  def self.cast(source : NArray)
    source.cast_to(T)
  end

  # Wraps a scalar as a zero-dimensional array of type `T`.
  #
  # ```
  # scalar = NArray(Float64).cast(3)
  # scalar.shape   # => [] of Int32
  # scalar.extract # => 3.0
  # ```
  def self.cast(value)
    from_storage([] of Int32, [convert(value)])
  end

  # Returns *source* directly if it has an axis. A zero-dimensional array gains an axis of length one.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # NArray(Int32).asarray(a).same?(a) # => true
  # scalar = NArray(Int32).cast(3)
  # NArray(Int32).asarray(scalar).shape # => [1]
  # ```
  def self.asarray(source : NArray(T)) : NArray(T)
    source.ndim == 0 ? source.expand_dims(0) : source
  end

  # Converts *source* to `NArray(T)` with at least one dimension.
  #
  # ```
  # NArray(Int32).asarray(3).shape # => [1]
  # NArray(Int32).asarray(3).to_a  # => [3]
  # ```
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

  # Returns an array with the same shape and elements converted to *type*.
  #
  # ```
  # a = NArray(Int32)[[1, 2]]
  # a.cast_to(Float64).to_a # => [1.0, 2.0]
  # ```
  def cast_to(type : U.class) : NArray(U) forall U
    map_numeric(transpose_result: {{ U == Float32 || U == Float64 }}) { |value| NArray(U).convert(value) }
  end

  # Converts the elements to `Int32`.
  #
  # ```
  # NArray(Float64)[1.8, -2.7].to_i.to_a # => [1, -2]
  # ```
  def to_i
    cast_to(Int32)
  end

  # Converts the elements to `Float64`.
  #
  # ```
  # NArray(Int32)[2, -1].to_f.to_a # => [2.0, -1.0]
  # ```
  def to_f
    cast_to(Float64)
  end

  # Converts the elements to `Complex`.
  #
  # ```
  # NArray(Float64)[2.0].to_c[0] # => Complex.new(2.0, 0.0)
  # ```
  def to_c
    cast_to(Complex)
  end

  # Returns the logical element count multiplied by the size of the element type in bytes. Storage overhead is excluded.
  #
  # ```
  # NArray(Float64).zeros(2, 3).size_bytes # => 48
  # ```
  def size_bytes
    size.to_i64 * sizeof(T)
  end

  # Returns the logical size of the elements in bytes, like `#size_bytes`.
  #
  # ```
  # NArray(Int32).zeros(3).byte_size # => 12
  # ```
  def byte_size
    size_bytes
  end

  # Returns the number of axes, like `#ndim`.
  #
  # ```
  # NArray(Int32).zeros(2, 3).rank # => 2
  # ```
  def rank
    ndim
  end

  # Returns the total number of elements across all axes, like `#size`.
  #
  # ```
  # NArray(Int32).zeros(2, 3).length # => 6
  # ```
  def length
    size
  end

  # Returns the total number of elements, like `#size`.
  #
  # ```
  # NArray(Int32).zeros(2, 3, 4).total # => 24
  # ```
  def total
    size
  end

  # Returns whether the array contains no elements. A zero-dimensional scalar array contains one element.
  #
  # ```
  # NArray(Int32).zeros(2, 0).empty? # => true
  # NArray(Int32).cast(0).empty?     # => false
  # ```
  def empty?
    size == 0
  end

  # Copies the shape and element storage. Objects referenced by elements are shared.
  # A copy of an arena-backed array can outlive its arena.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # b = a.copy
  # b[0] = 9
  # a.to_a # => [1, 2]
  # b.to_a # => [9, 2]
  # ```
  def copy : NArray(T)
    copy = {% if T == Bool %}
             @buffer.copy_data.as(PackedBits)
           {% else %}
             @buffer.copy_data.as(Slice(T))
           {% end %}
    NArray(T).from_storage(@shape.dup, copy)
  end

  # Returns an array with separate shape metadata and shared element storage.
  # Element updates through either array are visible to the other.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # b = a.view
  # b[0] = 9
  # a.to_a # => [9, 2]
  # ```
  def view : NArray(T)
    NArray(T).from_storage(@shape.dup, @buffer)
  end

  # Duplicates the array with independent element storage, like `#copy`.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # b = a.dup
  # b[0] = 9
  # a[0] # => 1
  # ```
  def dup : NArray(T)
    copy
  end

  # Creates a zero-filled array with the receiver's shape and element type, like `#new_zeros`.
  #
  # ```
  # NArray(Float64)[1, 2].new_narray.to_a # => [0.0, 0.0]
  # ```
  def new_narray
    self.class.zeros(@shape)
  end

  # Creates a zero-filled array with the receiver's shape and element type.
  #
  # ```
  # NArray(Int32)[[1, 2]].new_zeros.to_a # => [0, 0]
  # ```
  def new_zeros
    self.class.zeros(@shape)
  end

  # Creates a one-filled array with the receiver's shape and element type.
  #
  # ```
  # NArray(Int32)[[2, 3]].new_ones.to_a # => [1, 1]
  # ```
  def new_ones
    self.class.ones(@shape)
  end

  # Creates an array of the same shape filled with *value* converted to `T`.
  #
  # ```
  # NArray(Float64)[1, 2].new_fill(4).to_a # => [4.0, 4.0]
  # ```
  def new_fill(value : T | Number | Complex | Bool)
    self.class.full(@shape, self.class.convert(value))
  end

  # Replaces every element with *value* converted to `T` and returns the receiver.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # a.fill(8)
  # a.to_a # => [8, 8]
  # ```
  def fill(value : T | Number | Complex | Bool) : self
    converted = self.class.convert(value)
    mutable_elements.fill(converted)
    self
  end

  # Copies *other* into the receiver, broadcasting to the receiver's shape where necessary.
  #
  # ```
  # a = NArray(Int32).zeros(2, 3)
  # a.store(NArray(Int32)[1, 2, 3])
  # a.to_a # => [1, 2, 3, 1, 2, 3]
  # ```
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

  # Stores the same scalar in each element, like `#fill`.
  #
  # ```
  # NArray(Float64).zeros(3).store(4).to_a # => [4.0, 4.0, 4.0]
  # ```
  def store(value : T | Number | Complex | Bool) : self
    fill(value)
  end

  # Fills the array in row-major order with an arithmetic sequence starting at *start*.
  #
  # ```
  # NArray(Int32).zeros(2, 2).seq(2, 3).to_a # => [2, 5, 8, 11]
  # ```
  def seq(start : Number = 0, step : Number = 1) : self
    size.times { |i| self[i] = self.class.convert(start + step * i) }
    self
  end

  # Fills the array with an arithmetic sequence, like `#seq`.
  #
  # ```
  # NArray(Int32).zeros(4).indgen(5, -1).to_a # => [5, 4, 3, 2]
  # ```
  def indgen(start : Number = 0, step : Number = 1) : self
    seq(start, step)
  end

  # Fills the array with successive powers of *base*, starting with exponent *start*.
  #
  # ```
  # NArray(Float64).zeros(4).logseq(1, 2, 2).to_a # => [2.0, 8.0, 32.0, 128.0]
  # ```
  def logseq(start : Number = 0, step : Number = 1, base : Number = 10) : self
    size.times { |i| self[i] = self.class.convert(base ** (start + step * i)) }
    self
  end

  # Fills the array with uniform random values. Floats are sampled from `0...1`, and integers from the full range of `T`.
  #
  # ```
  # a = NArray(Float64).zeros(3).rand(Random.new(7))
  # a.to_a.all? { |value| 0.0 <= value < 1.0 } # => true
  # ```
  def rand(random : Random = Random.new) : self
    {% if T <= Int %}
      rand(T::MIN..T::MAX, random)
    {% else %}
      rand(0...1, random)
    {% end %}
  end

  # Fills the array with uniform random values in *range*. Integer arrays honor the range's endpoint convention.
  #
  # ```
  # a = NArray(Int32).zeros(4).rand(3..5, Random.new(7))
  # a.to_a.all? { |value| (3..5).includes?(value) } # => true
  # ```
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

  # Fills the array with random values from zero up to *max*, with the upper bound excluded.
  #
  # ```
  # a = NArray(Int32).zeros(4).rand(5, Random.new(7))
  # a.to_a.all? { |value| 0 <= value < 5 } # => true
  # ```
  def rand(max : Number, random : Random = Random.new) : self
    rand(0...max, random)
  end

  # Fills the array with random values from *min* up to *max*, with the upper bound excluded.
  #
  # ```
  # a = NArray(Int32).zeros(4).rand(3, 7, Random.new(7))
  # a.to_a.all? { |value| 3 <= value < 7 } # => true
  # ```
  def rand(min : Number, max : Number, random : Random = Random.new) : self
    rand(min...max, random)
  end

  # Fills the array with normal samples of the given mean and standard deviation. A zero standard deviation gives the mean.
  #
  # ```
  # a = NArray(Float64).zeros(3).rand_norm(mean: 2, stddev: 0)
  # a.to_a # => [2.0, 2.0, 2.0]
  # ```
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

  # Replaces the last two axes of each matrix with zeros and writes ones on diagonal *k*.
  #
  # ```
  # a = NArray(Int32).full([2, 2], 9)
  # a.eye(-1)
  # a.to_a # => [0, 0, 1, 0]
  # ```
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

  # Returns the single element of a zero-dimensional array. An array with any axes raises `ArgumentError`.
  #
  # ```
  # NArray(Int32).cast(7).extract # => 7
  # ```
  def extract : T
    raise ArgumentError.new("Expected a scalar array") unless ndim == 0
    @buffer.unsafe_fetch(0)
  end

  # Yields each element in row-major order.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # values = [] of Int32
  # a.each { |value| values << value }
  # values # => [1, 2, 3, 4]
  # ```
  def each(& : T ->) : Nil
    source = @buffer
    source.size.times { |index| yield source.unsafe_fetch(index) }
  end

  # Applies the block to each element and returns an array with the same shape and the block's result type.
  #
  # ```
  # a = NArray(Int32).new([1, 2], [1, 2])
  # mapped = a.map { |x| x.to_f64 / 2 }
  # mapped.shape # => [1, 2]
  # mapped.to_a  # => [0.5, 1.0]
  # ```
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
          storage = NArray(U).build_buffer(projection.size) do |output|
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

  # Maps elements together with their flat, zero-based index and preserves the shape.
  #
  # ```
  # a = NArray(Int32)[[10, 10], [10, 10]]
  # a.map_with_index { |value, index| value + index }.to_a # => [10, 11, 12, 13]
  # ```
  def map_with_index(& : T, Int32 -> U) : NArray(U) forall U
    source = @buffer
    count = source.size
    NArray(U).build(@shape.dup, count) { |index| yield source.unsafe_fetch(index), index }
  end

  # Like Array#to_a, returns a flat array in iteration order.
  #
  # ```
  # NArray(Int32)[[1, 2], [3, 4]].to_a # => [1, 2, 3, 4]
  # ```
  def to_a : ::Array(T)
    data
  end

  # Builds nested Crystal arrays of the requested type, such as Array(Array(Float64)).
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.to_a(Array(Array(Int32))) # => [[1, 2], [3, 4]]
  # ```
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
