require "complex"

module Narray
  class Array(T)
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

    def self.[] : Array(T)
      from_storage([0], [] of T)
    end

    def self.new_like(other : Array)
      zeros(other.dimensions)
    end

    def self.zeros(shape : ::Array(Int32))
      full(shape, {% if T == Bool %} false {% else %} T.zero {% end %})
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
      from_storage(dimensions, ::Array(T).new(Layout.size(dimensions), value))
    end

    def self.eye(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
      zeros(rows, cols).eye(k)
    end

    def self.linspace(start, stop, num : Int32 = 50)
      Narray.linspace(start, stop, num, T)
    end

    def self.logspace(start, stop, num : Int32 = 50, base : Number = 10)
      Narray.linspace(start, stop, num).map { |x| T.new(base ** x) }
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

    def self.cast(source : Array)
      source.cast_to(T)
    end

    def self.cast(value)
      from_storage([] of Int32, [convert(value)])
    end

    def self.asarray(source : Array(T)) : Array(T)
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

    def cast_to(type : U.class) : Array(U) forall U
      map { |value| Array(U).convert(value) }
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
      @data.empty?
    end

    def copy : Array(T)
      Array(T).from_storage(@shape.dup, @data.dup)
    end

    # Shares the contiguous storage with this array.
    def view : Array(T)
      Array(T).from_storage(@shape.dup, @data)
    end

    def dup : Array(T)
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
      @data.fill(self.class.convert(value))
      self
    end

    def store(other : Array(T)) : self
      @data.replace(other.broadcast_to(@shape).elements) unless same?(other)
      self
    end

    def store(value : T | Number | Complex | Bool) : self
      fill(value)
    end

    def seq(start : Number = 0, step : Number = 1) : self
      size.times { |i| @data[i] = self.class.convert(start + step * i) }
      self
    end

    def indgen(start : Number = 0, step : Number = 1) : self
      seq(start, step)
    end

    def logseq(start : Number = 0, step : Number = 1, base : Number = 10) : self
      size.times { |i| @data[i] = self.class.convert(base ** (start + step * i)) }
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
          size.times { |i| @data[i] = Complex.new(low + width * random.rand, low + width * random.rand) }
        {% else %}
          size.times { |i| @data[i] = T.new(low + width * random.rand) }
        {% end %}
      {% elsif T <= Int %}
        size.times { |i| @data[i] = T.new(random.rand(range)) }
      {% else %}
        size.times { |i| @data[i] = random.rand(2) == 1 }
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
          @data[i] = Complex.new(mean + real, imag)
          i += 1
        {% else %}
          @data[i] = self.class.convert(mean + real)
          i += 1
          if i < size
            @data[i] = self.class.convert(mean + imag)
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
      (size // stride).times do |matrix|
        offset = matrix * stride + row * cols + col
        width.times { |i| @data[offset + i * (cols + 1)] = value }
      end
      self
    end

    def extract : T
      raise ArgumentError.new("Expected a scalar array") unless ndim == 0
      @data.first
    end

    def each(& : T ->) : Nil
      @data.each { |value| yield value }
    end

    def map(& : T -> U) : Array(U) forall U
      Array(U).from_storage(@shape.dup, @data.map { |value| yield value })
    end

    def map_with_index(& : T, Int32 -> U) : Array(U) forall U
      Array(U).from_storage(@shape.dup, @data.map_with_index { |value, i| yield value, i })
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
      @data[offset]
    end
  end

  alias SFloat = Array(Float32)
  alias DFloat = Array(Float64)
  alias DComplex = Array(Complex)
  alias Bit = Array(Bool)

  def self.eye(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    DFloat.eye(rows, cols, k)
  end

  def self.logspace(start, stop, num : Int32 = 50, base : Number = 10)
    DFloat.logspace(start, stop, num, base)
  end

  def self.[]
    DFloat[]
  end

  def self.[](source : ::Array | Range)
    asarray(source)
  end

  def self.[](*elements)
    asarray(elements.to_a)
  end

  def self.cast(source : Array)
    source
  end

  def self.cast(source : ::Array | Range)
    asarray(source)
  end

  def self.cast(value : T) forall T
    Array(T).cast(value)
  end

  def self.new_like(other : Array)
    other.new_zeros
  end

  def self.zeros(*shape : Int32)
    DFloat.zeros(shape.to_a)
  end

  def self.ones(*shape : Int32)
    DFloat.ones(shape.to_a)
  end

  def self.asarray(source : Array)
    source.ndim == 0 ? source.expand_dims(0) : source
  end

  def self.asarray(source : ::Array(T) | Range(T, T)) forall T
    array_type(T).cast(source)
  end

  def self.asarray(value : T) forall T
    Array(T).asarray(value)
  end

  private def self.array_type(type : ::Array(T).class) forall T
    array_type(T)
  end

  private def self.array_type(type : T.class) forall T
    {% if T.union? && T <= Number %}
      {% types = T.union_types %}
      {% if types.includes?(Float64) %}
        DFloat
      {% elsif types.includes?(Float32) %}
        SFloat
      {% elsif T <= UInt %}
        Array(UInt128)
      {% else %}
        Array(Int128)
      {% end %}
    {% else %}
      Array(T)
    {% end %}
  end
end
