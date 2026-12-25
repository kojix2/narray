class NArray(T)
  def self.from_binary(bytes : Bytes, shape : ::Array(Int32)? = nil, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian)
    count = binary_element_count(bytes)
    dimensions = shape ? shape.dup : [count]
    unless Layout.size(dimensions) == count
      raise ArgumentError.new("Binary size does not match the requested shape")
    end

    {% if T == Bool %}
      build(dimensions, count) { |index| bytes.unsafe_fetch(index) != 0 }
    {% else %}
      {% if T <= Number::Primitive && !T.union? %}
        if IO::ByteFormat::SystemEndian == format
          # A byte slice can start at an address that is unaligned for T.
          data = ::Array(T).build(count) do |buffer|
            buffer.as(UInt8*).copy_from(bytes.to_unsafe, bytes.size) unless bytes.empty?
            count
          end
          return from_storage(dimensions, data)
        end
      {% end %}

      input = IO::Memory.new(bytes)
      build(dimensions, count) do
        {% if T == Complex %}
          Complex.new(input.read_bytes(Float64, format), input.read_bytes(Float64, format))
        {% else %}
          input.read_bytes(T, format)
        {% end %}
      end
    {% end %}
  end

  def self.from_binary(bytes : String, shape : ::Array(Int32)? = nil, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian)
    from_binary(bytes.to_slice, shape, format: format)
  end

  def to_binary(*, format : IO::ByteFormat = IO::ByteFormat::SystemEndian) : Bytes
    {% if T == Bool %}
      native_binary_bytes
    {% else %}
      {% if T <= Number::Primitive && !T.union? %}
        return native_binary_bytes if IO::ByteFormat::SystemEndian == format
      {% end %}

      output = IO::Memory.new
      elements.each do |value|
        {% if T == Complex %}
          output.write_bytes(value.real, format)
          output.write_bytes(value.imag, format)
        {% else %}
          output.write_bytes(value, format)
        {% end %}
      end
      output.to_slice
    {% end %}
  end

  def store_binary(bytes : Bytes | String, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian) : self
    {% if T <= Number::Primitive && !T.union? %}
      if IO::ByteFormat::SystemEndian == format
        source = bytes.to_slice
        target = elements
        unless self.class.binary_element_count(source) == target.size
          raise ArgumentError.new("Binary size does not match the requested shape")
        end
        target.to_unsafe.as(UInt8*).move_from(source.to_unsafe, source.size) unless source.empty?
        return self
      end
    {% end %}

    store(self.class.from_binary(bytes, @shape, format: format))
  end

  protected def self.binary_element_count(bytes : Bytes) : Int32
    width = sizeof(T)
    unless bytes.size % width == 0
      raise ArgumentError.new("Binary size is not divisible by element size")
    end
    bytes.size // width
  end

  private def native_binary_bytes : Bytes
    source = elements
    length = {% if T == Bool %} source.size {% else %} (source.size.to_i64 * sizeof(T)).to_i32 {% end %}
    return Bytes.empty if length == 0

    # The byte buffer holds no references. Fill every byte before exposing it.
    output = GC.malloc_atomic(length).as(UInt8*)
    {% if T == Bool %}
      length.times { |index| output[index] = source.unsafe_fetch(index) ? 1_u8 : 0_u8 }
    {% else %}
      output.copy_from(source.to_unsafe.as(UInt8*), length)
    {% end %}
    output.to_slice(length)
  end

  def self.from_string(source : String, *, delimiter : Regex = /\s+/, rows : Regex = /[;\n]+/)
    parse(source, delimiter: delimiter, rows: rows)
  end

  def self.parse(source : String, *, delimiter : Regex = /\s+/, rows : Regex = /[;\n]+/)
    values = source.strip.split(rows, remove_empty: true).map do |row|
      row.strip.split(delimiter, remove_empty: true).map { |item| parse_element(item) }
    end
    values.size > 1 ? cast(values) : cast(values.first? || [] of T)
  end

  private def self.parse_element(item : String) : T
    {% if T == Bool %}
      case item.downcase
      when "true", "1"  then true
      when "false", "0" then false
      else                   raise ArgumentError.new("Invalid boolean: #{item}")
      end
    {% else %}
      T.new(item)
    {% end %}
  end

  def row_major? : Bool
    true
  end

  def column_major? : Bool
    false
  end

  def contiguous? : Bool
    true
  end

  def fortran_contiguous? : Bool
    @shape.count(&.>(1)) <= 1 || empty?
  end
end
