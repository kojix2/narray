class NArray(T)
  # Decodes elements from a byte slice in the selected byte order. Supply a shape or read the values as a vector.
  #
  # ```
  # bytes = Bytes[1, 0, 2, 0]
  # NArray(UInt16).from_binary(bytes, [1, 2], format: IO::ByteFormat::LittleEndian).to_a # => [1_u16, 2_u16]
  # ```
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
          data = build_buffer(count) do |buffer|
            buffer.as(UInt8*).copy_from(bytes.to_unsafe, bytes.size) unless bytes.empty?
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

  # Decodes the raw bytes of a string. For printable numbers, use `.parse`.
  #
  # ```
  # NArray(UInt8).from_binary("\x01\x02").to_a # => [1_u8, 2_u8]
  # ```
  def self.from_binary(bytes : String, shape : ::Array(Int32)? = nil, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian)
    from_binary(bytes.to_slice, shape, format: format)
  end

  # Encodes elements in row-major order using the requested byte order. Boolean elements are encoded as one byte each.
  #
  # ```
  # a = NArray(UInt16)[258]
  # a.to_binary(format: IO::ByteFormat::BigEndian).to_a # => [1_u8, 2_u8]
  # ```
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

  # Decodes bytes into the receiver's existing shape. The byte count must match the number and type of elements.
  #
  # ```
  # a = NArray(UInt16).zeros(1, 2)
  # a.store_binary(Bytes[0, 3, 0, 4], format: IO::ByteFormat::BigEndian)
  # a.shape # => [1, 2]
  # a.to_a  # => [3_u16, 4_u16]
  # ```
  def store_binary(bytes : Bytes | String, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian) : self
    {% if T <= Number::Primitive && !T.union? %}
      if IO::ByteFormat::SystemEndian == format
        source = bytes.to_slice
        target = elements
        unless self.class.binary_element_count(source) == target.size
          raise ArgumentError.new("Binary size does not match the requested shape")
        end
        mutable_elements.to_unsafe.as(UInt8*).move_from(source.to_unsafe, source.size) unless source.empty?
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

  # Parses printable numbers with configurable value and row separators, like `.parse`.
  #
  # ```
  # NArray(Int32).from_string("1,2;3,4", delimiter: /,/).to_a(Array(Array(Int32))) # => [[1, 2], [3, 4]]
  # ```
  def self.from_string(source : String, *, delimiter : Regex = /\s+/, rows : Regex = /[;\n]+/)
    parse(source, delimiter: delimiter, rows: rows)
  end

  # Parses an array from text. By default whitespace separates values and semicolons or newlines separate rows.
  #
  # ```
  # NArray(Int32).parse("1 2; 3 4").to_a(Array(Array(Int32))) # => [[1, 2], [3, 4]]
  # ```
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

  # Reports the row-major layout convention used to index the array.
  #
  # ```
  # NArray(Int32).zeros(2, 3).row_major? # => true
  # ```
  def row_major? : Bool
    true
  end

  # Reports whether the array uses column-major order as its primary layout convention.
  #
  # ```
  # NArray(Int32).zeros(2, 3).column_major? # => false
  # ```
  def column_major? : Bool
    false
  end

  # Reports contiguous storage in the logical row-major representation, which a slice can materialize on demand.
  #
  # ```
  # NArray(Int32)[[1, 2], [3, 4]].contiguous? # => true
  # ```
  def contiguous? : Bool
    true
  end

  # Reports whether column-major and row-major traversal are equivalent for this shape.
  #
  # ```
  # NArray(Int32).zeros(3).fortran_contiguous?    # => true
  # NArray(Int32).zeros(2, 3).fortran_contiguous? # => false
  # ```
  def fortran_contiguous? : Bool
    @shape.count(&.>(1)) <= 1 || empty?
  end
end
