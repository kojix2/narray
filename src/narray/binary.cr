module Narray
  class Array(T)
    def self.from_binary(bytes : Bytes, shape : ::Array(Int32)? = nil, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian)
      width = sizeof(T)
      unless bytes.size % width == 0
        raise ArgumentError.new("Binary size is not divisible by element size")
      end
      count = bytes.size // width
      dimensions = shape ? shape.dup : [count]
      unless Layout.size(dimensions) == count
        raise ArgumentError.new("Binary size does not match the requested shape")
      end

      input = IO::Memory.new(bytes)
      data = ::Array(T).new(count) do
        {% if T == Bool %}
          input.read_byte.not_nil! != 0
        {% elsif T == Complex %}
          Complex.new(input.read_bytes(Float64, format), input.read_bytes(Float64, format))
        {% else %}
          input.read_bytes(T, format)
        {% end %}
      end
      from_storage(dimensions, data)
    end

    def self.from_binary(bytes : String, shape : ::Array(Int32)? = nil, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian)
      from_binary(bytes.to_slice, shape, format: format)
    end

    def to_binary(*, format : IO::ByteFormat = IO::ByteFormat::SystemEndian) : Bytes
      output = IO::Memory.new
      @data.each do |value|
        {% if T == Bool %}
          output.write_byte(value ? 1_u8 : 0_u8)
        {% elsif T == Complex %}
          output.write_bytes(value.real, format)
          output.write_bytes(value.imag, format)
        {% else %}
          output.write_bytes(value, format)
        {% end %}
      end
      output.to_slice
    end

    def store_binary(bytes : Bytes | String, *, format : IO::ByteFormat = IO::ByteFormat::SystemEndian) : self
      store(self.class.from_binary(bytes, @shape, format: format))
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
end
