# NArray: A multi-dimensional numerical array library for Crystal
#
# NArray is a library for scientific computing with Crystal, inspired by NumPy and Numo::NArray.
# It provides support for multi-dimensional arrays and various mathematical operations.
#
# ## Features
#
# * Support for multi-dimensional arrays (N-dimensional arrays)
# * Various array creation functions (zeros, ones, arange, linspace, etc.)
# * Array manipulation functions (reshape, transpose, concatenate, etc.)
# * Mathematical operations (basic arithmetic operations, element-wise functions)
# * Broadcasting support for operations between arrays of different shapes
# * Linear algebra functions (matrix multiplication, determinant, inverse, eigenvalues, SVD)
# * Statistical functions (mean, variance, standard deviation, etc.)
class NArray(T)
  VERSION = "0.1.0"

  private enum Storage
    Internal
  end

  # Returns a copy of the dimensions, such as [2, 3] for a 2x3 array.
  def shape : ::Array(Int32)
    @shape.dup
  end

  # Returns a flat, shallow copy of the elements in row-major order (C-style).
  # Use `[]=` or `at_set` to change elements of this array.
  def data : ::Array(T)
    {% if T == Bool %}
      elements.to_a
    {% else %}
      elements.dup
    {% end %}
  end

  protected def dimensions : ::Array(Int32)
    @shape
  end

  @[AlwaysInline]
  protected def elements
    {% if T == Bool %}
      @data.as(PackedBits)
    {% else %}
      @data.as(::Array(T))
    {% end %}
  end

  # Creates a new NArray with the given shape and data.
  #
  # Copies both input arrays. The data array must have the same number of
  # elements as the product of the shape dimensions.
  # Elements are stored in row-major order (C-style).
  #
  # ```
  # arr = NArray(Int32).new([2, 2], [1, 2, 3, 4])
  # arr.shape # => [2, 2]
  # arr.data  # => [1, 2, 3, 4]
  # ```
  #
  # Raises `ArgumentError` if the data size does not match the shape.
  def initialize(shape : ::Array(Int32), data : ::Array(T))
    storage = {% if T == Bool %}
                PackedBits.build(data.size) { |index| data.unsafe_fetch(index) }
              {% else %}
                data.dup
              {% end %}
    initialize(shape.dup, storage, Storage::Internal)
  end

  # Takes an internal shape and element buffer. Views can share the element buffer.
  protected def self.from_storage(shape : ::Array(Int32), data : ::Array(T)) : NArray(T)
    {% if T == Bool %}
      build(shape, data.size) { |index| data.unsafe_fetch(index) }
    {% else %}
      new(shape, data, Storage::Internal)
    {% end %}
  end

  protected def self.from_storage(shape : ::Array(Int32), data : PackedBits) : NArray(T)
    {% if T == Bool %}
      new(shape, data, Storage::Internal)
    {% else %}
      {% raise "Packed bits require a Bool array" %}
    {% end %}
  end

  protected def self.build(shape : ::Array(Int32), count : Int32, & : Int32 -> T) : NArray(T)
    {% if T == Bool %}
      from_storage(shape, PackedBits.build(count) { |index| yield index })
    {% else %}
      from_storage(shape, ::Array(T).new(count) { |index| yield index })
    {% end %}
  end

  private def initialize(@shape : ::Array(Int32), @data : ::Array(T) | PackedBits, _storage : Storage)
    expected_size = Layout.size(@shape)
    if @data.size != expected_size
      raise ArgumentError.new("Data size (#{@data.size}) does not match shape #{@shape} (expected #{expected_size})")
    end
  end

  # Returns the number of dimensions of the array.
  #
  # ```
  # arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # arr.ndim # => 2
  # ```
  def ndim : Int32
    @shape.size
  end

  # Returns the total number of elements in the array.
  #
  # ```
  # arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # arr.size # => 6
  # ```
  def size : Int32
    elements.size
  end

  # Returns the element at the given indices.
  #
  # ```
  # arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # arr.at([0, 0]) # => 1
  # arr.at([0, 1]) # => 2
  # arr.at([1, 2]) # => 6
  # ```
  #
  # Raises `IndexError` if the number of indices does not match the number of dimensions.
  # Raises `IndexError` if any index is out of bounds.
  def at(indices : ::Array(Int32)) : T
    elements[coordinate_offset(indices)]
  end

  # Convenience method for accessing elements with variadic indices.
  #
  # ```
  # arr = NArray.new([2, 3, 4], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24])
  # arr.at(0, 1, 2) # => 7
  # ```
  #
  # Raises `IndexError` if the number of indices does not match the number of dimensions.
  # Raises `IndexError` if any index is out of bounds.
  def at(*indices : Int32) : T
    elements[coordinate_offset(indices)]
  end

  # Gathers broadcasted coordinate arrays, one for each axis.
  def at(*indices : NArray(Int32)) : NArray(T)
    unless indices.size == ndim
      raise IndexError.new("Wrong number of indices (#{indices.size} for #{ndim})")
    end

    offsets = NArray(Int32).cast(0)
    indices.each_with_index do |coordinate, axis|
      length = @shape[axis]
      offsets = offsets.zip_map(coordinate) do |offset, index|
        offset * length + normalize_index(index, length)
      end
    end
    self[offsets]
  end

  # Sets the element at the given indices.
  #
  # ```
  # arr = NArray(Int32).zeros([2, 3])
  # arr.at_set([0, 0], 1)
  # arr.at_set([0, 1], 2)
  # arr.at_set([1, 2], 3)
  # arr.data # => [1, 2, 0, 0, 0, 3]
  # ```
  #
  # Raises `IndexError` if the number of indices does not match the number of dimensions.
  # Raises `IndexError` if any index is out of bounds.
  def at_set(indices : ::Array(Int32), value : T) : self
    elements[coordinate_offset(indices)] = value
    self
  end

  # Convenience method for setting elements with variadic indices.
  #
  # ```
  # arr = NArray(Int32).zeros([2, 3])
  # arr.at_set(0, 0, 1)
  # arr.at_set(0, 1, 2)
  # arr.at_set(1, 2, 3)
  # arr.data # => [1, 2, 0, 0, 0, 3]
  # ```
  #
  # Raises `IndexError` if the number of indices does not match the number of dimensions.
  # Raises `IndexError` if any index is out of bounds.
  def at_set(arg, *remaining) : self
    args = {arg, *remaining}
    if args.size < 2
      raise ArgumentError.new("Wrong number of arguments (#{args.size} for at least 2)")
    else
      elements[coordinate_offset(args[0...-1])] = self.class.convert(args.last)
      self
    end
  end

  # Returns the element at the given indices.
  #
  # ```
  # arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
  # arr[[0, 0]] # => 1
  # arr[[0, 1]] # => 2
  # arr[[1, 2]] # => 6
  # ```
  #
  # Raises `IndexError` if the number of indices does not match the number of dimensions.
  # Raises `IndexError` if any index is out of bounds.
  def [](indices : ::Array(Int32)) : T
    at(indices)
  end

  # Sets the element at the given indices.
  #
  # ```
  # arr = NArray(Int32).zeros([2, 3])
  # arr[[0, 0]] = 1
  # arr[[0, 1]] = 2
  # arr[[1, 2]] = 3
  # arr.data # => [1, 2, 0, 0, 0, 3]
  # ```
  #
  # Raises `IndexError` if the number of indices does not match the number of dimensions.
  # Raises `IndexError` if any index is out of bounds.
  def []=(indices : ::Array(Int32), value : T)
    at_set(indices, value)
  end

  alias SliceIndex = Int32 | Range(Int32?, Int32?) | Range(Int32, Int32) |
                     Range(Nil, Int32) | Range(Int32, Nil) | Range(Nil, Nil) |
                     ::Array(Int32) | Bool

  # A single integer addresses the flat row-major data.
  def [](index : Int32) : T
    elements[index]
  end

  def [](*indices : Int32) : T
    at(*indices)
  end

  # Bracket slicing drops integer-indexed dimensions.
  def [](*indices : SliceIndex) : NArray(T)
    if indices.size == 1
      return NArray(T).from_storage([size], elements).select_slice(indices, false)
    end
    select_slice(indices, false)
  end

  def [](indices : NArray(Int32)) : NArray(T)
    NArray(T).from_storage(indices.dimensions.dup, indices.elements.map { |index| elements[index] })
  end

  def [] : NArray(T)
    view
  end

  def [](mask : NArray(Bool)) : NArray(T)
    self.mask(mask)
  end

  def []=(index : Int32, value : T | Number | Complex | Bool)
    elements[index] = self.class.convert(value)
  end

  def []=(indices : NArray(Int32), value : T | NArray(T))
    offsets = indices.elements.map { |index| normalize_index(index, size) }
    if value.is_a?(NArray(T))
      values = value.broadcast_to(indices.dimensions).elements
      values = values.dup if values.same?(elements)
      offsets.each_with_index { |offset, i| elements[offset] = values[i] }
    else
      offsets.each { |offset| elements[offset] = value }
    end
  end

  def []=(mask : NArray(Bool), value : T | Number | Complex | Bool | NArray(T))
    if value.is_a?(NArray(T))
      mask_set(mask, value)
    else
      mask_set(mask, self.class.convert(value))
    end
  end

  def []=(first, second, *rest)
    args = {first, second, *rest}
    indices = args[0...-1]
    last = args.last
    value = last.is_a?(NArray(T)) ? last : self.class.convert(last)
    if indices.all?(Int32) && value.is_a?(T)
      elements[coordinate_offset(indices)] = value
    elsif indices.size == 1
      assign_flat_slice(indices, value)
    else
      assign_slice(indices, value, false)
    end
  end

  # Slicing retains integer-indexed dimensions with length one.
  def slice(indices : ::Array(SliceIndex)) : NArray(T)
    select_slice(indices, true)
  end

  def slice(*indices : SliceIndex) : NArray(T)
    if indices.size == 1 && ndim != 1
      return NArray(T).from_storage([size], elements).select_slice(indices, true)
    end
    select_slice(indices, true)
  end

  def slice_set(indices : ::Array(SliceIndex), value : NArray(T) | T) : self
    assign_slice(indices, value, true)
  end

  def []=(indices : ::Array(SliceIndex), value : NArray(T))
    slice_set(indices, value)
  end

  private def coordinate_offset(indices) : Int32
    if indices.size != ndim
      raise IndexError.new("Wrong number of indices (#{indices.size} for #{ndim})")
    end
    offset = 0
    indices.each_with_index do |index, dim|
      raise ArgumentError.new("Coordinate indices must be integers") unless index.is_a?(Int32)
      offset = offset * @shape[dim] + normalize_index(index, @shape[dim])
    end
    offset
  end

  private def normalize_index(index : Int32, length : Int32) : Int32
    normalized = index < 0 ? index + length : index
    unless 0 <= normalized < length
      raise IndexError.new("Index #{index} is out of bounds for dimension with size #{length}")
    end
    normalized
  end

  private def selection(indices, keep_dims : Bool)
    if indices.size != ndim
      raise IndexError.new("Wrong number of indices (#{indices.size} for #{ndim})")
    end
    result_shape = [] of Int32
    axes = ::Array(Range(Int32, Int32) | ::Array(Int32)).new(ndim)
    indices.each_with_index do |index, dim|
      selected = axis_selection(index, @shape[dim])
      axes << selected
      result_shape << selected.size if keep_dims || !index.is_a?(Int32)
    end
    {axes, result_shape}
  end

  private def axis_selection(index : Int32, length : Int32)
    start = normalize_index(index, length)
    start...(start + 1)
  end

  private def axis_selection(index : Range, length : Int32)
    first = index.begin || 0
    last = index.end || length
    start = first < 0 ? first + length : first
    stop = last < 0 ? last + length : last
    inclusive = !index.end.nil? && !index.exclusive?
    limit = inclusive ? length - 1 : length
    unless 0 <= start <= length && 0 <= stop <= limit
      raise IndexError.new("Range #{index} is out of bounds for dimension with size #{length}")
    end
    stop += 1 if inclusive
    start...{start, stop}.max
  end

  private def axis_selection(indices : ::Array(Int32), length : Int32)
    indices.map { |index| normalize_index(index, length) }
  end

  private def axis_selection(index : Bool, length : Int32)
    raise ArgumentError.new("Boolean index must be true (false not supported)") unless index
    0...length
  end

  private def each_selected_offset(axes, &)
    lengths = axes.map(&.size)
    return if lengths.includes?(0)

    strides = Layout.strides(@shape)
    if axes.all?(Range)
      start = axes.each_with_index.sum { |axis, dim| axis.as(Range).begin * strides[dim] }
      Layout.each_offset(lengths, strides) { |flat, offset| yield flat, start + offset }
    else
      Layout.size(lengths).times do |flat|
        index = flat
        offset = 0
        (axes.size - 1).downto(0) do |dim|
          index, coordinate = index.divmod(lengths[dim])
          axis = axes[dim]
          source = axis.is_a?(Range) ? axis.begin + coordinate : axis[coordinate]
          offset += source * strides[dim]
        end
        yield flat, offset
      end
    end
  end

  protected def select_slice(indices, keep_dims : Bool) : NArray(T)
    axes, result_shape = selection(indices, keep_dims)
    count = Layout.size(result_shape)
    return NArray(T).from_storage(result_shape, [] of T) if count == 0

    {% unless T == Bool %}
      return NArray(T).from_storage(result_shape, copy_selected_ranges(axes, count)) if axes.all?(Range)
    {% end %}

    source = elements
    result = {% if T == Bool %}
               PackedBits.build_stream(count) do |writer|
                 each_selected_offset(axes) { |_, offset| writer.push(source.unsafe_fetch(offset)) }
               end
             {% else %}
               values = ::Array(T).new(count)
               each_selected_offset(axes) { |_, offset| values << source[offset] }
               values
             {% end %}
    NArray(T).from_storage(result_shape, result)
  end

  private def copy_selected_ranges(axes, count : Int32) : ::Array(T)
    ranges = axes.map(&.as(Range(Int32, Int32)))
    lengths = ranges.map(&.size)
    strides = Layout.strides(@shape)
    start = ranges.each_with_index.sum { |range, dim| range.begin * strides[dim] }

    # Complete trailing axes join the first partial axis into one
    # contiguous run. The remaining axes select the start of each run.
    width = 1
    outer_rank = ndim
    while outer_rank > 0
      outer_rank -= 1
      length = lengths[outer_rank]
      width *= length
      break if length != @shape[outer_rank]
    end

    input = elements.to_unsafe.to_slice(size)
    ::Array(T).build(count) do |output|
      Layout.each_offset(lengths.first(outer_rank), strides.first(outer_rank)) do |row, offset|
        input[start + offset, width].copy_to(output + row * width, width)
      end
      count
    end
  end

  protected def assign_slice(indices, value : NArray(T) | T, keep_dims : Bool) : self
    axes, result_shape = selection(indices, keep_dims)
    assign_selection(axes, result_shape, value, keep_dims)
  end

  private def assign_flat_slice(indices, value)
    flat = NArray(T).from_storage([size], elements)
    flat.assign_slice(indices, value, false)
  end

  private def assign_selection(axes, result_shape, value : NArray(T) | T, exact : Bool) : self
    if value.is_a?(NArray(T))
      if exact && value.dimensions != result_shape
        raise ArgumentError.new("Value shape #{value.dimensions} does not match slice shape #{result_shape}")
      end
      values = value.broadcast_to(result_shape).elements
      values = values.dup if values.same?(elements)
      each_selected_offset(axes) { |i, offset| elements[offset] = values[i] }
    else
      each_selected_offset(axes) { |_, offset| elements[offset] = value }
    end
    self
  end

  # Returns a string representation of the array.
  #
  # ```
  # arr = NArray.new([2, 2], [1, 2, 3, 4])
  # arr.to_s # => "NArray(Int32).new([2, 2], [1, 2, 3, 4])"
  # ```
  def to_s(io : IO)
    io << self.class.name << ".new("
    io << @shape.inspect
    io << ", "
    {% if T == Bool %}
      elements.to_a.inspect(io)
    {% else %}
      elements.inspect(io)
    {% end %}
    io << ")"
  end

  # Returns a detailed string representation of the array for debugging.
  #
  # For small arrays (size <= 20), all elements are shown.
  # For large arrays, only the first 10 and last 10 elements are shown.
  #
  # ```
  # arr = NArray.new([2, 2], [1, 2, 3, 4])
  # arr.inspect # => "NArray(Int32)[shape=[2, 2], ndim=2, size=4, data=[1, 2, 3, 4]]"
  # ```
  def inspect(io : IO) : Nil
    io << self.class.name << '['

    # Print shape
    io << "shape="
    io << @shape.inspect
    io << ", "

    # Print dimensions
    io << "ndim="
    io << ndim
    io << ", "

    # Print size
    io << "size="
    io << size
    io << ", "

    # Print data
    io << "data="

    # For large arrays, only show a subset of the data
    if size <= 20
      {% if T == Bool %}
        elements.to_a.inspect(io)
      {% else %}
        elements.inspect(io)
      {% end %}
    else
      # Show first 10 and last 10 elements
      source = elements
      last_start = size - 10
      first_elements = ::Array(T).new(10) { |index| source.unsafe_fetch(index) }
      last_elements = ::Array(T).new(10) { |index| source.unsafe_fetch(last_start + index) }

      io << "["
      first_elements.each_with_index do |elem, i|
        io << elem
        io << ", " if i < first_elements.size - 1
      end

      io << ", ... (#{size - 20} more elements) ... , "

      last_elements.each_with_index do |elem, i|
        io << elem
        io << ", " if i < last_elements.size - 1
      end
      io << "]"
    end

    io << "]"
  end
end

require "./narray/*"
