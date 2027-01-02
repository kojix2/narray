# A multidimensional array with elements of type `T` and a runtime shape.
# Create one from a nested Crystal array with `NArray(Float64)[[1, 2], [3, 4]]`,
# or pass a shape and flat data to `NArray.new`. Element-wise arithmetic
# broadcasts compatible shapes along their trailing axes.
#
# ## Indexing and slicing
#
# Indices start at zero. A single integer indexes the flat, row-major order,
# and a negative index counts from the end. With one index per axis, `true`
# selects the whole axis and a `Range` selects part of it. Slices omit axes
# selected by an integer. A boolean array mask selects elements into a flat array.
#
# ```
# require "narray"
#
# a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
# p a[0, 1]            # => 2
# p a[-1]              # => 6
# p a[1, true].shape   # => [3]
# p a[true, 1..2].to_a # => [2, 3, 5, 6]
# p a[a.gt(3)].to_a    # => [4, 5, 6]
# ```
#
# ## Views, copies, and in-place updates
#
# A `#view` shares element updates with its source. A `#copy` has independent
# element storage. A slice selected with a range preserves its values when the
# source is updated. Use `#inplace` to update the receiver with `+`, `-`, `*`, or `/`.
#
# ```
# require "narray"
#
# a = NArray(Int32)[1, 2, 3]
# shared = a.view
# saved = a.copy
# slice = a[0..1]
#
# updated = shared.inplace + 10
# p updated.same?(shared) # => true
# p a.to_a                # => [11, 12, 13]
# p saved.to_a            # => [1, 2, 3]
# p slice.to_a            # => [1, 2]
# ```
#
# ## Reductions along an axis
#
# For a matrix, `axis: 0` reduces the rows and gives one result per column.
# `axis: 1` reduces the columns and gives one result per row. Negative axes
# count from the end. Pass `keepdims: true` to retain reduced axes with size 1.
#
# ```
# require "narray"
#
# a = NArray(Float64)[[1, 2, 3], [4, 5, 6]]
# p a.sum                                # => 21.0
# p a.sum(axis: 0).to_a                  # => [5.0, 7.0, 9.0]
# p a.sum(axis: 1).to_a                  # => [6.0, 15.0]
# p a.mean(axis: -1).to_a                # => [2.0, 5.0]
# p a.sum(axis: 1, keepdims: true).shape # => [2, 1]
# ```
#
# ## Broadcasting and matrix products
#
# Reduce each row to a mean, then subtract that mean from every element in its
# row. `keepdims: true` gives the means a shape of `[2, 1]`, so subtraction
# broadcasts them over the columns. Matrix multiplication then compares each
# centered row with every other row.
#
# ```
# require "narray"
#
# readings = NArray(Float64)[[1, 3], [7, 9]]
# row_means = readings.mean(axis: 1, keepdims: true)
# centered = readings - row_means
# centered.to_a(Array(Array(Float64)))     # => [[-1.0, 1.0], [-1.0, 1.0]]
# centered.matmul(centered.transpose).to_a # => [2.0, 2.0, 2.0, 2.0]
# ```
#
# See `NArray::Math` for functions that apply to individual elements, such as
# square roots, logarithms, and trigonometric functions.
#
# ## Temporary arrays
#
# Use `NArray::Arena` to give temporary array data a block-scoped lifetime.
class NArray(T)
  VERSION = "0.1.0"

  private enum Storage
    Internal
  end

  private class ContiguousData(U)
    getter elements : Slice(U) | PackedBits

    def initialize(@elements : Slice(U) | PackedBits)
    end
  end

  # Logical indexing can read directly from a snapshot's original buffer.
  # Operations that need contiguous storage can share its materialized copy.
  private class Projection(U)
    getter size : Int32
    @contiguous : ContiguousData(U)?

    def initialize(@source : Slice(U) | PackedBits, @layout : Layout::Strided)
      @size = @layout.size
      @contiguous = nil
    end

    def unsafe_fetch(index : Int32) : U
      {% if U == Bool %}
        @source.as(PackedBits).unsafe_fetch(@layout.offset(index))
      {% else %}
        @source.as(Slice(U)).unsafe_fetch(@layout.offset(index))
      {% end %}
    end

    def transposed_matrix_data(rows : Int32, columns : Int32) : Slice(U)?
      return if @contiguous || !@layout.transpose_of?(rows, columns)
      (@source.as(Slice(U)).to_unsafe + @layout.start).to_slice(size)
    end

    # A second transpose can use the original storage even after this view
    # has cached its own logical ordering.
    def untransposed_matrix_data(rows : Int32, columns : Int32) : (Slice(U) | PackedBits)?
      return unless @layout.transpose_of?(rows, columns)

      {% if U == Bool %}
        source = @source.as(PackedBits)
        source if @layout.start == 0 && size == source.size
      {% else %}
        input = @source.as(Slice(U)).to_unsafe + @layout.start
        input.to_slice(size)
      {% end %}
    end

    def matrix_rows(rows : Int32, columns : Int32) : Tuple(Pointer(U), Int32)?
      return if @contiguous
      if stride = @layout.matrix_row_stride(rows, columns)
        {@source.as(Slice(U)).to_unsafe + @layout.start, stride}
      end
    end

    def map_into(output : Pointer(V), &) : Nil forall V
      if contiguous = @contiguous
        input = contiguous.elements.as(Slice(U)).to_unsafe
        size.times { |i| output[i] = yield input[i] }
      else
        input = @source.as(Slice(U)).to_unsafe
        @layout.map_values(input, output) { |value| yield value }
      end
    end

    def materialize(arena : Arena?) : Slice(U) | PackedBits
      {% if U == Bool %}
        @layout.copy(@source.as(PackedBits), arena)
      {% else %}
        source = @source.as(Slice(U)).to_unsafe
        NArray(U).build_storage(size, arena) { |output| @layout.copy(source, output) }
      {% end %}
    end

    def materialized? : Bool
      !@contiguous.nil?
    end

    def contiguous(arena : Arena?) : Slice(U) | PackedBits
      (@contiguous ||= ContiguousData(U).new(materialize(arena))).elements
    end
  end

  # Explicit views share this owner. A shape or layout snapshot has its own
  # owner so that writes can detach without affecting other snapshots.
  private class Buffer(U)
    getter arena : Arena?

    def initialize(@data : Slice(U) | PackedBits | Projection(U), @shared = false, *, @arena : Arena? = nil)
      {% if U == Bool %}
        @arena ||= @data.as?(PackedBits).try(&.arena)
      {% end %}
    end

    def size : Int32
      @arena.try &.check_access
      @data.size
    end

    def data : Slice(U) | PackedBits
      @arena.try &.check_access
      contiguous_data
    end

    def projection : Projection(U)?
      @arena.try &.check_access
      @data.as?(Projection(U))
    end

    # A projection retains its layout even after caching a contiguous copy.
    # Check availability without forcing a copy on first use.
    def materialized? : Bool
      source = projection
      !source || source.materialized?
    end

    def copy_data(arena : Arena? = nil) : Slice(U) | PackedBits
      @arena.try &.check_access
      source = @data
      if source.is_a?(Projection(U))
        source.materialize(arena)
      elsif source.is_a?(Slice(U))
        NArray(U).build_storage(source.size, arena) { |output| source.copy_to(output, source.size) }
      else
        source.dup(arena)
      end
    end

    def snapshot : self
      @arena.try &.check_access
      @shared = true
      self.class.new(@data, true, arena: @arena)
    end

    def project(layout : Layout::Strided) : self
      source = data
      @shared = true
      self.class.new(Projection(U).new(source, layout), true, arena: @arena)
    end

    def writable_data
      @arena.try &.check_access
      if @shared
        @data = copy_data(@arena)
        @shared = false
      end
      contiguous_data
    end

    def unsafe_fetch(index : Int32) : U
      @arena.try &.check_access
      source = @data
      return source.unsafe_fetch(index) if source.is_a?(Projection(U))
      {% if U == Bool %}
        source.as(PackedBits).unsafe_fetch(index)
      {% else %}
        source.as(Slice(U)).unsafe_fetch(index)
      {% end %}
    end

    private def contiguous_data : Slice(U) | PackedBits
      source = @data
      source.is_a?(Projection(U)) ? source.contiguous(@arena) : source
    end
  end

  protected getter buffer : Buffer(T)

  # Returns a copy of the dimensions, such as [2, 3] for a 2x3 array.
  #
  # ```
  # NArray(Int32)[[1, 2], [3, 4]].shape # => [2, 2]
  # ```
  def shape : ::Array(Int32)
    @shape.dup
  end

  # Returns a flat, shallow copy of the elements in row-major order (C-style).
  # Use `[]=` or `at_set` to change elements of this array.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.data # => [1, 2, 3, 4]
  # ```
  def data : ::Array(T)
    elements.to_a
  end

  protected def dimensions : ::Array(Int32)
    @shape
  end

  @[AlwaysInline]
  protected def elements
    {% if T == Bool %}
      @buffer.data.as(PackedBits)
    {% else %}
      @buffer.data.as(Slice(T))
    {% end %}
  end

  protected def mutable_elements
    {% if T == Bool %}
      @buffer.writable_data.as(PackedBits)
    {% else %}
      @buffer.writable_data.as(Slice(T))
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
    initialize(shape.dup, self.class.buffer_from_array(data), Storage::Internal)
  end

  # Takes an internal shape and element buffer. Views can share the element buffer.
  protected def self.from_storage(shape : ::Array(Int32), data : ::Array(T)) : NArray(T)
    from_storage(shape, buffer_from_array(data, copy: false))
  end

  protected def self.buffer_from_array(data : ::Array(T), *, copy = true) : Buffer(T)
    {% if T == Bool %}
      Buffer(T).new(PackedBits.build(data.size) { |index| data.unsafe_fetch(index) })
    {% else %}
      if arena = storage_arena
        build_buffer(data.size, arena: arena) { |output| output.copy_from(data.to_unsafe, data.size) }
      else
        source = copy ? data.dup : data
        Buffer(T).new(source.to_unsafe.to_slice(source.size))
      end
    {% end %}
  end

  protected def self.from_storage(shape : ::Array(Int32), data : Slice(T)) : NArray(T)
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

  protected def self.from_storage(shape : ::Array(Int32), buffer : Buffer(T)) : NArray(T)
    new(shape, buffer, Storage::Internal)
  end

  protected def self.build(shape : ::Array(Int32), count : Int32, & : Int32 -> T) : NArray(T)
    {% if T == Bool %}
      from_storage(shape, PackedBits.build(count) { |index| yield index })
    {% else %}
      data = build_buffer(count) do |output|
        count.times { |index| output[index] = yield index }
      end
      from_storage(shape, data)
    {% end %}
  end

  protected def self.storage_arena : Arena?
    {% if (T <= Number::Primitive && !T.union?) || T == Complex || T == Bool %}
      Arena.current
    {% else %}
      nil
    {% end %}
  end

  protected def self.build_buffer(count : Int32, *, arena : Arena? = storage_arena, & : Pointer(T) ->) : Buffer(T)
    return Buffer(T).new(Slice(T).empty) if count == 0

    Buffer(T).new(build_storage(count, arena) { |output| yield output }, arena: arena)
  end

  protected def self.build_storage(count : Int32, arena : Arena? = nil, & : Pointer(T) ->) : Slice(T)
    return Slice(T).empty if count == 0

    buffer = {% if (T <= Number::Primitive && !T.union?) || T == Complex %}
               arena ? arena.allocate(count, T) : GC.malloc_atomic(count.to_i64 * sizeof(T)).as(T*)
             {% else %}
               Pointer(T).malloc(count)
             {% end %}
    yield buffer
    buffer.to_slice(count)
  end

  private def initialize(shape : ::Array(Int32), data : Slice(T) | PackedBits, storage : Storage)
    initialize(shape, Buffer(T).new(data), storage)
  end

  private def initialize(@shape : ::Array(Int32), @buffer : Buffer(T), _storage : Storage)
    expected_size = Layout.size(@shape)
    if @buffer.size != expected_size
      raise ArgumentError.new("Data size (#{@buffer.size}) does not match shape #{@shape} (expected #{expected_size})")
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
    @buffer.size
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
    @buffer.unsafe_fetch(coordinate_offset(indices))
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
    @buffer.unsafe_fetch(coordinate_offset(indices))
  end

  # Gathers broadcasted coordinate arrays, one for each axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
  # rows = NArray(Int32)[0, 1]
  # cols = NArray(Int32)[2, 0]
  # a.at(rows, cols).to_a # => [3, 4]
  # ```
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
    offset = coordinate_offset(indices)
    mutable_elements[offset] = value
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
      offset = coordinate_offset(args[0...-1])
      value = self.class.convert(args.last)
      mutable_elements[offset] = value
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

  # A selector for one axis. An integer selects one position, a range or index array selects several, and `true` selects the whole axis.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # selectors = [true, 1] of NArray::SliceIndex
  # a.slice(selectors).to_a # => [2, 4]
  # ```
  alias SliceIndex = Int32 | Range(Int32?, Int32?) | Range(Int32, Int32) |
                     Range(Nil, Int32) | Range(Int32, Nil) | Range(Nil, Nil) |
                     ::Array(Int32) | Bool

  # A single integer addresses the flat row-major data.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a[2]  # => 3
  # a[-1] # => 4
  # ```
  def [](index : Int32) : T
    @buffer.unsafe_fetch(normalize_index(index, size))
  end

  # Returns the element at the given coordinates, with one integer per axis.
  #
  # ```
  # NArray(Int32)[[1, 2], [3, 4]][1, 0] # => 3
  # ```
  def [](*indices : Int32) : T
    at(*indices)
  end

  # Bracket slicing drops integer-indexed dimensions.
  # Use `true` for a whole axis or a `Range` for part of it. A single selector
  # operates on the flat, row-major order.
  #
  # ```
  # a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
  # a[1, 0..1].shape # => [2]
  # a[1, 0..1].to_a  # => [4, 5]
  # ```
  def [](*indices : SliceIndex) : NArray(T)
    if indices.size == 1
      return NArray(T).from_storage([size], @buffer).select_slice(indices, false)
    end
    select_slice(indices, false)
  end

  # Gathers flat positions and returns an array with the shape of *indices*.
  #
  # ```
  # a = NArray(Int32)[10, 20, 30, 40]
  # indices = NArray(Int32)[[3, 0], [1, 1]]
  # a[indices].to_a(Array(Array(Int32))) # => [[40, 10], [20, 20]]
  # ```
  def [](indices : NArray(Int32)) : NArray(T)
    positions = indices.elements
    shape = indices.dimensions.dup
    return NArray(T).from_storage(shape, [] of T) if positions.empty?

    source = elements
    NArray(T).build(shape, positions.size) { |i| source[positions.unsafe_fetch(i)] }
  end

  # Returns a view with shared element storage, like `#view`.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # shared = a[]
  # shared[0] = 9
  # a[0] # => 9
  # ```
  def [] : NArray(T)
    view
  end

  # Returns a one-dimensional array of elements selected by a same-shape mask.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a[a.gt(2)].to_a # => [3, 4]
  # ```
  def [](mask : NArray(Bool)) : NArray(T)
    self.mask(mask)
  end

  # Writes a converted value at a flat position. Negative positions count from the end.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a[-1] = 9
  # a.to_a # => [1, 2, 3, 9]
  # ```
  def []=(index : Int32, value : T | Number | Complex | Bool)
    converted = self.class.convert(value)
    mutable_elements[index] = converted
  end

  # Writes values at flat positions. Array inputs broadcast to the shape of *indices*.
  #
  # ```
  # a = NArray(Int32)[1, 2, 3, 4]
  # a[NArray(Int32)[3, 0]] = NArray(Int32)[8, 9]
  # a.to_a # => [9, 2, 3, 8]
  # ```
  def []=(indices : NArray(Int32), value : T | NArray(T))
    offsets = indices.elements.map { |index| normalize_index(index, size) }
    if value.is_a?(NArray(T))
      input = value.broadcast_to(indices.dimensions)
      target = mutable_elements
      values = input.elements
      values = values.dup if input.buffer.same?(@buffer)
      offsets.each_with_index { |offset, i| target[offset] = values[i] }
    else
      target = mutable_elements
      offsets.each { |offset| target[offset] = value }
    end
  end

  # Replaces the elements selected by a same-shape boolean mask.
  #
  # ```
  # a = NArray(Int32)[1, 2, 3, 4]
  # a[a.gt(2)] = 0
  # a.to_a # => [1, 2, 0, 0]
  # ```
  def []=(mask : NArray(Bool), value : T | Number | Complex | Bool | NArray(T))
    if value.is_a?(NArray(T))
      mask_set(mask, value)
    else
      mask_set(mask, self.class.convert(value))
    end
  end

  # Writes an element at coordinates or assigns values to a slice selected with ranges or whole axes.
  #
  # ```
  # a = NArray(Int32).zeros(2, 3)
  # a[0, 1] = 8
  # a[1, true] = NArray(Int32)[1, 2, 3]
  # a.to_a # => [0, 8, 0, 1, 2, 3]
  # ```
  def []=(first, second, *rest)
    args = {first, second, *rest}
    indices = args[0...-1]
    last = args.last
    value = last.is_a?(NArray(T)) ? last : self.class.convert(last)
    if indices.all?(Int32) && value.is_a?(T)
      offset = coordinate_offset(indices)
      mutable_elements[offset] = value
    elsif indices.size == 1
      assign_flat_slice(indices, value)
    else
      assign_slice(indices, value, false)
    end
  end

  # Slicing retains integer-indexed dimensions with length one.
  #
  # ```
  # a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
  # indices = [1, true] of NArray::SliceIndex
  # a.slice(indices).shape # => [1, 3]
  # a.slice(indices).to_a  # => [4, 5, 6]
  # ```
  def slice(indices : ::Array(SliceIndex)) : NArray(T)
    select_slice(indices, true)
  end

  # Selects a slice while keeping integer-indexed axes with length one.
  #
  # ```
  # a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
  # a.slice(true, 1).shape # => [2, 1]
  # a.slice(true, 1).to_a  # => [2, 5]
  # ```
  def slice(*indices : SliceIndex) : NArray(T)
    if indices.size == 1 && ndim != 1
      return NArray(T).from_storage([size], @buffer).select_slice(indices, true)
    end
    select_slice(indices, true)
  end

  # Assigns a slice and returns the receiver. An array value must match the slice shape, including axes of length one.
  #
  # ```
  # a = NArray(Int32).zeros(2, 3)
  # indices = [true, 1] of NArray::SliceIndex
  # a.slice_set(indices, NArray(Int32)[[8], [9]])
  # a.to_a # => [0, 8, 0, 0, 9, 0]
  # ```
  def slice_set(indices : ::Array(SliceIndex), value : NArray(T) | T) : self
    assign_slice(indices, value, true)
  end

  # Assigns an array to a slice with one selector per axis, like `#slice_set`.
  #
  # ```
  # a = NArray(Int32).zeros(2, 2)
  # indices = [true, 0] of NArray::SliceIndex
  # a[indices] = NArray(Int32)[[8], [9]]
  # a.to_a # => [8, 0, 9, 0]
  # ```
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

    if axes.all?(Range)
      input_steps = Layout.strides(@shape)
      steps = ::Array(Int32).new(result_shape.size)
      start = 0
      indices.each_with_index do |index, dim|
        step = input_steps[dim]
        start += axes[dim].as(Range(Int32, Int32)).begin * step
        steps << step if keep_dims || !index.is_a?(Int32)
      end
      return project(result_shape, steps, start)
    end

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

  private def project(shape, strides, start = 0)
    layout = Layout::Strided.new(shape, strides, start)
    NArray(T).from_storage(shape, @buffer.project(layout))
  end

  protected def assign_slice(indices, value : NArray(T) | T, keep_dims : Bool) : self
    axes, result_shape = selection(indices, keep_dims)
    assign_selection(axes, result_shape, value, keep_dims)
  end

  private def assign_flat_slice(indices, value)
    flat = NArray(T).from_storage([size], @buffer)
    flat.assign_slice(indices, value, false)
  end

  private def assign_selection(axes, result_shape, value : NArray(T) | T, exact : Bool) : self
    if value.is_a?(NArray(T))
      if exact && value.dimensions != result_shape
        raise ArgumentError.new("Value shape #{value.dimensions} does not match slice shape #{result_shape}")
      end
      input = value.broadcast_to(result_shape)
      target = mutable_elements
      values = input.elements
      values = values.dup if input.buffer.same?(@buffer)
      each_selected_offset(axes) { |i, offset| target[offset] = values[i] }
    else
      target = mutable_elements
      each_selected_offset(axes) { |_, offset| target[offset] = value }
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
    data.inspect(io)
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
      data.inspect(io)
    else
      # Show first 10 and last 10 elements
      source = @buffer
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

{% if flag?(:narray_metal) %}
  {% unless flag?(:darwin) && flag?(:aarch64) %}
    {{ raise "The NArray Metal backend requires macOS on Apple silicon" }}
  {% end %}
  require "./narray/metal/backend"
{% end %}
