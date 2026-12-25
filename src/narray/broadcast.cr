# Broadcasting functionality for NArray
#
# Broadcasting allows operations between arrays of different shapes.
# It follows NumPy's broadcasting rules:
# 1. Arrays with fewer dimensions are padded with ones on the left.
# 2. Arrays with dimension size 1 are stretched to match the other array's size.
# 3. Arrays with incompatible shapes cannot be broadcast.
module Narray
  # Checks if two shapes are broadcast compatible and returns the resulting shape.
  #
  # Broadcasting rules:
  # - Arrays with fewer dimensions are padded with ones on the left.
  # - Arrays with dimension size 1 are stretched to match the other array's size.
  # - If dimensions are incompatible (neither equal nor one is 1), returns nil.
  #
  # ```
  # # Same shapes
  # Narray.broadcast_shapes([2, 3], [2, 3]) # => [2, 3]
  #
  # # Broadcasting scalar to array
  # Narray.broadcast_shapes([2, 3], [] of Int32) # => [2, 3]
  #
  # # Broadcasting 1D array to 2D array
  # Narray.broadcast_shapes([2, 3], [3]) # => [2, 3]
  #
  # # Broadcasting when one dimension is 1
  # Narray.broadcast_shapes([2, 1], [1, 3]) # => [2, 3]
  #
  # # Incompatible shapes
  # Narray.broadcast_shapes([2, 3], [4, 5]) # => nil
  # ```
  #
  # See also: `Narray.broadcast`, `Narray.can_broadcast?`.
  def self.broadcast_shapes(shape1 : ::Array(Int32), shape2 : ::Array(Int32)) : ::Array(Int32)?
    # Get the number of dimensions for each shape
    ndim1 = shape1.size
    ndim2 = shape2.size

    # The result will have the maximum number of dimensions
    result_ndim = ::Math.max(ndim1, ndim2)
    result_shape = ::Array(Int32).new(result_ndim, 0)

    # Iterate through dimensions from right to left
    (0...result_ndim).each do |i|
      # Get the dimension sizes, or 1 if the dimension doesn't exist
      dim1 = i < ndim1 ? shape1[ndim1 - 1 - i] : 1
      dim2 = i < ndim2 ? shape2[ndim2 - 1 - i] : 1

      # If dimensions are the same, use that size
      # If one is 1, use the other size (broadcasting)
      # If neither condition is met, shapes are not compatible
      if dim1 == dim2
        result_shape[result_ndim - 1 - i] = dim1
      elsif dim1 == 1
        result_shape[result_ndim - 1 - i] = dim2
      elsif dim2 == 1
        result_shape[result_ndim - 1 - i] = dim1
      else
        # Shapes are not compatible for broadcasting
        return
      end
    end

    result_shape
  end

  # Broadcasts an array to a new shape.
  #
  # The new shape must be broadcast compatible with the original shape.
  # If the shapes are already the same, returns the original array.
  #
  # ```
  # # Original array with shape [3]
  # arr = Narray.array([3], [1, 2, 3])
  #
  # # Broadcast to shape [2, 3]
  # result = Narray.broadcast(arr, [2, 3])
  # result.shape # => [2, 3]
  # result.data  # => [1, 2, 3, 1, 2, 3]
  #
  # # Broadcasting with dimension size 1
  # arr2 = Narray.array([2, 1], [1, 2])
  # result2 = Narray.broadcast(arr2, [2, 3])
  # result2.shape # => [2, 3]
  # result2.data  # => [1, 1, 1, 2, 2, 2]
  # ```
  #
  # Raises `ArgumentError` if the shapes are incompatible for broadcasting.
  #
  # See also: `Narray.broadcast_shapes`, `Array#broadcast_to`.
  def self.broadcast(array : Array(T), new_shape : ::Array(Int32)) : Array(T) forall T
    # If shapes are already the same, return the original array
    if array.dimensions == new_shape
      return array
    end

    new_shape = new_shape.dup

    # Check if broadcasting is possible
    unless can_broadcast?(array.dimensions, new_shape)
      raise ArgumentError.new("Cannot broadcast array with shape #{array.dimensions} to shape #{new_shape}")
    end

    new_size = Layout.size(new_shape)
    new_data = ::Array(T).new(new_size)
    if new_size > 0
      # Copy the common trailing dimensions as contiguous runs.
      source_axis = array.ndim - 1
      target_axis = new_shape.size - 1
      run = 1
      while source_axis >= 0 && array.dimensions[source_axis] == new_shape[target_axis]
        run *= new_shape[target_axis]
        source_axis -= 1
        target_axis -= 1
      end

      shape = new_shape[0..target_axis] if target_axis >= 0
      blocks = shape || [] of Int32
      strides = ::Array(Int32).new(blocks.size, 0)
      stride = run
      while source_axis >= 0
        length = array.dimensions[source_axis]
        strides[target_axis] = length == 1 ? 0 : stride
        stride *= length
        source_axis -= 1
        target_axis -= 1
      end

      Layout.each_offset(blocks, strides) do |_, offset|
        run.times { |i| new_data << array.elements[offset + i] }
      end
    end

    Array(T).from_storage(new_shape, new_data)
  end

  # Checks if a shape can be broadcast to another shape.
  #
  # Returns true if the shapes are compatible for broadcasting and the result
  # of broadcasting would match the target shape.
  #
  # ```
  # Narray.can_broadcast?([2, 1], [2, 3]) # => true
  # Narray.can_broadcast?([3], [2, 3])    # => true
  # Narray.can_broadcast?([2, 3], [4, 5]) # => false
  # ```
  #
  # See also: `Narray.broadcast_shapes`, `Narray.broadcast`.
  def self.can_broadcast?(from_shape : ::Array(Int32), to_shape : ::Array(Int32)) : Bool
    # If the result of broadcast_shapes matches to_shape, then broadcasting is possible
    if result_shape = broadcast_shapes(from_shape, to_shape)
      return result_shape == to_shape
    end

    false
  end

  class Array(T)
    # Broadcasts this array to a new shape.
    #
    # ```
    # arr = Narray.array([3], [1, 2, 3])
    # result = arr.broadcast_to([2, 3])
    # result.shape # => [2, 3]
    # result.data  # => [1, 2, 3, 1, 2, 3]
    # ```
    #
    # Raises `ArgumentError` if the shapes are incompatible for broadcasting.
    #
    # See also: `Narray.broadcast`.
    def broadcast_to(new_shape : ::Array(Int32)) : Array(T)
      Narray.broadcast(self, new_shape)
    end
  end
end
