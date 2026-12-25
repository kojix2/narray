class NArray(T)
  # Exponential and logarithmic functions module
  module Math
    # Computes the exponential of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 1.0, 2.0, 3.0])
    # b = NArray::Math.exp(a)
    # b.shape # => [2, 2]
    # b.data  # => [1.0, 2.7183, 7.3891, 20.0855] (approximately)
    # ```
    def self.exp(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply exp to each element
      arr.size.times do |i|
        new_data[i] = ::Math.exp(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the exponential of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 1.0, 2.0, 3.0])
    # NArray::Math.exp!(a)
    # a.data # => [1.0, 2.7183, 7.3891, 20.0855] (approximately)
    # ```
    def self.exp!(arr : NArray(T)) : NArray(T) forall T
      # Apply exp to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.exp(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the natural logarithm of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 2.0, 5.0, 10.0])
    # b = NArray::Math.log(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 0.6931, 1.6094, 2.3026] (approximately)
    # ```
    def self.log(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply log to each element
      arr.size.times do |i|
        new_data[i] = ::Math.log(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the natural logarithm of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 2.0, 5.0, 10.0])
    # NArray::Math.log!(a)
    # a.data # => [0.0, 0.6931, 1.6094, 2.3026] (approximately)
    # ```
    def self.log!(arr : NArray(T)) : NArray(T) forall T
      # Apply log to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.log(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the base-10 logarithm of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 10.0, 100.0, 1000.0])
    # b = NArray::Math.log10(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 1.0, 2.0, 3.0]
    # ```
    def self.log10(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply log10 to each element
      arr.size.times do |i|
        new_data[i] = ::Math.log10(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the base-10 logarithm of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 10.0, 100.0, 1000.0])
    # NArray::Math.log10!(a)
    # a.data # => [0.0, 1.0, 2.0, 3.0]
    # ```
    def self.log10!(arr : NArray(T)) : NArray(T) forall T
      # Apply log10 to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.log10(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the square root of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 4.0, 9.0, 16.0])
    # b = NArray::Math.sqrt(a)
    # b.shape # => [2, 2]
    # b.data  # => [1.0, 2.0, 3.0, 4.0]
    # ```
    def self.sqrt(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply sqrt to each element
      arr.size.times do |i|
        new_data[i] = ::Math.sqrt(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the square root of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 4.0, 9.0, 16.0])
    # NArray::Math.sqrt!(a)
    # a.data # => [1.0, 2.0, 3.0, 4.0]
    # ```
    def self.sqrt!(arr : NArray(T)) : NArray(T) forall T
      # Apply sqrt to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.sqrt(arr.elements[i].to_f))
      end

      arr
    end

    # Raises each element of the array to the specified power.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 2.0, 3.0, 4.0])
    # b = NArray::Math.pow(a, 2)
    # b.shape # => [2, 2]
    # b.data  # => [1.0, 4.0, 9.0, 16.0]
    # ```
    def self.pow(arr : NArray(T), power : Number) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply power to each element
      arr.size.times do |i|
        new_data[i] = arr.elements[i].to_f ** power
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Raises each element of the array to the specified power in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 2.0, 3.0, 4.0])
    # NArray::Math.pow!(a, 2)
    # a.data # => [1.0, 4.0, 9.0, 16.0]
    # ```
    def self.pow!(arr : NArray(T), power : Number) : NArray(T) forall T
      # Apply power to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(arr.elements[i].to_f ** power)
      end

      arr
    end
  end
end
