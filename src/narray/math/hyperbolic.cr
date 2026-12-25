class NArray(T)
  # Hyperbolic functions module
  module Math
    # Computes the hyperbolic sine of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # b = NArray::Math.sinh(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 0.5211, 1.1752, 3.6269] (approximately)
    # ```
    def self.sinh(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply sinh to each element
      arr.size.times do |i|
        new_data[i] = ::Math.sinh(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the hyperbolic sine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # NArray::Math.sinh!(a)
    # a.data # => [0.0, 0.5211, 1.1752, 3.6269] (approximately)
    # ```
    def self.sinh!(arr : NArray(T)) : NArray(T) forall T
      # Apply sinh to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.sinh(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the hyperbolic cosine of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # b = NArray::Math.cosh(a)
    # b.shape # => [2, 2]
    # b.data  # => [1.0, 1.1276, 1.5431, 3.7622] (approximately)
    # ```
    def self.cosh(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply cosh to each element
      arr.size.times do |i|
        new_data[i] = ::Math.cosh(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the hyperbolic cosine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # NArray::Math.cosh!(a)
    # a.data # => [1.0, 1.1276, 1.5431, 3.7622] (approximately)
    # ```
    def self.cosh!(arr : NArray(T)) : NArray(T) forall T
      # Apply cosh to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.cosh(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the hyperbolic tangent of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # b = NArray::Math.tanh(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 0.4621, 0.7616, 0.9640] (approximately)
    # ```
    def self.tanh(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply tanh to each element
      arr.size.times do |i|
        new_data[i] = ::Math.tanh(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the hyperbolic tangent of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # NArray::Math.tanh!(a)
    # a.data # => [0.0, 0.4621, 0.7616, 0.9640] (approximately)
    # ```
    def self.tanh!(arr : NArray(T)) : NArray(T) forall T
      # Apply tanh to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.tanh(arr.elements[i].to_f))
      end

      arr
    end
  end
end
