class NArray(T)
  # Trigonometric functions module
  module Math
    # Computes the sine of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/2, Math::PI, 3*Math::PI/2])
    # b = NArray::Math.sin(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 1.0, 0.0, -1.0] (approximately)
    # ```
    def self.sin(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply sin to each element
      arr.size.times do |i|
        new_data[i] = ::Math.sin(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the sine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/2, Math::PI, 3*Math::PI/2])
    # NArray::Math.sin!(a)
    # a.data # => [0.0, 1.0, 0.0, -1.0] (approximately)
    # ```
    def self.sin!(arr : NArray(T)) : NArray(T) forall T
      # Apply sin to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.sin(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the cosine of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/2, Math::PI, 3*Math::PI/2])
    # b = NArray::Math.cos(a)
    # b.shape # => [2, 2]
    # b.data  # => [1.0, 0.0, -1.0, 0.0] (approximately)
    # ```
    def self.cos(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply cos to each element
      arr.size.times do |i|
        new_data[i] = ::Math.cos(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the cosine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/2, Math::PI, 3*Math::PI/2])
    # NArray::Math.cos!(a)
    # a.data # => [1.0, 0.0, -1.0, 0.0] (approximately)
    # ```
    def self.cos!(arr : NArray(T)) : NArray(T) forall T
      # Apply cos to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.cos(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the tangent of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/4, Math::PI/2 - 0.01, Math::PI])
    # b = NArray::Math.tan(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 1.0, very large value, 0.0] (approximately)
    # ```
    def self.tan(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply tan to each element
      arr.size.times do |i|
        new_data[i] = ::Math.tan(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the tangent of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/4, Math::PI/2 - 0.01, Math::PI])
    # NArray::Math.tan!(a)
    # a.data # => [0.0, 1.0, very large value, 0.0] (approximately)
    # ```
    def self.tan!(arr : NArray(T)) : NArray(T) forall T
      # Apply tan to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.tan(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the arc sine (inverse sine) of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 0.7071, 1.0])
    # b = NArray::Math.asin(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 0.5236, 0.7854, 1.5708] (approximately)
    # ```
    def self.asin(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply asin to each element
      arr.size.times do |i|
        new_data[i] = ::Math.asin(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the arc sine (inverse sine) of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 0.7071, 1.0])
    # NArray::Math.asin!(a)
    # a.data # => [0.0, 0.5236, 0.7854, 1.5708] (approximately)
    # ```
    def self.asin!(arr : NArray(T)) : NArray(T) forall T
      # Apply asin to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.asin(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the arc cosine (inverse cosine) of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 0.7071, 0.5, 0.0])
    # b = NArray::Math.acos(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 0.7854, 1.0472, 1.5708] (approximately)
    # ```
    def self.acos(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply acos to each element
      arr.size.times do |i|
        new_data[i] = ::Math.acos(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the arc cosine (inverse cosine) of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 0.7071, 0.5, 0.0])
    # NArray::Math.acos!(a)
    # a.data # => [0.0, 0.7854, 1.0472, 1.5708] (approximately)
    # ```
    def self.acos!(arr : NArray(T)) : NArray(T) forall T
      # Apply acos to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.acos(arr.elements[i].to_f))
      end

      arr
    end

    # Computes the arc tangent (inverse tangent) of each element in the array.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 1.0, 1.7321, 10.0])
    # b = NArray::Math.atan(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 0.7854, 1.0472, 1.4711] (approximately)
    # ```
    def self.atan(arr : NArray(T)) : NArray(Float64) forall T
      # Create a new array with the same shape
      new_data = ::Array(Float64).new(arr.size) { 0.0 }

      # Apply atan to each element
      arr.size.times do |i|
        new_data[i] = ::Math.atan(arr.elements[i].to_f)
      end

      NArray(Float64).from_storage(arr.dimensions.dup, new_data)
    end

    # Computes the arc tangent (inverse tangent) of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 1.0, 1.7321, 10.0])
    # NArray::Math.atan!(a)
    # a.data # => [0.0, 0.7854, 1.0472, 1.4711] (approximately)
    # ```
    def self.atan!(arr : NArray(T)) : NArray(T) forall T
      # Apply atan to each element in-place
      arr.size.times do |i|
        arr.elements[i] = T.new(::Math.atan(arr.elements[i].to_f))
      end

      arr
    end
  end
end
