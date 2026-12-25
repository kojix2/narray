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
    def self.sinh(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.sinh(value) }
    end

    # Computes the hyperbolic sine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # NArray::Math.sinh!(a)
    # a.data # => [0.0, 0.5211, 1.1752, 3.6269] (approximately)
    # ```
    def self.sinh!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.sinh(value)) }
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
    def self.cosh(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.cosh(value) }
    end

    # Computes the hyperbolic cosine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # NArray::Math.cosh!(a)
    # a.data # => [1.0, 1.1276, 1.5431, 3.7622] (approximately)
    # ```
    def self.cosh!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.cosh(value)) }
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
    def self.tanh(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.tanh(value) }
    end

    # Computes the hyperbolic tangent of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 1.0, 2.0])
    # NArray::Math.tanh!(a)
    # a.data # => [0.0, 0.4621, 0.7616, 0.9640] (approximately)
    # ```
    def self.tanh!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.tanh(value)) }
      arr
    end
  end
end
