class NArray(T)
  # Trigonometric functions module
  module Math
    # Computes the sine of each element in the array.
    # Large floating-point arrays can use system vector math, which may
    # differ from scalar math by a few units in the last place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/2, Math::PI, 3*Math::PI/2])
    # b = NArray::Math.sin(a)
    # b.shape # => [2, 2]
    # b.data  # => [0.0, 1.0, 0.0, -1.0] (approximately)
    # ```
    def self.sin(arr : NArray(T)) forall T
      {% if (T == Float32 || T == Float64) && flag?(:linux) && flag?(:x86_64) && flag?(:gnu) && !flag?(:static) &&
              compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
        kernel = T == Float32 ? VectorMath::SIN_F32 : VectorMath::SIN_F64
        if arr.size >= 256 && !kernel.null?
          return arr.map_bulk_unary do |output, input, count|
            VectorMath.apply(kernel, output, input, count)
          end
        end
      {% end %}
      arr.map_unary { |value| ScalarMath.sin(value) }
    end

    # Computes the sine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/2, Math::PI, 3*Math::PI/2])
    # NArray::Math.sin!(a)
    # a.data # => [0.0, 1.0, 0.0, -1.0] (approximately)
    # ```
    def self.sin!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.sin(value)) }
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
    def self.cos(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.cos(value) }
    end

    # Computes the cosine of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/2, Math::PI, 3*Math::PI/2])
    # NArray::Math.cos!(a)
    # a.data # => [1.0, 0.0, -1.0, 0.0] (approximately)
    # ```
    def self.cos!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.cos(value)) }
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
    def self.tan(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.tan(value) }
    end

    # Computes the tangent of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, Math::PI/4, Math::PI/2 - 0.01, Math::PI])
    # NArray::Math.tan!(a)
    # a.data # => [0.0, 1.0, very large value, 0.0] (approximately)
    # ```
    def self.tan!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.tan(value)) }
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
    def self.asin(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.asin(value) }
    end

    # Computes the arc sine (inverse sine) of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 0.5, 0.7071, 1.0])
    # NArray::Math.asin!(a)
    # a.data # => [0.0, 0.5236, 0.7854, 1.5708] (approximately)
    # ```
    def self.asin!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.asin(value)) }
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
    def self.acos(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.acos(value) }
    end

    # Computes the arc cosine (inverse cosine) of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 0.7071, 0.5, 0.0])
    # NArray::Math.acos!(a)
    # a.data # => [0.0, 0.7854, 1.0472, 1.5708] (approximately)
    # ```
    def self.acos!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.acos(value)) }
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
    def self.atan(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.atan(value) }
    end

    # Computes the arc tangent (inverse tangent) of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 1.0, 1.7321, 10.0])
    # NArray::Math.atan!(a)
    # a.data # => [0.0, 0.7854, 1.0472, 1.4711] (approximately)
    # ```
    def self.atan!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.atan(value)) }
      arr
    end
  end
end
