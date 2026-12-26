class NArray(T)
  # Exponential and logarithmic functions module
  module Math
    # Computes the exponential of each element in the array.
    # Large floating-point arrays can use system vector math, which may
    # differ from scalar math by a few units in the last place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 1.0, 2.0, 3.0])
    # b = NArray::Math.exp(a)
    # b.shape # => [2, 2]
    # b.data  # => [1.0, 2.7183, 7.3891, 20.0855] (approximately)
    # ```
    def self.exp(arr : NArray(T)) forall T
      {% if (T == Float32 || T == Float64) && flag?(:linux) && flag?(:x86_64) && flag?(:gnu) && !flag?(:static) &&
              compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
        kernel = T == Float32 ? VectorMath::EXP_F32 : VectorMath::EXP_F64
        if arr.size >= 256 && !kernel.null?
          return arr.map_bulk_unary do |output, input, count|
            VectorMath.apply(kernel, output, input, count)
          end
        end
      {% end %}
      arr.map_unary { |value| ScalarMath.exp(value) }
    end

    # Computes the exponential of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [0.0, 1.0, 2.0, 3.0])
    # NArray::Math.exp!(a)
    # a.data # => [1.0, 2.7183, 7.3891, 20.0855] (approximately)
    # ```
    def self.exp!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.exp(value)) }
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
    def self.log(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.log(value) }
    end

    # Computes the natural logarithm of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 2.0, 5.0, 10.0])
    # NArray::Math.log!(a)
    # a.data # => [0.0, 0.6931, 1.6094, 2.3026] (approximately)
    # ```
    def self.log!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.log(value)) }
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
    def self.log10(arr : NArray(T)) forall T
      arr.map { |value| ScalarMath.log10(value) }
    end

    # Computes the base-10 logarithm of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 10.0, 100.0, 1000.0])
    # NArray::Math.log10!(a)
    # a.data # => [0.0, 1.0, 2.0, 3.0]
    # ```
    def self.log10!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.log10(value)) }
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
    def self.sqrt(arr : NArray(T)) forall T
      {% if (T == Float32 || T == Float64) && flag?(:linux) && flag?(:x86_64) &&
              compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
        return sqrt_avx2(arr) if arr.size >= 256 && CpuFeatures::AVX2
      {% end %}
      arr.map_numeric(transpose_result: true) { |value| ScalarMath.sqrt(value) }
    end

    {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
      @[TargetFeature("+avx2")]
      private def self.sqrt_avx2(arr : NArray(U)) forall U
        arr.map_numeric(transpose_result: true) { |value| ScalarMath.sqrt(value) }
      end
    {% end %}

    # Computes the square root of each element in the array in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 4.0, 9.0, 16.0])
    # NArray::Math.sqrt!(a)
    # a.data # => [1.0, 2.0, 3.0, 4.0]
    # ```
    def self.sqrt!(arr : NArray(T)) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.sqrt(value)) }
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
    def self.pow(arr : NArray(T), power : Number) forall T
      arr.map { |value| ScalarMath.pow(value, power) }
    end

    # Raises each element of the array to the specified power in-place.
    #
    # ```
    # a = NArray.new([2, 2], [1.0, 2.0, 3.0, 4.0])
    # NArray::Math.pow!(a, 2)
    # a.data # => [1.0, 4.0, 9.0, 16.0]
    # ```
    def self.pow!(arr : NArray(T), power : Number) : NArray(T) forall T
      arr.mutable_elements.map! { |value| T.new(ScalarMath.pow(value, power)) }
      arr
    end
  end
end
