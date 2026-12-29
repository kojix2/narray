require "complex"

class NArray(T)
  # Whether this build enables the CBLAS backend.
  # The default build uses Crystal kernels. With `-D narray_blas` and compatible linker flags, this method returns `true`.
  #
  # ```
  # NArray.blas_enabled? # => false
  # ```
  def self.blas_enabled? : Bool
    {{ flag?(:narray_blas) }}
  end

  {% if flag?(:narray_blas) %}
    private module BLAS
      ROW_MAJOR = 101
      NO_TRANS  = 111
      TRANS     = 112

      # The build supplies an LP64 CBLAS provider through --link-flags.
      lib LibCBLAS
        {% for type, prefix in {Float32 => "s", Float64 => "d"} %}
          fun cblas_{{ prefix.id }}dot(n : Int32, x : {{ type }}*, incx : Int32, y : {{ type }}*, incy : Int32) : {{ type }}
          fun cblas_{{ prefix.id }}gemm(order : Int32, transa : Int32, transb : Int32, m : Int32, n : Int32, k : Int32,
                                     alpha : {{ type }}, a : {{ type }}*, lda : Int32, b : {{ type }}*, ldb : Int32,
                                     beta : {{ type }}, c : {{ type }}*, ldc : Int32) : Void
        {% end %}

        fun cblas_zdotu_sub(n : Int32, x : Void*, incx : Int32, y : Void*, incy : Int32, result : Void*) : Void
        fun cblas_zgemm(order : Int32, transa : Int32, transb : Int32, m : Int32, n : Int32, k : Int32,
                       alpha : Void*, a : Void*, lda : Int32, b : Void*, ldb : Int32,
                       beta : Void*, c : Void*, ldc : Int32) : Void
      end

      {% for type, prefix in {Float32 => "s", Float64 => "d"} %}
        def self.dot(left : Slice({{ type }}), right : Slice({{ type }})) : {{ type }}
          LibCBLAS.cblas_{{ prefix.id }}dot(left.size, left.to_unsafe, 1, right.to_unsafe, 1)
        end

        def self.multiply(rows : Int32, columns : Int32, length : Int32,
                          left : {{ type }}*, left_stride : Int32, left_transpose : Int32,
                          right : {{ type }}*, right_stride : Int32, right_transpose : Int32,
                          output : {{ type }}*) : Nil
          LibCBLAS.cblas_{{ prefix.id }}gemm(ROW_MAJOR, left_transpose, right_transpose, rows, columns, length,
            {{ type }}.new(1), left, left_stride, right, right_stride, {{ type }}.zero, output, columns)
        end
      {% end %}

      def self.dot(left : Slice(Complex), right : Slice(Complex)) : Complex
        result = Complex.zero
        LibCBLAS.cblas_zdotu_sub(left.size, left.to_unsafe, 1, right.to_unsafe, 1, pointerof(result))
        result
      end

      def self.multiply(rows : Int32, columns : Int32, length : Int32,
                        left : Complex*, left_stride : Int32, left_transpose : Int32,
                        right : Complex*, right_stride : Int32, right_transpose : Int32,
                        output : Complex*) : Nil
        one, zero = Complex.new(1), Complex.zero
        LibCBLAS.cblas_zgemm(ROW_MAJOR, left_transpose, right_transpose, rows, columns, length,
          pointerof(one), left, left_stride, right, right_stride, pointerof(zero), output, columns)
      end
    end
  {% end %}
end
