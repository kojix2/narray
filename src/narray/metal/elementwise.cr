class NArray(T)
  module Metal
    # Selects from two tensors without copying the mask or values back to the CPU.
    def self.where(mask : Tensor(Bool), yes : Tensor(U), no : Tensor(U)) : Tensor(U) forall U
      shape = NArray.broadcast_shapes(mask.dimensions, yes.dimensions)
      shape = shape && NArray.broadcast_shapes(shape, no.dimensions)
      raise ArgumentError.new("Cannot broadcast the mask and both choices") unless shape

      params = [dtype(U)].concat(broadcast_layout(shape, mask.dimensions, yes.dimensions, no.dimensions))
      launch("na_where", shape, U, params, mask, yes, no)
    end

    class Tensor(U)
      {% for name, kernel in {"+": "add", "-": "subtract", "*": "multiply",
                              minimum: "minimum", maximum: "maximum"} %}
        def {{ name.id }}(other : Tensor(U)) : self
          \{% if U == Bool %}
            \{{ raise "This operation requires numeric Metal tensors" }}
          \{% end %}
          binary({{ "na_#{kernel.id}" }}, other, U)
        end

        def {{ name.id }}(other : Number) : self
          self.{{ name.id }}(Metal.scalar(U.new(other)))
        end
      {% end %}

      {% for operation in [{"/", "divide", "divide"}, {"%", "modulo", "remainder"}, {"**", "power", "power"}] %}
        {% name, floating, integer = operation[0], operation[1], operation[2] %}
        def {{ name.id }}(other : Tensor(U)) : self
          numeric_binary(other, {{ "na_#{floating.id}" }}, {{ "na_integer_#{integer.id}" }})
        end

        def {{ name.id }}(other : Int) : self
          self.{{ name.id }}(Metal.scalar(U.new(other)))
        end

        def {{ name.id }}(other : Float) : Tensor(Float32)
          cast_to(Float32).{{ name.id }}(Metal.scalar(other.to_f32))
        end
      {% end %}

      {% for name in [:atan2, :hypot, :copysign] %}
        def {{ name.id }}(other : Tensor(Float32)) : Tensor(Float32)
          \{% unless U == Float32 %}
            \{{ raise "This operation requires Float32 Metal tensors" }}
          \{% end %}
          binary({{ "na_#{name.id}" }}, other, Float32)
        end

        def {{ name.id }}(other : Number) : Tensor(Float32)
          self.{{ name.id }}(Metal.scalar(other.to_f32))
        end
      {% end %}

      def pow(exponent : Number | Tensor(U))
        self ** exponent
      end

      def divmod(other : Number | Tensor(U))
        {self / other, self % other}
      end

      {% for name in [:eq, :ne, :lt, :le, :gt, :ge, :logical_and, :logical_or, :logical_xor] %}
        def {{ name.id }}(other : Tensor(U)) : Tensor(Bool)
          binary({{ "na_#{name.id}" }}, other, Bool)
        end

        def {{ name.id }}(other : Number | Bool) : Tensor(Bool)
          {{ name.id }}(Metal.scalar(scalar_value(other)))
        end
      {% end %}

      {% for name, method in {"<": "lt", "<=": "le", ">": "gt", ">=": "ge"} %}
        def {{ name.id }}(other : Tensor(U) | Number) : Tensor(Bool)
          {{ method.id }}(other)
        end
      {% end %}

      {% for name, kernel in {"&": "bit_and", "|": "bit_or", "^": "bit_xor"} %}
        def {{ name.id }}(other : Tensor(U)) : self
          \{% if U == Float32 %}
            \{{ raise "This operation requires integer or boolean Metal tensors" }}
          \{% end %}
          binary({{ "na_#{kernel.id}" }}, other, U)
        end

        def {{ name.id }}(other : Int | Bool) : self
          self {{ name.id }} Metal.scalar(scalar_value(other))
        end
      {% end %}

      def ~ : self
        {% if U == Float32 %}
          {{ raise "This operation requires an integer or boolean Metal tensor" }}
        {% end %}
        unary("na_bit_not", U)
      end

      {% for name in [:square, :sign] %}
        def {{ name.id }} : self
          \{% if U == Bool %}
            \{{ raise "This operation requires a numeric Metal tensor" }}
          \{% end %}
          unary({{ "na_#{name.id}" }}, U)
        end
      {% end %}

      def abs : self
        {% if U == Float32 %}
          unary("na_abs", U)
        {% elsif U <= Int::Signed %}
          Metal.launch("na_integer_abs", shape, U, [Metal.dtype(U)], self, checked: true)
        {% elsif U <= Int::Unsigned %}
          self
        {% else %}
          {{ raise "Absolute value requires a numeric Metal tensor" }}
        {% end %}
      end

      def - : self
        {% if U == Bool %}
          {{ raise "This operation requires a numeric Metal tensor" }}
        {% end %}
        unary("na_negate", U)
      end

      {% for name in [:isfinite, :isinf, :isnan, :signbit, :logical_not] %}
        def {{ name.id }} : Tensor(Bool)
          unary({{ "na_#{name.id}" }}, Bool)
        end
      {% end %}

      {% for name in [:sqrt, :cbrt, :exp, :exp2, :expm1, :log, :log2, :log10, :log1p,
                      :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh,
                      :asinh, :acosh, :atanh, :rad2deg, :deg2rad] %}
        def {{ name.id }} : Tensor(Float32)
          unary({{ "na_#{name.id}" }}, Float32)
        end
      {% end %}

      def reciprocal : self
        {% if U == Float32 %}
          unary("na_reciprocal", U)
        {% else %}
          Metal.scalar(U.new(1)) / self
        {% end %}
      end

      def poly(*coefficients : Number) : self
        result = Metal.zeros(U, shape)
        coefficients.to_a.reverse_each { |value| result = result * self + value }
        result
      end

      def modf : Tuple(Tensor(Float32), Tensor(Float32))
        values = cast_to(Float32)
        integral = values.trunc
        fraction = Metal.where(values.isinf, Metal.scalar(0_f32), values - integral).copysign(values)
        {fraction, integral}
      end

      {% for name in [:ceil, :floor, :round, :rint, :trunc] %}
        def {{ name.id }} : self
          \{% if U == Float32 %}
            unary({{ "na_#{name.id}" }}, U)
          \{% else %}
            self
          \{% end %}
        end
      {% end %}

      def clip(minimum : Number? = nil, maximum : Number? = nil) : self
        if minimum && maximum && minimum > maximum
          raise ArgumentError.new("Lower bound exceeds upper bound")
        end
        result = self
        if minimum
          low = Metal.scalar(U.new(minimum))
          result = Metal.where(result.lt(low), low, result)
        end
        if maximum
          high = Metal.scalar(U.new(maximum))
          result = Metal.where(result.gt(high), high, result)
        end
        result
      end

      def close_to(other : Tensor(Float32) | Number, *, rtol : Number = 1e-5_f32,
                   atol : Number = 1e-8_f32) : Tensor(Bool)
        reference = other.is_a?(Number) ? Metal.scalar(other.to_f32) : other
        eq(reference) | (reference.isfinite & (self - reference).abs.le(reference.abs * rtol + atol))
      end

      def nearly_eq(other : Tensor(Float32) | Number, *, rtol : Number = 1e-5_f32,
                    atol : Number = 1e-8_f32) : Tensor(Bool)
        close_to(other, rtol: rtol, atol: atol)
      end

      # Casts to another Metal-supported element type on the GPU.
      def cast_to(type : V.class) : Tensor(V) forall V
        {% if U == V %}
          self
        {% elsif V <= Int %}
          Metal.launch("na_cast_integer", shape, V, [Metal.dtype(U), Metal.dtype(V)], self, checked: true)
        {% else %}
          Metal.launch("na_cast", shape, V, [Metal.dtype(U), Metal.dtype(V)], self)
        {% end %}
      end

      private def unary(kernel : String, type : V.class) : Tensor(V) forall V
        Metal.launch(kernel, shape, V, [Metal.dtype(U)], self)
      end

      private def scalar_value(value : Bool) : U
        {% if U == Bool %}
          value
        {% else %}
          U.new(value ? 1 : 0)
        {% end %}
      end

      private def scalar_value(value : Number) : U
        {% if U == Bool %}
          !value.zero?
        {% else %}
          U.new(value)
        {% end %}
      end

      private def binary(kernel : String, other : Tensor(U), type : V.class, *, checked : Bool = false) : Tensor(V) forall V
        result_shape = NArray.broadcast_shapes(@shape, other.dimensions) ||
                       raise ArgumentError.new("Cannot broadcast #{@shape} and #{other.dimensions}")
        params = [Metal.dtype(U)].concat(Metal.broadcast_layout(result_shape, @shape, other.dimensions))
        Metal.launch(kernel, result_shape, V, params, self, other, checked: checked)
      end

      private def numeric_binary(other : Tensor(U), floating : String, integer : String) : self
        {% if U == Float32 %}
          binary(floating, other, U)
        {% elsif U <= Int %}
          binary(integer, other, U, checked: true)
        {% else %}
          {{ raise "This operation requires a numeric Metal tensor" }}
        {% end %}
      end
    end

    # Math functions for GPU tensors. Results remain in Metal storage.
    module Math
      {% for name in [:sqrt, :cbrt, :exp, :exp2, :expm1, :log, :log2, :log10, :log1p,
                      :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh] %}
        def self.{{ name.id }}(source : Tensor)
          source.{{ name.id }}
        end
      {% end %}

      def self.pow(source : Tensor(Float32), exponent : Number | Tensor(Float32)) : Tensor(Float32)
        source.pow(exponent)
      end
    end
  end
end
