class NArray(T)
  module Math
    private module ScalarMath
      {% for name in %w[sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp exp2 log log2 log10 sqrt cbrt] %}
        def self.{{ name.id }}(value : Float32 | Float64)
          ::Math.{{ name.id }}(value)
        end

        def self.{{ name.id }}(value)
          ::Math.{{ name.id }}(value.to_f)
        end
      {% end %}

      {% for name in %w[exp log log2 log10] %}
        def self.{{ name.id }}(value : Complex) : Complex
          ::Math.{{ name.id }}(value)
        end
      {% end %}

      {% for name in %w[atan2 hypot ldexp] %}
        def self.{{ name.id }}(left : Float32, right : Float32 | Int) : Float32
          ::Math.{{ name.id }}(left, {% if name == "ldexp" %} right.to_i32 {% else %} right.to_f32 {% end %})
        end

        def self.{{ name.id }}(left : Int, right : Float32) : Float32
          {{ name.id }}(left.to_f32, right)
        end

        def self.{{ name.id }}(left, right)
          ::Math.{{ name.id }}(left, right)
        end
      {% end %}

      def self.pow(value : Float32, power : Number) : Float32
        value ** power
      end

      def self.pow(value : Complex, power : Number) : Complex
        return Complex.new(1) if power.zero?
        return value * value if power == 2
        exp(log(value) * power)
      end

      def self.pow(value, power : Number) : Float64
        value.to_f ** power
      end

      def self.exp10(value : Float32) : Float32
        10_f32 ** value
      end

      def self.exp10(value : Complex) : Complex
        exp(value * ::Math::LOG10)
      end

      def self.exp10(value) : Float64
        10.0 ** value
      end

      def self.exp2(value : Complex) : Complex
        exp(value * ::Math::LOG2)
      end

      def self.sinc(value : Float32) : Float32
        value.zero? ? 1_f32 : sin(value) / value
      end

      def self.sinc(value : Complex) : Complex
        value.zero? ? Complex.new(1) : sin(value) / value
      end

      def self.sinc(value) : Float64
        value.zero? ? 1.0 : sin(value) / value
      end

      def self.sqrt(value : Complex) : Complex
        root = ::Math.sqrt(value)
        Complex.new(root.real, ::Math.copysign(root.imag, value.imag))
      end

      def self.cbrt(value : Complex) : Complex
        return value if value.zero?
        radius = ::Math.cbrt(value.abs)
        if radius.infinite? && value.real.finite? && value.imag.finite?
          radius = ::Math.exp((log_twice_magnitude(value.real, value.imag) - ::Math::LOG2) / 3)
        end
        angle = value.phase / 3
        Complex.new(radius * ::Math.cos(angle), radius * ::Math.sin(angle))
      end

      def self.sin(value : Complex) : Complex
        Complex.new(
          ::Math.sin(value.real) * ::Math.cosh(value.imag),
          ::Math.cos(value.real) * ::Math.sinh(value.imag)
        )
      end

      def self.cos(value : Complex) : Complex
        Complex.new(
          ::Math.cos(value.real) * ::Math.cosh(value.imag),
          -::Math.sin(value.real) * ::Math.sinh(value.imag)
        )
      end

      def self.sinh(value : Complex) : Complex
        Complex.new(
          ::Math.sinh(value.real) * ::Math.cos(value.imag),
          ::Math.cosh(value.real) * ::Math.sin(value.imag)
        )
      end

      def self.cosh(value : Complex) : Complex
        Complex.new(
          ::Math.cosh(value.real) * ::Math.cos(value.imag),
          ::Math.sinh(value.real) * ::Math.sin(value.imag)
        )
      end

      def self.tan(value : Complex) : Complex
        result = tanh(Complex.new(-value.imag, value.real))
        Complex.new(result.imag, -result.real)
      end

      def self.tanh(value : Complex) : Complex
        x, y = value.real, value.imag
        sine, cosine = ::Math.sin(y), ::Math.cos(y)
        if x.abs < 1.0
          sinh = ::Math.sinh(x)
          denominator = sinh * sinh + cosine * cosine
          return Complex.new(sinh * ::Math.cosh(x) / denominator, sine * cosine / denominator)
        end

        # Scale by exp(-2 |x|) to keep the denominator finite for large real parts.
        decay = ::Math.exp(-2 * x.abs)
        difference = 1 - decay
        denominator = difference * difference + 4 * decay * cosine * cosine
        real = ::Math.copysign((1 - decay * decay) / denominator, x)
        Complex.new(real, 4 * decay * sine * cosine / denominator)
      end

      def self.asin(value : Complex) : Complex
        sine, _, magnitude = inverse_angles(value)
        Complex.new(sine, ::Math.copysign(magnitude, value.imag))
      end

      def self.acos(value : Complex) : Complex
        _, cosine, magnitude = inverse_angles(value)
        Complex.new(cosine, ::Math.copysign(magnitude, -value.imag))
      end

      def self.atan(value : Complex) : Complex
        result = atanh(Complex.new(-value.imag, value.real))
        Complex.new(result.imag, -result.real)
      end

      def self.asinh(value : Complex) : Complex
        result = asin(Complex.new(-value.imag, value.real))
        Complex.new(result.imag, -result.real)
      end

      def self.acosh(value : Complex) : Complex
        _, cosine, magnitude = inverse_angles(value)
        Complex.new(magnitude, ::Math.copysign(cosine, value.imag))
      end

      def self.atanh(value : Complex) : Complex
        x, y = value.real, value.imag
        abs_x, abs_y = x.abs, y.abs
        scale = {abs_x, abs_y}.max
        if scale > 1e150
          scaled_x, scaled_y = abs_x / scale, abs_y / scale
          real = scale.infinite? ? 0.0 : (scaled_x / (scaled_x * scaled_x + scaled_y * scaled_y)) / scale
          return Complex.new(::Math.copysign(real, x), ::Math.copysign(::Math::PI / 2, y))
        end

        lower = ::Math.hypot(1 - abs_x, abs_y)
        magnitude = if lower < 1e-150
                      0.5 * (::Math.log(::Math.hypot(1 + abs_x, abs_y)) - ::Math.log(lower))
                    else
                      0.25 * ::Math.log1p((4 * abs_x / lower) / lower)
                    end
        angle = 0.5 * ::Math.atan2(2 * y, (1 - abs_x) * (1 + abs_x) - y * y)
        Complex.new(::Math.copysign(magnitude, x), angle)
      end

      # Use the half-sum of the distances to ±1 (DLMF 4.23.34–37).
      # Compute its small differences before rounding the half-sum to |x| or 1.
      private def self.inverse_angles(value : Complex) : {Float64, Float64, Float64}
        x, y = value.real, value.imag.abs
        abs_x = x.abs
        if {abs_x, y}.max > 1e150
          return {::Math.atan2(x, y), ::Math.atan2(y, x), log_twice_magnitude(x, y)}
        end

        left, right = abs_x + 1, (abs_x - 1).abs
        left_distance, right_distance = ::Math.hypot(left, y), ::Math.hypot(right, y)
        average = 0.5 * (left_distance + right_distance)
        correction_root = if y.zero?
                            0.0
                          else
                            correction = 0.5 * (y / (left_distance + left) + y / (right_distance + right))
                            ::Math.sqrt(y) * ::Math.sqrt(correction)
                          end

        height = ::Math.sqrt(average + abs_x) * ::Math.hypot(::Math.sqrt({1 - abs_x, 0.0}.max), correction_root)
        root = ::Math.hypot(::Math.sqrt({abs_x - 1, 0.0}.max), correction_root)
        distance = root * root
        magnitude = distance <= 0.5 ? ::Math.log1p(distance + root * ::Math.sqrt(2 + distance)) : ::Math.acosh(average)
        {::Math.atan2(x, height), ::Math.atan2(height, x), magnitude}
      end

      private def self.log_twice_magnitude(x : Float64, y : Float64) : Float64
        scale = {x.abs, y.abs}.max
        return Float64::INFINITY if scale.infinite?
        ::Math.log(scale) + ::Math.log(2 * ::Math.hypot(x / scale, y / scale))
      end
    end
  end
end
