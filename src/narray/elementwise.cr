class NArray(T)
  private lib LibM
    fun fmod_f32 = fmodf(x : Float32, y : Float32) : Float32
    fun fmod_f64 = fmod(x : Float64, y : Float64) : Float64
  end

  {% for op in %w[& | ^ << >>] %}
    {% title, array_result, scalar_result = {
         "&":  {"AND".id, "[0, 2]".id, "[0, 2]".id},
         "|":  {"OR".id, "[3, 6]".id, "[3, 6]".id},
         "^":  {"XOR".id, "[3, 4]".id, "[3, 4]".id},
         "<<": {"left shift".id, "[4, 24]".id, "[4, 24]".id},
         ">>": {"right shift".id, "[0, 1]".id, "[0, 1]".id},
       }[op.id.symbolize] %}
    # Applies {{ title }} to pairs of elements after broadcasting the arrays.
    #
    # ```crystal
    # a = NArray(Int32)[1, 6]
    # b = NArray(Int32)[2, 2]
    # (a {{ op.id }} b).to_a # => {{ array_result }}
    # ```
    def {{ op.id }}(other : NArray(U)) forall U
      {% if op == "&" || op == "|" || op == "^" %}
        \{% if T == Bool && U == Bool %}
          if @shape == other.dimensions
            result = elements.combine(other.elements) { |left, right| left {{ op.id }} right }
            return NArray(Bool).from_storage(@shape.dup, result)
          end
        \{% end %}
      {% end %}
      zip_map(other) { |a, b| a {{ op.id }} b }
    end

    # Applies {{ title }} between each element and the same scalar.
    #
    # ```crystal
    # a = NArray(Int32)[1, 6]
    # (a {{ op.id }} 2).to_a # => {{ scalar_result }}
    # ```
    def {{ op.id }}(other : Number | Bool)
      map { |a| a {{ op.id }} self.class.convert(other) }
    end
  {% end %}

  # Returns element-wise remainders after broadcasting. The remainder has the sign of the dividend.
  #
  # ```
  # a = NArray(Int32)[-7, 7]
  # (a % NArray(Int32)[3, 4]).to_a # => [-1, 3]
  # ```
  def %(other : NArray(U)) forall U
    zip_map(other) { |a, b| remainder(a, b) }
  end

  # Returns the remainder of each element divided by *other*.
  #
  # ```
  # (NArray(Int32)[-7, 7] % 3).to_a # => [-1, 1]
  # ```
  def %(other : Number)
    map { |a| remainder(a, other) }
  end

  private def remainder(a : Int, b : Int)
    a.remainder(b)
  end

  private def remainder(a : Float32, b : Float32)
    LibM.fmod_f32(a, b)
  end

  private def remainder(a, b)
    LibM.fmod_f64(a.to_f64, b.to_f64)
  end

  # Inverts the bits of each integer or the truth value of each boolean.
  #
  # ```
  # (~NArray(Bool)[true, false]).to_a # => [false, true]
  # ```
  def ~
    {% if T == Bool %}
      NArray(Bool).from_storage(@shape.dup, elements.invert)
    {% else %}
      map { |value| ~value }
    {% end %}
  end

  # Raises each element to the same scalar *exponent*.
  #
  # ```
  # (NArray(Int32)[2, 3] ** 2).to_a # => [4, 9]
  # ```
  def **(exponent other : Number | Complex)
    map { |value| element_power(value, other) }
  end

  # Broadcasts an array of exponents and raises each element to its corresponding power.
  #
  # ```
  # a = NArray(Int32)[2, 3]
  # (a ** NArray(Int32)[3, 2]).to_a # => [8, 9]
  # ```
  def **(exponent other : NArray(U)) forall U
    zip_map(other) { |a, b| element_power(a, b) }
  end

  # Raises elements to a power, like the `**` operator.
  #
  # ```
  # NArray(Int32)[2, 3].pow(3).to_a # => [8, 27]
  # ```
  def pow(exponent)
    self ** exponent
  end

  private def element_power(value, exponent)
    {% if T == Complex %}
      return Complex.new(1) if exponent.zero?
      ::Math.exp(::Math.log(value) * exponent)
    {% else %}
      value ** exponent
    {% end %}
  end

  # Returns the absolute value of each element. For complex values, returns the magnitude.
  #
  # ```
  # NArray(Int32)[-3, 0, 2].abs.to_a            # => [3, 0, 2]
  # NArray(Complex)[Complex.new(3, 4)].abs.to_a # => [5.0]
  # ```
  def abs
    {% if T <= Int::Signed && !T.union? %}
      signs = T.zero
      result = map_unary do |value|
        absolute = value < 0 ? T.zero &- value : value
        signs |= absolute
        absolute
      end
      raise OverflowError.new if signs < 0
      result
    {% else %}
      map_unary(&.abs)
    {% end %}
  end

  # Returns the sign of each value. For complex elements, the real and imaginary signs are computed separately.
  #
  # ```
  # NArray(Float64)[-3, 0, 2].sign.to_a # => [-1.0, 0.0, 1.0]
  # ```
  def sign
    {% if T == Complex %}
      map { |value| Complex.new(real_sign(value.real), real_sign(value.imag)) }
    {% else %}
      map { |value| real_sign(value) }
    {% end %}
  end

  private def real_sign(value : Float)
    value.nan? ? value : value.class.new(value.sign)
  end

  private def real_sign(value)
    value.class.new(value.sign)
  end

  {% for name, method in {floor: "floor", ceil: "ceil", trunc: "trunc",
                          round: "round_away", rint: "round_even"} %}
    {% description, result = {
         floor: {"Rounds each element down.".id, "[-2.0, 2.0]".id},
         ceil:  {"Rounds each element up.".id, "[-1.0, 3.0]".id},
         trunc: {"Truncates each element toward zero.".id, "[-1.0, 2.0]".id},
         round: {"Rounds to the nearest integer value, with ties away from zero.".id, "[-2.0, 3.0]".id},
         rint:  {"Rounds to the nearest integer value, with ties going to the even value.".id, "[-2.0, 2.0]".id},
       }[name] %}
    # {{ description }}
    #
    # ```crystal
    # NArray(Float64)[-1.5, 2.5].{{ name.id }}.to_a # => {{ result }}
    # ```
    def {{ name.id }}
      map { |value| apply_round(value) { |x| x.{{ method.id }} } }
    end
  {% end %}

  private def apply_round(value : Complex, &)
    Complex.new(yield(value.real), yield(value.imag))
  end

  private def apply_round(value, &)
    yield value
  end

  # Multiplies each element by itself.
  #
  # ```
  # NArray(Int32)[-3, 2].square.to_a # => [9, 4]
  # ```
  def square
    map { |value| value * value }
  end

  # Divides one by each element. For integer arrays, division truncates toward zero.
  #
  # ```
  # NArray(Float64)[2, -4].reciprocal.to_a # => [0.5, -0.25]
  # ```
  def reciprocal
    one = T.new(1)
    map { |value| quotient(one, value) }
  end

  # Clamps values to optional lower and upper bounds. A missing bound leaves that side open.
  #
  # ```
  # NArray(Int32)[-2, 1, 8].clip(0, 5).to_a # => [0, 1, 5]
  # ```
  def clip(minimum : Number? = nil, maximum : Number? = nil) : NArray(T)
    if minimum && maximum && minimum > maximum
      raise ArgumentError.new("Lower bound exceeds upper bound")
    end
    low = minimum.try { |value| T.new(value) }
    high = maximum.try { |value| T.new(value) }
    map do |value|
      value = low if low && value < low
      value = high if high && value > high
      value
    end
  end

  {% for name, comparison in {minimum: "<", maximum: ">"} %}
    {% result = name == :minimum ? "[1, 2]".id : "[3, 4]".id %}
    # Finds the element-wise {{ name.id }} of two broadcast-compatible arrays.
    #
    # ```crystal
    # a = NArray(Int32)[1, 4]
    # b = NArray(Int32)[3, 2]
    # NArray(Int32).{{ name.id }}(a, b).to_a # => {{ result }}
    # ```
    def self.{{ name.id }}(a : NArray(T), b : NArray(T))
      a.zip_map(b) { |x, y| x {{ comparison.id }} y ? x : y }
    end
  {% end %}

  # Broadcasts *other* and returns a boolean mask indicating where the values agree within the tolerances.
  #
  # ```
  # a = NArray(Float64)[1.0001, 2.1]
  # a.close_to(NArray(Float64)[1, 2], atol: 0.001).to_a # => [true, false]
  # ```
  def close_to(other : NArray(U), *, rtol : Float64 = 1e-5, atol : Float64 = 1e-8) forall U
    validate_tolerance(rtol, atol)
    zip_map(other) { |a, b| approximately_equal?(a, b, rtol, atol) }
  end

  # Compares each element with a scalar. A difference up to `atol + rtol * other.abs` is allowed.
  #
  # ```
  # a = NArray(Float64)[0.99, 1.02]
  # a.close_to(1.0, rtol: 0.0, atol: 0.015).to_a # => [true, false]
  # ```
  def close_to(other : Number | Complex, *, rtol : Float64 = 1e-5, atol : Float64 = 1e-8)
    validate_tolerance(rtol, atol)
    map { |a| approximately_equal?(a, other, rtol, atol) }
  end

  # Returns a mask of approximately equal values, like `#close_to`.
  #
  # ```
  # NArray(Float64)[1, 3].nearly_eq(1.0).to_a # => [true, false]
  # ```
  def nearly_eq(other, *, rtol : Float64 = 1e-5, atol : Float64 = 1e-8)
    close_to(other, rtol: rtol, atol: atol)
  end

  private def validate_tolerance(rtol, atol)
    raise ArgumentError.new("Tolerances must be finite and nonnegative") unless rtol.finite? && atol.finite? && rtol >= 0 && atol >= 0
  end

  private def approximately_equal?(a, b, rtol, atol)
    return true if a == b
    difference = (a - b).abs
    difference.finite? && difference <= atol + rtol * b.abs
  end

  # Returns the complex conjugate of each element. For real values this is a copy of the receiver.
  #
  # ```
  # NArray(Complex)[Complex.new(2, 3)].conj[0] # => Complex.new(2, -3)
  # ```
  def conj
    {% if T == Complex %}
      map(&.conj)
    {% else %}
      copy
    {% end %}
  end

  # Returns the complex conjugate of each element, like `#conj`.
  #
  # ```
  # NArray(Complex)[Complex.new(2, -3)].conjugate[0] # => Complex.new(2, 3)
  # ```
  def conjugate
    conj
  end

  # Returns the real part of each element. A real array returns an independent copy.
  #
  # ```
  # NArray(Complex)[Complex.new(2, 3)].real.to_a # => [2.0]
  # ```
  def real
    {% if T == Complex %}
      map(&.real)
    {% else %}
      copy
    {% end %}
  end

  # Returns the imaginary part of each element. Real arrays produce zeros.
  #
  # ```
  # NArray(Complex)[Complex.new(2, 3)].imag.to_a # => [3.0]
  # ```
  def imag
    {% if T == Complex %}
      map(&.imag)
    {% else %}
      self.class.zeros(@shape)
    {% end %}
  end

  # Returns the imaginary part of each element, like `#imag`.
  #
  # ```
  # NArray(Complex)[Complex.new(2, -3)].im.to_a # => [-3.0]
  # ```
  def im
    imag
  end

  # Returns the phase angle of each value in radians.
  #
  # ```
  # NArray(Complex)[Complex.new(0, 2)].arg[0] # => Math::PI / 2
  # ```
  def arg
    map(&.phase)
  end

  # Returns the phase angle in radians, like `#arg`.
  #
  # ```
  # NArray(Complex)[Complex.new(2, 0)].angle.to_a # => [0.0]
  # ```
  def angle
    arg
  end

  # Numo-compatible spelling.
  # Replaces the real components in a complex array, broadcasting the input to the receiver's shape.
  #
  # ```
  # a = NArray(Complex)[Complex.new(1, 2), Complex.new(3, 4)]
  # a.set_real(NArray(Float64)[8])
  # a.to_a # => [Complex.new(8, 2), Complex.new(8, 4)]
  # ```
  def set_real(other : NArray(Float64)) : self # ameba:disable Naming/AccessorMethodName
    store(zip_map(other) { |value, real| Complex.new(real, value.imag) })
  end

  # Numo-compatible spelling.
  # Replaces the imaginary components in a complex array, broadcasting the input to the receiver's shape.
  #
  # ```
  # a = NArray(Complex)[Complex.new(1, 2), Complex.new(3, 4)]
  # a.set_imag(NArray(Float64)[8, 9])
  # a.to_a # => [Complex.new(1, 8), Complex.new(3, 9)]
  # ```
  def set_imag(other : NArray(Float64)) : self # ameba:disable Naming/AccessorMethodName
    store(zip_map(other) { |value, imag| Complex.new(value.real, imag) })
  end

  # Assigns the same real component to every complex element.
  #
  # ```
  # a = NArray(Complex)[Complex.new(1, 2)]
  # a.real = 5
  # a[0] # => Complex.new(5, 2)
  # ```
  def real=(value : Number)
    mutable_elements.map! { |element| Complex.new(value, element.imag) }
  end

  # Assigns the same imaginary component to every complex element.
  #
  # ```
  # a = NArray(Complex)[Complex.new(1, 2)]
  # a.imag = 5
  # a[0] # => Complex.new(1, 5)
  # ```
  def imag=(value : Number)
    mutable_elements.map! { |element| Complex.new(element.real, value) }
  end

  # Assigns real components from an array, like `#set_real`.
  #
  # ```
  # a = NArray(Complex)[Complex.new(1, 2)]
  # a.real = NArray(Float64)[9]
  # a[0] # => Complex.new(9, 2)
  # ```
  def real=(value : NArray(Float64))
    set_real(value)
  end

  # Assigns imaginary components from an array, like `#set_imag`.
  #
  # ```
  # a = NArray(Complex)[Complex.new(1, 2)]
  # a.imag = NArray(Float64)[9]
  # a[0] # => Complex.new(1, 9)
  # ```
  def imag=(value : NArray(Float64))
    set_imag(value)
  end

  # Returns a boolean mask identifying NaNs.
  #
  # ```
  # NArray(Float64)[1.0, Float64::NAN].isnan.to_a # => [false, true]
  # ```
  def isnan
    map { |value| nan_value?(value) }
  end

  # Returns a boolean mask identifying finite elements. Both components must be finite for complex values.
  #
  # ```
  # NArray(Float64)[1.0, Float64::NAN, Float64::INFINITY].isfinite.to_a # => [true, false, false]
  # ```
  def isfinite
    {% if T == Complex %}
      map { |value| value.real.finite? && value.imag.finite? }
    {% else %}
      map { |value| value.finite? }
    {% end %}
  end

  # Returns a boolean mask identifying positive or negative infinities.
  #
  # ```
  # NArray(Float64)[-Float64::INFINITY, 2.0, Float64::NAN].isinf.to_a # => [true, false, false]
  # ```
  def isinf
    {% if T == Complex %}
      map { |value| !!(value.real.infinite? || value.imag.infinite?) }
    {% else %}
      map { |value| !!value.infinite? }
    {% end %}
  end

  {% for method, inf in {isposinf: "Float64::INFINITY", isneginf: "-Float64::INFINITY"} %}
    {% sign, result = method == :isposinf ? {"positive".id, "[false, true, false]".id} : {"negative".id, "[true, false, false]".id} %}
    # Returns a boolean mask identifying {{ sign }} infinities.
    #
    # ```crystal
    # a = NArray(Float64)[-Float64::INFINITY, Float64::INFINITY, 0.0]
    # a.{{ method.id }}.to_a # => {{ result }}
    # ```
    def {{ method.id }}
      map { |value| has_infinity?(value, {{ inf.id }}) }
    end
  {% end %}

  private def has_infinity?(value : Complex, infinity)
    value.real == infinity || value.imag == infinity
  end

  private def has_infinity?(value, infinity)
    value == infinity
  end

  # Tests each element's sign bit. Negative zero has its sign bit set.
  #
  # ```
  # NArray(Float64)[-2.0, -0.0, 0.0, 1.0].signbit.to_a # => [true, true, false, false]
  # ```
  def signbit
    map do |value|
      if value.responds_to?(:sign_bit)
        value.sign_bit < 0
      else
        # Older Crystal versions lack Float#sign_bit.
        ::Math.copysign(1.0, value) < 0
      end
    end
  end

  # Combines the magnitudes of the receiver with the signs of a broadcast array.
  #
  # ```
  # a = NArray(Float64)[-2, 3]
  # a.copysign(NArray(Float64)[1, -1]).to_a # => [2.0, -3.0]
  # ```
  def copysign(other : NArray(U)) forall U
    zip_map(other) { |a, b| copy_sign(a, b) }
  end

  # Gives each element the sign of *other* while keeping its magnitude.
  #
  # ```
  # NArray(Float64)[-2, 3].copysign(-1).to_a # => [-2.0, -3.0]
  # ```
  def copysign(other : Number | Complex)
    map { |a| copy_sign(a, other) }
  end

  private def copy_sign(value : Complex, sign)
    sign = Complex.new(sign)
    Complex.new(::Math.copysign(value.real, sign.real), ::Math.copysign(value.imag, sign.imag))
  end

  private def copy_sign(value, sign)
    ::Math.copysign(value, sign)
  end

  # Splits each value into fractional and integral parts and returns those two arrays in that order.
  #
  # ```
  # fractional, integral = NArray(Float64)[-2.25, 3.5].modf
  # fractional.to_a # => [-0.25, 0.5]
  # integral.to_a   # => [-2.0, 3.0]
  # ```
  def modf
    integral = trunc
    {zip_map(integral) { |a, b| ::Math.copysign(a.infinite? ? T.zero : a - b, a) }, integral}
  end

  # Returns the quotients and remainders for a broadcast array of divisors.
  #
  # ```
  # q, r = NArray(Int32)[-7, 7].divmod(NArray(Int32)[3, 4])
  # q.to_a # => [-2, 1]
  # r.to_a # => [-1, 3]
  # ```
  def divmod(other : NArray(U)) forall U
    {zip_map(other) { |a, b| quotient(a, b) }, self % other}
  end

  # Returns the quotients and remainders for a scalar divisor.
  #
  # ```
  # q, r = NArray(Int32)[-7, 7].divmod(3)
  # q.to_a # => [-2, 2]
  # r.to_a # => [-1, 1]
  # ```
  def divmod(other : Number)
    {self / other, self % other}
  end

  # Evaluates a polynomial at each element. Supply coefficients from constant term to highest power.
  #
  # ```
  # NArray(Int32)[0, 1, 2].poly(1, 2, 3).to_a # => [1, 6, 17]
  # ```
  def poly(*coefficients : Number | Complex)
    result = new_zeros
    coefficients.to_a.reverse_each { |value| result = result * self + value }
    result
  end

  # Converts angles from radians to degrees.
  #
  # ```
  # NArray(Float64)[0, Math::PI / 2].rad2deg.to_a # => [0.0, 90.0]
  # ```
  def rad2deg
    map { |value| value * (180.0 / ::Math::PI) }
  end

  # Converts angles from degrees to radians.
  #
  # ```
  # NArray(Float64)[0, 180].deg2rad.to_a # => [0.0, Math::PI]
  # ```
  def deg2rad
    map { |value| value * (::Math::PI / 180.0) }
  end

  # Formats each element with a Crystal format string and preserves the array shape.
  #
  # ```
  # a = NArray(Float64)[[1.25, 2.5], [3.75, 4.0]]
  # a.format("%.2f").to_a(Array(Array(String))) # => [["1.25", "2.50"], ["3.75", "4.00"]]
  # ```
  def format(pattern : String = "%s") : NArray(String)
    map { |value| pattern % value }
  end

  # Formats each element and returns a flat Crystal array of strings.
  #
  # ```
  # NArray(Int32)[2, 15].format_to_a("%03d") # => ["002", "015"]
  # ```
  def format_to_a(pattern : String = "%s") : ::Array(String)
    format(pattern).to_a
  end

  module Math
    {% for name in %w[expm1 log1p erf erfc] %}
      {% description, value, result = {
           expm1: {"Computes exp(x) minus one, including for values close to zero.".id, "1.0".id, "1.7183".id},
           log1p: {"Computes the natural logarithm of one plus each element.".id, "1.0".id, "0.6931".id},
           erf:   {"Computes the Gaussian error function.".id, "1.0".id, "0.8427".id},
           erfc:  {"Computes the complementary error function.".id, "1.0".id, "0.1573".id},
         }[name.id.symbolize] %}
      # {{ description }}
      #
      # ```crystal
      # a = NArray(Float64)[{{ value }}]
      # NArray::Math.{{ name.id }}(a)[0].round(4) # => {{ result }}
      # ```
      def self.{{ name.id }}(array : NArray)
        array.map { |value| ::Math.{{ name.id }}(value) }
      end
    {% end %}

    {% for name in %w[asinh acosh atanh exp2 exp10 log2 cbrt sinc] %}
      {% description, value, result = {
           asinh: {"Computes the inverse hyperbolic sine.".id, "1.0".id, "0.8814".id},
           acosh: {"Computes the inverse hyperbolic cosine.".id, "2.0".id, "1.3170".id},
           atanh: {"Computes the inverse hyperbolic tangent.".id, "0.5".id, "0.5493".id},
           exp2:  {"Raises two to the power of each element.".id, "3.0".id, "8.0".id},
           exp10: {"Raises ten to the power of each element.".id, "2.0".id, "100.0".id},
           log2:  {"Computes the base-two logarithm of each element.".id, "8.0".id, "3.0".id},
           cbrt:  {"Computes the cube root of each element.".id, "8.0".id, "2.0".id},
           sinc:  {"Computes sin(x) / x with the value at zero defined as one.".id, "0.0".id, "1.0".id},
         }[name.id.symbolize] %}
      # {{ description }}
      #
      # ```crystal
      # a = NArray(Float64)[{{ value }}]
      # NArray::Math.{{ name.id }}(a)[0].round(4) # => {{ result }}
      # ```
      def self.{{ name.id }}(array : NArray)
        array.map { |value| ScalarMath.{{ name.id }}(value) }
      end
    {% end %}

    {% for name in %w[atan2 hypot ldexp] %}
      {% description, left, second, scalar, array_result, scalar_result = {
           atan2: {"Computes the angle of (x, y) in radians from the arguments y and x.".id, "[0.0, 1.0]".id, "[-1.0, 0.0]".id, "1.0".id, "[3.1416, 1.5708]".id, "[0.0, 0.7854]".id},
           hypot: {"Computes the Euclidean length from two components.".id, "[3.0, 0.0]".id, "[4.0, 5.0]".id, "4.0".id, "[5.0, 5.0]".id, "[5.0, 4.0]".id},
           ldexp: {"Scales a value by two raised to an integer exponent.".id, "[0.5, 1.0]".id, "[3, 2]".id, "3".id, "[4.0, 4.0]".id, "[4.0, 8.0]".id},
         }[name.id.symbolize] %}
      # {{ description }} The operands broadcast to the result shape.
      #
      # ```crystal
      # a = NArray(Float64){{ left }}
      # b = NArray({{ name == "ldexp" ? "Int32".id : "Float64".id }}){{ second }}
      # NArray::Math.{{ name.id }}(a, b).map { |x| x.round(4) }.to_a # => {{ array_result }}
      # ```
      def self.{{ name.id }}(a : NArray, b : NArray)
        a.zip_map(b) { |x, y| ScalarMath.{{ name.id }}(x, y) }
      end

      # {{ description }} The second argument applies to every element.
      #
      # ```crystal
      # a = NArray(Float64){{ left }}
      # NArray::Math.{{ name.id }}(a, {{ scalar }}).map { |x| x.round(4) }.to_a # => {{ scalar_result }}
      # ```
      def self.{{ name.id }}(a : NArray, b : Number)
        a.map { |x| ScalarMath.{{ name.id }}(x, b) }
      end
    {% end %}

    # Splits each value into a fraction and an integer exponent of two. The two arrays reconstruct the input through `.ldexp`.
    #
    # ```
    # a = NArray(Float64)[0.5, 8.0]
    # fraction, exponent = NArray::Math.frexp(a)
    # fraction.to_a                               # => [0.5, 0.5]
    # exponent.to_a                               # => [0, 4]
    # NArray::Math.ldexp(fraction, exponent).to_a # => [0.5, 8.0]
    # ```
    def self.frexp(array : NArray)
      pairs = array.map { |value| ::Math.frexp(value) }
      {pairs.map(&.[0]), pairs.map(&.[1])}
    end
  end
end
