class NArray(T)
  private lib LibM
    fun fmod_f32 = fmodf(x : Float32, y : Float32) : Float32
    fun fmod_f64 = fmod(x : Float64, y : Float64) : Float64
  end

  {% for op in %w[& | ^ << >>] %}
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

    def {{ op.id }}(other : Number | Bool)
      map { |a| a {{ op.id }} self.class.convert(other) }
    end
  {% end %}

  def %(other : NArray(U)) forall U
    zip_map(other) { |a, b| remainder(a, b) }
  end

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

  def ~
    {% if T == Bool %}
      NArray(Bool).from_storage(@shape.dup, elements.invert)
    {% else %}
      map { |value| ~value }
    {% end %}
  end

  def **(exponent other : Number | Complex)
    map { |value| element_power(value, other) }
  end

  def **(exponent other : NArray(U)) forall U
    zip_map(other) { |a, b| element_power(a, b) }
  end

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

  def abs
    {% if T <= Int::Signed && !T.union? %}
      {% if T == Int32 && flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
        if stream_int32_unary?
          return map_bulk_unary { |output, input, count| stream_int32_abs(output, input, count) }
        end
      {% end %}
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

  {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
    @[TargetFeature("+avx2")]
    private def stream_int32_abs(output : Int32*, input : Int32*, count : Int32) : Nil
      start = 0
      if (output.address & 31) == 0
        start = count & ~31
        bytes = start.to_i64 * sizeof(Int32)
        negative = 0_i32
        asm("xorq %rax, %rax
             vpxor %ymm4, %ymm4, %ymm4
             vpxor %ymm5, %ymm5, %ymm5
             vpxor %ymm6, %ymm6, %ymm6
             vpxor %ymm7, %ymm7, %ymm7
             1:
             vpabsd ($1,%rax), %ymm0
             vpabsd 32($1,%rax), %ymm1
             vpabsd 64($1,%rax), %ymm2
             vpabsd 96($1,%rax), %ymm3
             vpor %ymm0, %ymm4, %ymm4
             vpor %ymm1, %ymm5, %ymm5
             vpor %ymm2, %ymm6, %ymm6
             vpor %ymm3, %ymm7, %ymm7
             vmovntdq %ymm0, ($2,%rax)
             vmovntdq %ymm1, 32($2,%rax)
             vmovntdq %ymm2, 64($2,%rax)
             vmovntdq %ymm3, 96($2,%rax)
             addq $$128, %rax
             cmpq $3, %rax
             jb 1b
             sfence
             vpor %ymm5, %ymm4, %ymm4
             vpor %ymm7, %ymm6, %ymm6
             vpor %ymm6, %ymm4, %ymm4
             vmovmskps %ymm4, $0"
                : "=r"(negative) : "r"(input), "r"(output), "r"(bytes)
                : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "cc", "memory" : "volatile")
        raise OverflowError.new if negative != 0
      end
      (start...count).each { |i| output[i] = input[i].abs }
    end
  {% end %}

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

  def square
    map { |value| value * value }
  end

  def reciprocal
    one = T.new(1)
    map { |value| quotient(one, value) }
  end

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
    def self.{{ name.id }}(a : NArray(T), b : NArray(T))
      a.zip_map(b) { |x, y| x {{ comparison.id }} y ? x : y }
    end
  {% end %}

  def close_to(other : NArray(U), *, rtol : Float64 = 1e-5, atol : Float64 = 1e-8) forall U
    validate_tolerance(rtol, atol)
    zip_map(other) { |a, b| approximately_equal?(a, b, rtol, atol) }
  end

  def close_to(other : Number | Complex, *, rtol : Float64 = 1e-5, atol : Float64 = 1e-8)
    validate_tolerance(rtol, atol)
    map { |a| approximately_equal?(a, other, rtol, atol) }
  end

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

  def conj
    {% if T == Complex %}
      map(&.conj)
    {% else %}
      copy
    {% end %}
  end

  def conjugate
    conj
  end

  def real
    {% if T == Complex %}
      map(&.real)
    {% else %}
      copy
    {% end %}
  end

  def imag
    {% if T == Complex %}
      map(&.imag)
    {% else %}
      self.class.zeros(@shape)
    {% end %}
  end

  def im
    imag
  end

  def arg
    map(&.phase)
  end

  def angle
    arg
  end

  # Numo-compatible spelling.
  # ameba:disable Naming/AccessorMethodName
  def set_real(other : NArray(Float64)) : self
    store(zip_map(other) { |value, real| Complex.new(real, value.imag) })
  end

  # Numo-compatible spelling.
  # ameba:disable Naming/AccessorMethodName
  def set_imag(other : NArray(Float64)) : self
    store(zip_map(other) { |value, imag| Complex.new(value.real, imag) })
  end

  def real=(value : Number)
    mutable_elements.map! { |element| Complex.new(value, element.imag) }
  end

  def imag=(value : Number)
    mutable_elements.map! { |element| Complex.new(element.real, value) }
  end

  def real=(value : NArray(Float64))
    set_real(value)
  end

  def imag=(value : NArray(Float64))
    set_imag(value)
  end

  def isnan
    map { |value| nan_value?(value) }
  end

  def isfinite
    {% if T == Complex %}
      map { |value| value.real.finite? && value.imag.finite? }
    {% else %}
      map { |value| value.finite? }
    {% end %}
  end

  def isinf
    {% if T == Complex %}
      map { |value| !!(value.real.infinite? || value.imag.infinite?) }
    {% else %}
      map { |value| !!value.infinite? }
    {% end %}
  end

  {% for method, inf in {isposinf: "Float64::INFINITY", isneginf: "-Float64::INFINITY"} %}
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

  def signbit
    map { |value| value.sign_bit < 0 }
  end

  def copysign(other : NArray(U)) forall U
    zip_map(other) { |a, b| copy_sign(a, b) }
  end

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

  def modf
    integral = trunc
    {zip_map(integral) { |a, b| ::Math.copysign(a.infinite? ? T.zero : a - b, a) }, integral}
  end

  def divmod(other : NArray(U)) forall U
    {zip_map(other) { |a, b| quotient(a, b) }, self % other}
  end

  def divmod(other : Number)
    {self / other, self % other}
  end

  def poly(*coefficients : Number | Complex)
    result = new_zeros
    coefficients.to_a.reverse_each { |value| result = result * self + value }
    result
  end

  def rad2deg
    map { |value| value * (180.0 / ::Math::PI) }
  end

  def deg2rad
    map { |value| value * (::Math::PI / 180.0) }
  end

  def format(pattern : String = "%s") : NArray(String)
    map { |value| pattern % value }
  end

  def format_to_a(pattern : String = "%s") : ::Array(String)
    format(pattern).to_a
  end

  module Math
    {% for name in %w[expm1 log1p erf erfc] %}
      def self.{{ name.id }}(array : NArray)
        array.map { |value| ::Math.{{ name.id }}(value) }
      end
    {% end %}

    {% for name in %w[asinh acosh atanh exp2 exp10 log2 cbrt sinc] %}
      def self.{{ name.id }}(array : NArray)
        array.map { |value| ScalarMath.{{ name.id }}(value) }
      end
    {% end %}

    {% for name in %w[atan2 hypot ldexp] %}
      def self.{{ name.id }}(a : NArray, b : NArray)
        a.zip_map(b) { |x, y| ScalarMath.{{ name.id }}(x, y) }
      end

      def self.{{ name.id }}(a : NArray, b : Number)
        a.map { |x| ScalarMath.{{ name.id }}(x, b) }
      end
    {% end %}

    def self.frexp(array : NArray)
      pairs = array.map { |value| ::Math.frexp(value) }
      {pairs.map(&.[0]), pairs.map(&.[1])}
    end
  end
end
