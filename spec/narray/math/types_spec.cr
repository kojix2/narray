require "../../spec_helper"

describe NArray::Math do
  it "preserves square-root results for large projected arrays and their tails" do
    {% for precision in [32, 64] %}
      samples = [Float{{precision}}::NAN, Float{{precision}}::INFINITY, -Float{{precision}}::INFINITY,
                 -1_f{{precision}}, -0_f{{precision}}, 0_f{{precision}}, 2_f{{precision}}, 15_f{{precision}}]
      source = NArray(Float{{precision}}).new([17, 19], Array.new(17 * 19) { |i| samples[i % samples.size] })
      input = source.transpose
      expected = input.data.map { |value| ::Math.sqrt(value) }
      result = NArray::Math.sqrt(source.transpose)
      result.shape.should eq([19, 17])
      result.data.zip(expected).each do |found, scalar|
        if scalar.nan?
          found.nan?.should be_true
        else
          found.unsafe_as(UInt{{precision}}).should eq(scalar.unsafe_as(UInt{{precision}}))
        end
      end
    {% end %}
  end

  it "keeps bulk sin and exp accurate for edge values and transposed tails" do
    {% for type, bits in {Float32 => UInt32, Float64 => UInt64} %}
      edge = [
        {{type}}::NAN, {{type}}::INFINITY, -{{type}}::INFINITY,
        {{type}}.new(0.0), {{type}}.new(-0.0), {{bits}}.new(1).unsafe_as({{type}}),
      ]
      data = Array({{type}}).new(17 * 19) do |i|
        i < edge.size ? edge[i] : {{type}}.new((i - 161) * 6.25)
      end
      input = NArray({{type}}).new([17, 19], data).transpose
      sine = NArray::Math.sin(input)
      exponential = NArray::Math.exp(input)
      sine.shape.should eq([19, 17])
      exponential.shape.should eq([19, 17])
      [sine.data, exponential.data].zip([
        input.data.map { |v| ::Math.sin(v) },
        input.data.map { |v| ::Math.exp(v) },
      ]).each do |actual, expected|
        actual.zip(expected).each do |a, b|
          if b.nan?
            a.nan?.should be_true
          elsif b.infinite? || b.zero?
            a.unsafe_as({{bits}}).should eq(b.unsafe_as({{bits}}))
          else
            x, y = a.unsafe_as({{bits}}), b.unsafe_as({{bits}})
            (x < y ? y - x : x - y).should be <= 5
          end
        end
      end
    {% end %}
  end

  it "preserves Float64 values and shape through square root and scalar addition" do
    values = Array(Float64).new(18) { |i| i.to_f64 ** 2 } + [-0.0, -1.0, Float64::INFINITY]
    input = NArray(Float64).new([3, 7], values)
    roots = NArray::Math.sqrt(input)
    sum = input + 0.75

    roots.shape.should eq([3, 7])
    sum.shape.should eq([3, 7])
    roots.data.first(18).should eq(Array(Float64).new(18, &.to_f64))
    Math.copysign(1.0, roots[18]).should eq(-1.0)
    roots[19].nan?.should be_true
    roots[20].should eq(Float64::INFINITY)
    sum.data.should eq(values.map { |value| value + 0.75 })
    input.data.should eq(values)
  end

  it "casts signed Int32 values to Float64 without rounding or dropping the tail" do
    values = Array(Int32).new(17) { |i| 16_777_217 + i } + [Int32::MIN, -16_777_217, 0, Int32::MAX]
    converted = NArray(Int32).new([3, 7], values).cast_to(Float64)

    converted.shape.should eq([3, 7])
    converted.data.should eq(values.map(&.to_f64))
    NArray(Int32).zeros(0, 7).cast_to(Float64).shape.should eq([0, 7])
    NArray(Int32).cast(Int32::MIN).cast_to(Float64).extract.should eq(Int32::MIN.to_f64)
  end

  it "preserves the shape and Float32 type in unary math functions" do
    values = NArray(Float32)[[0.25_f32, 0.5_f32], [1_f32, 2_f32]]
    {% for name in %w[sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp exp2 exp10 expm1 log log2 log10 log1p sqrt cbrt sinc erf erfc] %}
      result = NArray::Math.{{ name.id }}(values)
      result.should be_a(NArray(Float32))
      result.shape.should eq([2, 2])
    {% end %}

    result = NArray::Math.sin(values)
    result[0].should eq(Math.sin(0.25_f32))
    NArray::Math.sin!(values).should be(values)
    values.data.should eq(result.data)
    NArray::Math.sin(NArray(Int32)[1]).should be_a(NArray(Float64))
  end

  it "preserves Float32 through power, decomposition, and binary operations" do
    values = NArray(Float32)[[2], [4]]
    exponents = NArray(Int32)[1, 2]

    powered = NArray::Math.pow(values, 2)
    powered.should be_a(NArray(Float32))
    powered.data.should eq([4_f32, 16_f32])

    scaled = NArray::Math.ldexp(values, exponents)
    scaled.should be_a(NArray(Float32))
    scaled.shape.should eq([2, 2])
    scaled.data.should eq([4_f32, 8_f32, 8_f32, 16_f32])
    NArray::Math.ldexp(values, 2_i64).should be_a(NArray(Float32))

    NArray::Math.atan2(values, exponents).should be_a(NArray(Float32))
    NArray::Math.hypot(NArray(Int32)[3], NArray(Float32)[4]).should be_a(NArray(Float32))
    NArray::Math.hypot(values, NArray(Float64)[2]).should be_a(NArray(Float64))

    fraction, exponent = NArray::Math.frexp(values)
    fraction.should be_a(NArray(Float32))
    fraction.data.should eq([0.5_f32, 0.5_f32])
    exponent.data.should eq([2, 3])
  end

  it "computes the complex elementary functions" do
    input = NArray(Complex)[Complex.new(0.5, 0.75)].reshape(1, 1)

    # Reference values from Python's cmath for 0.5 + 0.75i.
    {
      {NArray::Math.sin(input), Complex.new(0.6207042310780551, 0.7216508242975646)},
      {NArray::Math.cos(input), Complex.new(1.1361914738033483, -0.3942396421115833)},
      {NArray::Math.tan(input), Complex.new(0.290893461829618, 0.7360841705511909)},
      {NArray::Math.asin(input), Complex.new(0.39827787353830835, 0.7433204263252785)},
      {NArray::Math.acos(input), Complex.new(1.1725184532565882, -0.7433204263252785)},
      {NArray::Math.atan(input), Complex.new(0.6927241883996009, 0.5902135002795054)},
      {NArray::Math.sinh(input), Complex.new(0.3812796346521782, 0.7686335646933927)},
      {NArray::Math.cosh(input), Complex.new(0.8250713669946073, 0.3551987578907385)},
      {NArray::Math.tanh(input), Complex.new(0.7282118012804724, 0.6180963948062023)},
      {NArray::Math.asinh(input), Complex.new(0.6063349998873513, 0.6822039655834323)},
      {NArray::Math.acosh(input), Complex.new(0.7433204263252785, 1.1725184532565882)},
      {NArray::Math.atanh(input), Complex.new(0.3104282830771958, 0.7232206661240676)},
      {NArray::Math.exp(input), Complex.new(1.2063510016467855, 1.1238323225841313)},
      {NArray::Math.exp2(input), Complex.new(1.2273797480417175, 0.7025232765517814)},
      {NArray::Math.exp10(input), Complex.new(-0.49176198680464367, 3.12380699601207)},
      {NArray::Math.log(input), Complex.new(-0.10381968238912224, 0.9827937232473291)},
      {NArray::Math.log2(input), Complex.new(-0.14978014092945391, 1.417871630745722)},
      {NArray::Math.log10(input), Complex.new(-0.045088315174544, 0.42682189085546657)},
      {NArray::Math.sqrt(input), Complex.new(0.8370746140177701, 0.4479887380649191)},
      {NArray::Math.cbrt(input), Complex.new(0.9146123574458549, 0.3108247493550792)},
      {NArray::Math.sinc(input), Complex.new(1.0481110569380936, -0.12886493681201114)},
      {NArray::Math.pow(input, 2), Complex.new(-0.3125, 0.75)},
    }.each do |result, expected|
      result.should be_a(NArray(Complex))
      result.shape.should eq([1, 1])
      result[0].real.should be_close(expected.real, 1e-12)
      result[0].imag.should be_close(expected.imag, 1e-12)
    end

    expected = NArray::Math.sin(input)
    NArray::Math.sin!(input).should be(input)
    input.data.should eq(expected.data)
  end

  it "uses signed zero to distinguish the two sides of a branch cut" do
    cut = NArray(Complex)[Complex.new(2, 0.0), Complex.new(2, -0.0)]
    sine = NArray::Math.asin(cut)

    sine[0].real.should eq(Math::PI / 2)
    sine[0].imag.should be_close(Math.acosh(2.0), 1e-14)
    sine[1].imag.should eq(-sine[0].imag)

    roots = NArray::Math.sqrt(NArray(Complex)[Complex.new(-1, 0.0), Complex.new(-1, -0.0)])
    roots.data.should eq([Complex.new(0, 1), Complex.new(0, -1)])
  end

  it "avoids overflow and loss of small imaginary parts in complex functions" do
    small = NArray::Math.asin(NArray(Complex)[Complex.new(0.5, 1e-250)])[0]
    small.real.should be_close(Math::PI / 6, 1e-14)
    small.imag.should be_close(1.1547005383792515e-250, 1e-264)

    tan = NArray::Math.tan(NArray(Complex)[Complex.new(0.5, 400)])[0]
    tan.should eq(Complex.new(0, 1))

    atanh = NArray::Math.atanh(NArray(Complex)[Complex.new(1e200, -1)])[0]
    atanh.real.should be_close(1e-200, 1e-214)
    atanh.imag.should eq(-Math::PI / 2)
  end
end
