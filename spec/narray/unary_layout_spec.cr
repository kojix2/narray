require "../spec_helper"

describe "Built-in unary operations on projected arrays" do
  it "maps row slices, transposes, and planes without a unit stride" do
    source = NArray(Float64).new([3, 19, 23]).seq(-10, 0.125)
    projections = [
      source.slice(1..2, 2..18, 3..20),
      source.transpose(2, 0, 1),
      source[true, true, 2],
    ]
    projections.each do |input|
      # Copying the projection leaves its lazy snapshot unmaterialized.
      contiguous = input.copy
      [NArray::Math.sin(input), NArray::Math.exp(input), input.abs].zip(
        [NArray::Math.sin(contiguous), NArray::Math.exp(contiguous), contiguous.abs]
      ).each do |actual, expected|
        actual.shape.should eq(input.shape)
        actual.data.should eq(expected.data)
      end
    end
  end

  it "preserves Float32 and integer result types and handles cached snapshots" do
    source = NArray(Int32).new([7, 11]).seq(-38)
    transposed = source.transpose
    cached = transposed.data
    integers = transposed.abs
    integers.should be_a(NArray(Int32))
    integers.shape.should eq([11, 7])
    integers.data.should eq(cached.map(&.abs))

    f32 = NArray(Float32).new([9, 11]).seq(-1.0_f32, 0.125_f32).transpose
    contiguous = f32.copy
    result = NArray::Math.sin(f32)
    result.should be_a(NArray(Float32))
    result.data.should eq(NArray::Math.sin(contiguous).data)
  end

  it "preserves Int32 wrapping and absolute value overflow in large unary operations" do
    width = 513
    values = Array.new(width * width) { |i| i % 7 == 0 ? Int32::MAX : -(i % 31) }
    original = NArray(Int32).new([width, width], values)
    input = original.transpose
    logical = input.data
    (original + 9).data.should eq(values.map { |value| value &+ 9 })
    input = original.transpose
    (input + 9).data.should eq(logical.map { |value| value &+ 9 })
    original.transpose.abs.data.should eq(logical.map(&.abs))

    original[0, 0] = Int32::MIN
    expect_raises(OverflowError) { original.abs }
    original[0, 0] = 0
    original[width - 1, width - 1] = Int32::MIN
    expect_raises(OverflowError) { original.transpose.abs }
  end

  it "preserves large floating-point scalar additions on transposed arrays" do
    {% for precision in [32, 64] %}
      width = 513
      examples = [Float{{ precision }}::NAN, Float{{ precision }}::INFINITY, -Float{{ precision }}::INFINITY,
                  -0_f{{ precision }}, 0_f{{ precision }}, 32_f{{ precision }}, -7.5_f{{ precision }}]
      scalar = -0_f{{ precision }}
      source = NArray(Float{{ precision }}).new([width, width],
        Array.new(width * width) { |i| examples[i % examples.size] })
      expected = source.transpose.data.map { |value| value + scalar }
      actual = source.transpose + scalar
      actual.shape.should eq([width, width])
      actual.data.zip(expected).each do |value, reference|
        if reference.nan?
          value.nan?.should be_true
        else
          value.unsafe_as(UInt{{ precision }}).should eq(reference.unsafe_as(UInt{{ precision }}))
        end
      end
    {% end %}
  end

  it "keeps logical order for transposed float casts and scalar arithmetic" do
    input = NArray(Int32).new([7, 11]).seq(-38).transpose
    cast = input.to_f
    cast.shape.should eq([11, 7])
    cast.data.should eq(input.copy.data.map(&.to_f64))
    (input + 9).data.should eq(input.copy.data.map { |value| value + 9 })
    cast[0, 0] = 100.0
    input[0, 0].should eq(-38)
  end

  it "broadcasts over transposed and row-strided matrices in logical order" do
    matrix = NArray(Float64).new([65, 37]).seq
    [matrix.transpose, matrix[true, 1..32]].each do |view|
      rows, columns = view.shape
      row = NArray(Float64).new([1, columns]).seq(50)
      column = NArray(Float64).new([rows, 1]).seq(1)
      original = view.copy
      (view + row).data.should eq((original + row).data)
      (view + column).data.should eq((original + column).data)
    end
  end

  it "adds large transposed snapshots without sharing their results" do
    left = NArray(Int32).new([256, 257]).seq(-3).transpose
    right = NArray(Int32).new([256, 257]).seq(12).transpose
    result = left + right
    expected = left.copy + right.copy
    result.shape.should eq(expected.shape)
    result.data.should eq(expected.data)
    result[0, 0] = 111
    left[0, 0].should eq(-3)
    right[0, 0].should eq(12)
  end

  it "uses the reshaped dimensions when a view retains an earlier layout" do
    matrix = NArray(Int32).new([65, 37]).seq(-201)
    [-> { matrix.transpose }, -> { matrix[true, 1..32] }].each do |make_view|
      original = make_view.call.copy
      make_view.call.reshape(original.size).abs.data.should eq(original.data.map(&.abs))
      make_view.call.reshape(original.size).to_f.data.should eq(original.data.map(&.to_f64))

      rows, columns = original.shape.reverse
      contiguous = original.reshape(rows, columns)
      row = NArray(Int32).new([1, columns]).seq(-8)
      column = NArray(Int32).new([rows, 1]).seq(1)
      make_reshaped = -> { make_view.call.reshape(rows, columns) }
      (make_reshaped.call + row).data.should eq((contiguous + row).data)
      (make_reshaped.call + column).data.should eq((contiguous + column).data)
      (make_reshaped.call + make_reshaped.call).data.should eq((contiguous + contiguous).data)
      (make_reshaped.call + 3).data.should eq((contiguous + 3).data)
    end
  end

  it "copies rectangular transposes with partial tiles and strided submatrices" do
    matrix = NArray(Int32).new([29, 35]).seq(-30)
    transposed = matrix.transpose.copy
    transposed.shape.should eq([35, 29])
    expected = Array.new(29 * 35) { |i| i % 29 * 35 + i // 29 - 30 }
    transposed.data.should eq(expected)
    matrix[true, 3..21].copy.data.should eq(matrix.data.each_slice(35).flat_map { |row| row[3..21] }.to_a)
  end

  it "preserves integer absolute value overflow on a transposed input" do
    source = NArray(Int32).new([7, 11]).seq(-42)
    source.transpose.abs.data.should eq(source.transpose.copy.data.map(&.abs))
    source[6, 10] = Int32::MIN
    expect_raises(OverflowError) { source.transpose.abs }
  end

  it "handles scalar and empty layouts" do
    scalar = NArray(Float64).new([] of Int32, [-1.0])
    scalar.abs.shape.should eq([] of Int32)
    scalar.abs.extract.should eq(1.0)

    empty = NArray(Float64).zeros([0, 4]).transpose
    NArray::Math.sin(empty).shape.should eq([4, 0])
    empty.abs.data.should be_empty
  end
end
