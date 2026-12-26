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

  it "keeps logical order for transposed float casts and scalar arithmetic" do
    input = NArray(Int32).new([7, 11]).seq(-38).transpose
    cast = input.to_f
    cast.shape.should eq([11, 7])
    cast.data.should eq(input.copy.data.map(&.to_f64))
    (input + 9).data.should eq(input.copy.data.map { |value| value + 9 })
    cast[0, 0] = 100.0
    input[0, 0].should eq(-38)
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
