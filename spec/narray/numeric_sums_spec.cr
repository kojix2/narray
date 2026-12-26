require "../spec_helper"

describe "Primitive matrix sums" do
  it "preserves floating-point accumulation order across both axes" do
    matrix = NArray(Float32)[[16_777_216_f32, 1, -16_777_216_f32], [1_f32, 2, 3]]
    matrix.sum(axis: -1).data.should eq([0_f32, 6_f32])
    by_column = matrix.transpose.sum(axis: -2, keepdims: true)
    by_column.shape.should eq([1, 2])
    by_column.data.should eq([0_f32, 6_f32])
    matrix.sum.should eq(6_f32)
  end

  it "preserves summation order across independent floating-point rows and their tail" do
    values = Array.new(5 * 64) { |i| (i // 64).to_f32 }
    values[0], values[1], values[2] = 16_777_216_f32, 1_f32, -16_777_216_f32
    matrix = NArray(Float32).new([5, 64], values)
    matrix.sum(axis: 1).data.should eq([0_f32, 64_f32, 128_f32, 192_f32, 256_f32])
  end

  it "converts exactly representable integer sums once when calculating the mean" do
    values = [Int32::MAX, Int32::MIN, 7, -11, Int32::MAX, 5]
    matrix = NArray(Int32).new([2, 3], values).transpose
    matrix.mean.should eq(values.sum(0_i64).to_f64 / values.size)

    unsigned = NArray(UInt32)[UInt32::MAX, UInt32::MAX - 1, 5_u32]
    unsigned.mean.should eq((2_i64 * UInt32::MAX + 4) / 3.0)
    NArray(Int32).zeros(0).mean.nan?.should be_true
  end

  it "sums transposed Float32 rows in logical order and supports keepdims" do
    matrix = NArray(Float32).zeros(257, 256)
    matrix[0, 0], matrix[1, 0], matrix[2, 0] = 16_777_216_f32, 1_f32, -16_777_216_f32
    matrix[256, 0] = 7_f32
    transposed = matrix.transpose
    sum = transposed.sum(axis: 1, keepdims: true)
    sum.shape.should eq([256, 1])
    sum[0, 0].should eq(7_f32)
    sum.data.should eq(transposed.copy.sum(axis: 1, keepdims: true).data)

    reshaped = matrix.transpose.reshape(257, 256)
    reshaped.sum(axis: 1).data.should eq(reshaped.copy.sum(axis: 1).data)
  end

  it "preserves accumulator types, numeric wrapping, and empty-axis results" do
    matrix = NArray(Int32)[[Int32::MAX, -3], [2, 5]]
    matrix.sum(axis: 0).data.should eq([2_147_483_649_i64, 2_i64])
    NArray(Int64)[[Int64::MAX], [1_i64]].sum(axis: 0).data.should eq([Int64::MIN])
    NArray(UInt32).zeros(0, 3).sum(axis: 0).data.should eq([0_u64, 0_u64, 0_u64])
    NArray(Float64).zeros(2, 0).sum(axis: 1).data.should eq([0.0, 0.0])
  end

  it "accumulates directly along both physical directions and the flat axis" do
    matrix = NArray(Float32)[[16_777_216_f32, 1, -16_777_216_f32], [0_f32, 2, -2]]
    matrix.cumsum(axis: 1).data.should eq([16_777_216_f32, 16_777_216_f32, 0_f32, 0_f32, 2_f32, 0_f32])
    matrix.transpose.cumsum(axis: 0).data.should eq([16_777_216_f32, 0_f32, 16_777_216_f32, 2_f32, 0_f32, 0_f32])
    NArray(Int8)[127_i8, 1_i8, -2_i8].cumsum.data.should eq([127_i8, -128_i8, 126_i8])
    NArray(Float32).zeros(0, 2).cumsum(axis: -1).shape.should eq([0, 2])
    expect_raises(ArgumentError) { NArray(Float32).zeros(0, 2).cumsum(axis: 2) }
  end

  it "honors nan filtering and compound axes" do
    matrix = NArray(Float64)[[Float64::NAN, 2.0], [3.0, 4.0]]
    matrix.sum(axis: 0).data[0].nan?.should be_true
    matrix.sum(axis: 0, nan: true).data.should eq([3.0, 6.0])
    matrix.sum(axis: {0, 1}, nan: true).extract.should eq(9.0)
  end
end
