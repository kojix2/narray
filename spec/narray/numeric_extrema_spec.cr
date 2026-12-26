require "../spec_helper"

describe "Primitive extrema" do
  it "preserves the first tied signed zero and NaN handling" do
    zeros = NArray(Float64)[Float64::NAN, -0.0, 0.0, -0.0, 0.0, Float64::NAN, 0.0]
    (1.0 / zeros.min).should eq(-Float64::INFINITY)
    (1.0 / zeros.max).should eq(-Float64::INFINITY)
    zeros.min(nan: true).nan?.should be_true
    zeros.max(nan: true).nan?.should be_true
    NArray(Float32)[Float32::NAN, Float32::NAN].min.nan?.should be_true
  end

  it "preserves boundary values and signed-zero ties in long reductions" do
    zeros = Array(Float64).new(191, Float64::NAN)
    zeros[17], zeros[186] = -0.0, 0.0
    array = NArray(Float64).new([191], zeros)
    (1.0 / array.min).should eq(-Float64::INFINITY)
    (1.0 / array.max).should eq(-Float64::INFINITY)
    array.max(nan: true).nan?.should be_true

    values = Array(UInt64).new(191, UInt64::MAX - 100)
    values[8] = UInt64::MAX
    values[190] = 1_u64
    unsigned = NArray(UInt64).new([191], values)
    unsigned.min.should eq(1_u64)
    unsigned.max.should eq(UInt64::MAX)
  end

  it "reduces projected primitive data including an incomplete accumulator group" do
    values = NArray(Int64)[[10, -20, 30], [2, 7, -100], [17, 40, 11]].transpose
    values.min.should eq(-100_i64)
    values.max.should eq(40_i64)
    NArray(UInt32)[0_u32, UInt32::MAX, 3_u32, 5_u32, 4_u32].max.should eq(UInt32::MAX)
    expect_raises(Enumerable::EmptyError) { NArray(Float64).zeros(0).min }
  end
end
