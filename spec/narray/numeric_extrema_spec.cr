require "../spec_helper"

private def check_float_minmax(_type : T.class) forall T
  # After the leading NaN and seed, cover complete vector pairs and every tail.
  (3..19).each do |size|
    values = Array.new(size, T.new(1))
    values[0] = T::NAN
    values[-1] = T.new(-3)
    values[-2] = T.new(7)
    NArray(T).new([size], values).minmax.should eq({T.new(-3), T.new(7)})
  end

  [7, 8, 9, 127, 128, 129, 257, 1025].each do |size|
    values = Array.new(size, T::NAN)
    all_nan = NArray(T).new([size], values)
    all_nan.minmax.all?(&.nan?).should be_true
    values[1] = T.new(1)
    values[3] = T.new(-0.0)
    values[-1] = T.zero
    a = NArray(T).new([size], values)
    low, high = a.minmax
    (T.new(1) / low).should eq(-T::INFINITY)
    high.should eq(a.max)
    a.minmax(nan: true).all?(&.nan?).should be_true
    values[1] = T.new(-1)
    values[3], values[-1] = T.zero, T.new(-0.0)
    b = NArray(T).new([size], values)
    (T.new(1) / b.minmax[1]).should eq(T::INFINITY)
    values[1], values[-1] = T::INFINITY, -T::INFINITY
    c = NArray(T).new([size], values)
    c.minmax.should eq({c.min, c.max})
    c.ptp.should eq(T::INFINITY)
  end
end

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

  it "matches individual extrema across vector and dispatch boundaries" do
    [1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 127, 128, 129, 257, 1025].each do |size|
      values = Array.new(size) { |i| (i * 47) % 127 - 50 }
      signed = NArray(Int32).new([size], values)
      unsigned = NArray(UInt32).new([size], values.map(&.to_u32!))
      signed.minmax.should eq(values.minmax)
      unsigned.minmax.should eq({unsigned.min, unsigned.max})
      signed.ptp.should eq(signed.max - signed.min)
      unsigned.ptp.should eq(unsigned.max - unsigned.min)
    end
    NArray(Int32)[Int32::MAX, Int32::MIN].minmax.should eq({Int32::MIN, Int32::MAX})
    NArray(UInt32).cast(0_u32).minmax.should eq({0_u32, 0_u32})
    expect_raises(Enumerable::EmptyError) { NArray(Int32).zeros(0).minmax }
  end

  it "preserves NaN handling and the sign of the first tied zero in minmax" do
    check_float_minmax(Float32)
    check_float_minmax(Float64)
    expect_raises(Enumerable::EmptyError) { NArray(Float64).zeros(0).minmax }
  end

  it "keeps extrema when a later signaling NaN occupies the same lane" do
    {% for type in [Float32, Float64] %}
      signaling_nan = {% if type == Float32 %}
                        0x7f80_0001_u32.unsafe_as(Float32)
                      {% else %}
                        0x7ff0_0000_0000_0001_u64.unsafe_as(Float64)
                      {% end %}
      values = Array.new(27, {{ type }}.new(1))
      values[0] = {{ type }}::NAN
      values[2] = {{ type }}.new(-3)
      values[3] = {{ type }}.new(7)
      values[10] = values[11] = signaling_nan
      a = NArray({{ type }}).new([values.size], values)
      a.minmax.should eq({values[2], values[3]})
      a.ptp.should eq({{ type }}.new(10))
    {% end %}
  end
end
