require "../spec_helper"

describe "integer reductions" do
  it "sorts 64-element rows across the entire signed and unsigned 32-bit ranges" do
    extremes = [Int32::MAX, 0, Int32::MIN, -3, 5, -1, 1, 5]
    values = Array.new(3 * 64) { |i| extremes[(i * 5 + i // 64) % extremes.size] }
    signed = NArray(Int32).new([3, 64], values)
    signed.sort(axis: -1).data.should eq(values.each_slice(64).flat_map(&.sort).to_a)
    signed.data.should eq(values)

    unsigned_values = values.map(&.to_u32!)
    unsigned = NArray(UInt32).new([3, 64], unsigned_values)
    unsigned.sort(axis: -1).data.should eq(unsigned_values.each_slice(64).flat_map(&.sort).to_a)
  end

  it "widens signed sum and product for whole arrays and individual axes" do
    values = NArray(Int8)[[127, 2], [-128, 2]]

    values.sum.should be_a(Int64)
    values.sum.should eq(3_i64)
    values.prod.should be_a(Int64)
    values.prod.should eq(-65024_i64)

    sums = values.sum(axis: 1)
    sums.should be_a(NArray(Int64))
    sums.data.should eq([129_i64, -126_i64])
    products = values.prod(axis: 1, keepdims: true)
    products.should be_a(NArray(Int64))
    products.shape.should eq([2, 1])
    products.data.should eq([254_i64, -256_i64])
  end

  it "uses UInt64 for unsigned reductions and keeps the reduction identities" do
    values = NArray(UInt32)[[UInt32::MAX, 2_u32], [1_u32, 2_u32]]
    values.sum.should be_a(UInt64)
    values.sum.should eq(4294967300_u64)
    values.prod.should be_a(UInt64)
    values.prod.should eq(17179869180_u64)
    values.sum(axis: 1).data.should eq([4294967297_u64, 3_u64])
    values.prod(axis: 1).data.should eq([8589934590_u64, 2_u64])

    empty = NArray(UInt8).zeros(2, 0)
    empty.sum(axis: 1).should be_a(NArray(UInt64))
    empty.sum(axis: 1).data.should eq([0_u64, 0_u64])
    empty.prod(axis: 1).data.should eq([1_u64, 1_u64])
  end

  it "wraps at the accumulator width and retains 128-bit integer types" do
    signed = NArray(Int64)[Int64::MAX, 2]
    signed.sum.should eq(Int64::MIN + 1)
    signed.prod.should eq(-2_i64)

    unsigned = NArray(UInt64)[UInt64::MAX, 2]
    unsigned.sum.should eq(1_u64)
    unsigned.prod.should eq(UInt64::MAX - 1)

    wide_signed = NArray(Int128)[Int128::MAX, 1]
    wide_signed.sum.should be_a(Int128)
    wide_signed.sum.should eq(Int128::MIN)
    wide_unsigned = NArray(UInt128)[UInt128::MAX, 2]
    wide_unsigned.prod.should be_a(UInt128)
    wide_unsigned.prod.should eq(UInt128::MAX - 1)
  end

  it "wraps signed and unsigned cumulative operations in their result types" do
    sums = NArray(Int8)[127, 1, -2].cumsum
    sums.should be_a(NArray(Int8))
    sums.data.should eq([127_i8, -128_i8, 126_i8])
    products = NArray(Int8)[64, 2, -1].cumprod
    products.should be_a(NArray(Int8))
    products.data.should eq([64_i8, -128_i8, -128_i8])

    rows = NArray(UInt8)[[255, 2], [128, 2]]
    wrapped_sums = rows.cumsum(axis: 1)
    wrapped_sums.should be_a(NArray(UInt8))
    wrapped_sums.data.should eq([255_u8, 1_u8, 128_u8, 130_u8])
    wrapped_products = rows.cumprod(axis: 1)
    wrapped_products.should be_a(NArray(UInt8))
    wrapped_products.data.should eq([255_u8, 254_u8, 128_u8, 0_u8])
  end

  it "wraps both multiplication and accumulation in integer dot products" do
    signed = NArray(Int8)[64, 40].dot(NArray(Int8)[2, 1])
    signed.should be_a(NArray(Int8))
    signed.extract.should eq(-88_i8)

    row = NArray(UInt8)[255, 1].reshape(1, 2)
    column = NArray(UInt8)[2, 2].reshape(2, 1)
    unsigned = row.dot(column)
    unsigned.should be_a(NArray(UInt8))
    unsigned.shape.should eq([1, 1])
    unsigned.data.should eq([0_u8])

    accumulation = NArray(Int8)[127, 127].dot(NArray(Int8)[1, 1])
    accumulation.extract.should eq(-2_i8)
  end

  it "uses the promoted integer result type for mixed dot products" do
    signed = NArray(Int8)[127, 127]
    unsigned = NArray(UInt8)[255, 255]

    signed.dot(unsigned).should be_a(NArray(Int16))
    unsigned.dot(signed).should be_a(NArray(Int16))
    signed.dot(unsigned).extract.should eq(-766_i16)
    unsigned.dot(signed).extract.should eq(-766_i16)
    NArray(Int8).cast(2).dot(unsigned).data.should eq([510_i16, 510_i16])

    empty = NArray(Int8).zeros(2, 0).dot(NArray(UInt8).zeros(0, 3))
    empty.should be_a(NArray(Int16))
    empty.shape.should eq([2, 3])
    empty.data.should eq([0_i16] * 6)
  end

  it "uses a common integer type for arrays with union element types" do
    values = NArray(Int8 | UInt16).new([2], [-1_i8, UInt16::MAX] of Int8 | UInt16)
    values.sum.should eq(65534_i64)
    values.prod.should eq(-65535_i64)
    values.cumsum.should be_a(NArray(Int32))
    values.cumsum.data.should eq([-1_i32, 65534_i32])
    values.cumprod.data.should eq([-1_i32, -65535_i32])
    values.dot(values).should be_a(NArray(Int32))
    values.dot(values).extract.should eq(-131070_i32)
  end

  it "retains the element type for mulsum and integer kahan_sum" do
    values = NArray(Int8)[[1, 2], [3, 4]]
    weights = NArray(Int8)[2, 1]
    values.mulsum(weights).should be_a(Int8)
    values.mulsum(weights, axis: 1).data.should eq([4_i8, 10_i8])
    values.kahan_sum.should be_a(Int8)
  end

  it "updates fixed-width integer arrays in place and leaves division failures atomic" do
    receiver = NArray(Int32)[Int32::MAX, 6, 8]
    view = receiver.view
    saved = receiver.reshape(3)
    receiver.inplace + NArray(Int32)[1, 2, 3]
    view.data.should eq([Int32::MIN, 8, 11])
    saved.data.should eq([Int32::MAX, 6, 8])
    receiver.inplace + receiver.view
    view.data.should eq([0, 16, 22])
    expect_raises(DivisionByZeroError) { receiver.inplace / NArray(Int32)[1, 2, 0] }
    view.data.should eq([0, 16, 22])
  end
end
