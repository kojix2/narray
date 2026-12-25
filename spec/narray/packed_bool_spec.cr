require "../spec_helper"

describe "NArray(Bool)" do
  it "preserves values, counts, and binary bytes on both sides of word boundaries" do
    [0, 1, 31, 32, 33, 63, 64, 65].each do |size|
      values = Array(Bool).new(size) { |index| index % 3 == 0 }
      mask = NArray(Bool).new([size], values)
      inverse = ~mask
      mask.data.should eq(values)
      inverse.data.should eq(values.map { |value| !value })
      mask.count_true.should eq(values.count(true))
      inverse.count_true.should eq(values.count(false))
      (mask | inverse).should eq(NArray(Bool).ones(size))
      (inverse & mask).should eq(NArray(Bool).zeros(size))
      (mask ^ inverse).count_true.should eq(size)
      (~NArray(Bool).ones(size)).count_true.should eq(0)
      mask.to_binary.to_a.should eq(values.map { |value| value ? 1_u8 : 0_u8 })
      NArray(Bool).from_binary(mask.to_binary).should eq(mask)
    end

    NArray(Bool).cast(true).count_true.should eq(1)
    (~NArray(Bool).cast(true)).extract.should be_false
    NArray(Bool).from_binary(Bytes[2_u8, 0_u8]).data.should eq([true, false])
  end

  it "compares logical values across packed and nullable boolean arrays" do
    packed = NArray(Bool)[true, false]
    nullable = NArray(Bool?).new([2], [true, false] of Bool?)
    packed.should eq(nullable)
    nullable.should eq(packed)
    nullable[1] = nil
    packed.should_not eq(nullable)
  end

  it "builds scalar, same-shape, and broadcast comparison results in row-major order" do
    values = Array(Int32).new(57) { |index| index % 19 - index // 19 }
    numbers = NArray(Int32).new([3, 19], values)
    same = numbers.map(&.to_i64)
    rows = NArray(Int32)[[1], [3], [5]]
    columns = NArray(Int32).new([1, 19], Array(Int32).new(19) { |index| index % 7 })

    numbers.eq(same).count_true.should eq(57)
    numbers.ne(same).count_true.should eq(0)
    numbers.gt(3).data.should eq(values.map { |value| value > 3 })
    numbers.ge(rows).data.should eq(values.map_with_index { |value, i| value >= rows[i // 19] })
    numbers.lt(columns).data.should eq(values.map_with_index { |value, i| value < columns[i % 19] })
    rows.le(columns).data.should eq(Array(Bool).new(57) { |i| rows[i // 19] <= columns[i % 19] })
    NArray(Int32).cast(4).eq(4).extract.should be_true
    NArray(Int32).zeros(3, 0).gt(rows).shape.should eq([3, 0])

    floats = NArray(Float64)[Float64::NAN, Float64::INFINITY, -0.0]
    floats.eq(floats).data.should eq([false, true, true])
    floats.ne(floats).data.should eq([true, false, false])
    floats.isfinite.data.should eq([false, false, true])
  end

  it "shares storage with view and copies it for data, reshape, and transpose" do
    values = Array(Bool).new(66, &.odd?)
    mask = NArray(Bool).new([2, 33], values)
    copy = mask.copy
    reshaped = mask.reshape(66)
    transposed = mask.transpose
    exported = mask.data
    view = mask.view

    values.clear
    exported.clear
    view[31] = false
    view[32] = true
    mask[31].should be_false
    mask[32].should be_true
    copy[31].should be_true
    reshaped[32].should be_false
    transposed.at(31, 0).should be_true
    transposed.shape.should eq([33, 2])
    mask.slice([true, 30..32]).data.should eq([false, false, true, true, false, true])
    mask.count_true(axis: 0).data.should eq(Array(Int32).new(33) { |i| i == 31 ? 0 : i == 32 ? 2 : 1 })

    mask.store(NArray(Bool).ones(2, 33))
    view.count_true.should eq(66)
    mask.transpose!
    mask.shape.should eq([33, 2])
    view.shape.should eq([2, 33])
  end

  it "extracts and assigns masks across zero, full, and partial words" do
    source = NArray(Int32).arange(0, 99)
    indices = (32...64).to_a + [65, 98]
    mask = source.map_with_index { |_, i| i.in?(32...64) || i == 65 || i == 98 }
    mask.where.data.should eq(indices)
    mask.where2[1].data.should eq((0...99).to_a - indices)
    source[mask].data.should eq(indices)
    mask[mask].should eq(NArray(Bool).ones(indices.size))
    source[mask] = NArray(Int32).full([indices.size], -1)
    source[mask].data.should eq(Array(Int32).new(indices.size, -1))
    source[~mask].data.should eq((0...99).to_a - indices)

    mask[mask] = false
    mask.count_true.should eq(0)
    source[mask].shape.should eq([0])
  end
end
