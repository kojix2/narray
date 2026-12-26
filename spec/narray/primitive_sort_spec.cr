require "../spec_helper"

describe "Primitive radix sorting" do
  it "sorts wide signed and unsigned ranges in each contiguous run" do
    values = Array(Int64).new(258) do |i|
      i.even? ? Int64::MIN + i.to_i64 * 129 : Int64::MAX - i.to_i64 * 513
    end
    array = NArray(Int64).new([2, 129], values)
    array.sort(axis: -1).data.should eq(values.first(129).sort + values.last(129).sort)
    array.sort.data.should eq(values.sort)
    array.data.should eq(values)

    unsigned = Array(UInt64).new(73) { |i| UInt64::MAX - (i % 23).to_u64 }
    NArray(UInt64).new([73], unsigned).sort.data.should eq(unsigned.sort)
  end

  it "sorts narrow integer rows at the type limits and a row with an outlier" do
    near_low = Array.new(64) { |i| Int64::MIN + (i % 7).to_i64 }
    near_high = Array.new(64) { |i| Int64::MAX - (i % 11).to_i64 }
    wide = Array.new(64, 0_i64)
    wide[63] = Int64::MIN
    signed = NArray(Int64).new([3, 64], near_low + near_high + wide)
    signed.sort(axis: 1).data.should eq(near_low.sort + near_high.sort + wide.sort)

    near_unsigned_high = Array.new(64) { |i| UInt64::MAX - (i % 13).to_u64 }
    unsigned = NArray(UInt64).new([64], near_unsigned_high)
    unsigned.sort.data.should eq(near_unsigned_high.sort)
  end

  it "maintains the order of equal floating zeros and NaN payloads" do
    nan1 = 0x7ff8_0000_0000_0001_u64.unsafe_as(Float64)
    nan2 = 0xfff8_0000_0000_0002_u64.unsafe_as(Float64)
    values = Array(Float64).new(83) { |i| ((i * 13) % 37 - 18).to_f64 }
    values[1] = nan1
    values[7] = -0.0
    values[8] = 0.0
    values[60] = nan2
    values[61] = -0.0
    expected = values.sort do |a, b|
      if a.nan?
        b.nan? ? 0 : 1
      elsif b.nan?
        -1
      else
        (a <=> b).not_nil!
      end
    end
    sorted = NArray(Float64).new([83], values).sort
    sorted.data.map { |value| value.unsafe_as(UInt64) }.should eq(expected.map { |value| value.unsafe_as(UInt64) })
  end

  it "sorts repeated and distinct floating-point values and preserves special-value ties" do
    nan1 = 0x7fc0_0001_u32.unsafe_as(Float32)
    nan2 = 0xffc0_0002_u32.unsafe_as(Float32)
    keys = [-7_f32, 0_f32, 12_f32, Float32::INFINITY]
    ordinary = Array.new(67) { |i| keys[(i * 3) % keys.size] }
    special = ordinary.dup
    special[1], special[9], special[10] = nan1, -0_f32, nan2
    unique = Array.new(67) { |i| (66 - i).to_f32 }
    rows = [ordinary, ordinary.reverse, special, unique, ordinary]
    matrix = NArray(Float32).new([rows.size, 67], rows.flatten)

    expected = rows.flat_map do |row|
      row.sort do |a, b|
        if a.nan?
          b.nan? ? 0 : 1
        elsif b.nan?
          -1
        else
          (a <=> b).not_nil!
        end
      end
    end
    matrix.sort(axis: 1).data.map(&.unsafe_as(UInt32)).should eq(expected.map(&.unsafe_as(UInt32)))
  end

  it "retains the logical order of noncontiguous inputs" do
    values = Array(Float32).new(276) { |i| ((i * 119) % 257 - 128).to_f32 }
    input = NArray(Float32).new([69, 4], values).transpose[true, 1..68]
    expected = input.data.each_slice(68).flat_map { |row| row.sort }.to_a
    input.sort(axis: 1).data.should eq(expected)
  end
end
