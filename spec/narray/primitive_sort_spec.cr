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

  it "retains the logical order of noncontiguous inputs" do
    values = Array(Float32).new(276) { |i| ((i * 119) % 257 - 128).to_f32 }
    input = NArray(Float32).new([69, 4], values).transpose[true, 1..68]
    expected = input.data.each_slice(68).flat_map { |row| row.sort }.to_a
    input.sort(axis: 1).data.should eq(expected)
  end
end
