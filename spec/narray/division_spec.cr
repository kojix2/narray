require "../spec_helper"

private def check_quotients(actual : NArray(T), expected : Array(T)) forall T
  actual.size.should eq(expected.size)
  actual.data.zip(expected).each do |value, reference|
    if reference.nan?
      value.nan?.should be_true
    elsif reference.zero?
      (T.new(1) / value).should eq(T.new(1) / reference)
    else
      value.should eq(reference)
    end
  end
end

private def check_division(_type : T.class) forall T
  examples = [T::NAN, T::INFINITY, -T::INFINITY, T.new(-0.0), T.zero, T.new(7), T.new(-3)]
  [0, 1, 1023, 1024, 1025, 2049].each do |size|
    left = Array.new(size) { |i| examples[i % examples.size] }
    right = Array.new(size) { |i| examples[(i // examples.size) % examples.size] }
    a = NArray(T).new([size], left)
    b = NArray(T).new([size], right)
    expected = left.map_with_index { |v, i| v / right[i] }
    check_quotients(a / b, expected)
    check_quotients(a / T.new(-3), left.map { |v| v / T.new(-3) })
    check_quotients(a / a, left.map { |v| v / v })
    snapshot = a.reshape(size)
    view = a.view
    (a.inplace / b).should be(a)
    check_quotients(view, expected)
    check_quotients(snapshot, left)
    check_quotients(b.inplace / b.view, right.map { |v| v / v })
  end
end

describe "Floating-point division" do
  it "handles remainders, IEEE values and aliasing around the dispatch threshold" do
    check_division(Float32)
    check_division(Float64)
  end

  it "uses broadcast run lengths and preserves projected snapshots" do
    [3, 1023, 1024, 1025].each do |width|
      a = NArray(Float64).new([4, width]).seq(1)
      row = NArray(Float64).new([width]).seq(2)
      column = NArray(Float64).new([4, 1]).seq(3)
      (a / row).data.should eq(a.data.map_with_index { |v, i| v / row[i % width] })
      (column / row).data.should eq(Array.new(a.size) { |i| column[i // width] / row[i % width] })
      (a / column).data.should eq(a.data.map_with_index { |v, i| v / column[i // width] })
      snapshot = a.transpose
      expected = snapshot.copy.data.map { |v| v / 3.0 }
      a[0] = 10.0
      (snapshot / 3.0).data.should eq(expected)
      (snapshot / NArray(Float64).full(snapshot.shape, 3.0)).data.should eq(expected)
    end
  end

  it "keeps result storage in the arena and rejects invalid shapes" do
    a = NArray(Float32).ones(1025)
    result, scalar = NArray::Arena.open { {a / a, a / 3_f32} }
    expect_raises(NArray::Arena::ClosedError) { result[0] }
    expect_raises(NArray::Arena::ClosedError) { scalar[0] }
    expect_raises(ArgumentError) { a / NArray(Float32).ones(1024) }
    (a / 2.0).data.should eq(Array.new(1025, 0.5))
    (NArray(Float32).zeros(0, 1025) / a).shape.should eq([0, 1025])
  end
end
