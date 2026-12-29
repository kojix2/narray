require "../spec_helper"

private def check_products(_type : T.class) forall T
  [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 1025].each do |width|
    shape = [5, width]
    a = NArray(T).new(shape, Array.new(5 * width) { |i| T.new(i % 13 - 5) / T.new(7) })
    b = NArray(T).new(shape, Array.new(5 * width) { |i| T.new(i % 19 - 7) / T.new(3) })
    product = a * b
    a.mulsum(b).should eq(product.data.sum)
    a.inner(b).should eq(product.sum(axis: 1))
    [-2, -1, 0, 1].each do |axis|
      [true, false].each do |keepdims|
        result = a.mulsum(b, axis: axis, keepdims: keepdims)
        expected = product.sum(axis: axis, keepdims: keepdims)
        result.shape.should eq(expected.shape)
        result.data.should eq(expected.data)
      end
    end
  end

  # The second product rounds to one. Fusing it with -1 would leave a residue.
  epsilon = T::EPSILON
  one = T.new(1)
  a = NArray(T).new([2, 1], [-one, one + epsilon])
  b = NArray(T).new([2, 1], [one, one - epsilon])
  a.mulsum(b).should eq(T.zero)
  a.mulsum(b, axis: 0).data.should eq([T.zero])
  a.reshape(1, 2).inner(b.reshape(1, 2)).data.should eq([T.zero])
  large = T.new(1e20)
  c = NArray(T).new([4], [large, one, -large, one])
  c.mulsum(NArray(T).ones(4)).should eq(one)
end

describe "Floating-point product reductions" do
  it "keeps the product type, rounding and reduction order for both axes" do
    check_products(Float32)
    check_products(Float64)
    a = NArray(Float32).cast(3_f32)
    a.mulsum(a).should be_a(Float32)
    a.mulsum(a).should eq(9_f32)
    empty = NArray(Float64).zeros(0, 3)
    empty.mulsum(empty, axis: 0).should eq(NArray(Float64).zeros(3))
    empty.inner(empty).shape.should eq([0])
    expect_raises(ArgumentError) { empty.mulsum(empty, axis: 2) }
  end

  it "preserves NaNs, filtering, promotion, broadcasting and compound axes" do
    a = NArray(Float32)[[Float32::INFINITY, 2], [3, 4]]
    b = NArray(Float32)[[0, 1], [1, 1]]
    a.mulsum(b).nan?.should be_true
    a.mulsum(b, axis: 0)[0].nan?.should be_true
    a.mulsum(b, nan: true).should eq(9_f32)
    a.mulsum(b, axis: 0, nan: true).data.should eq([3_f32, 6_f32])
    b.mulsum(b, axis: [0, 1]).extract.should eq(3_f32)
    weights = NArray(Float64)[2, 3]
    expected = (b * weights).sum
    b.mulsum(weights).class.should eq(expected.class)
    b.mulsum(weights).should eq(expected)
    b.mulsum(NArray(Float32)[2, 3], axis: 1).data.should eq([3_f32, 5_f32])
  end

  it "handles snapshots and keeps only the output in the active arena" do
    a = NArray(Float64)[[1, 2, 3], [4, 5, 6]]
    snapshot = a[true, 1..2].transpose
    a.view[1] = 10
    snapshot.mulsum(snapshot).should eq(74.0)
    snapshot.inner(snapshot).data.should eq([29.0, 45.0])
    result, saved = NArray::Arena.open do
      result = a.mulsum(a, axis: 0)
      {result, result.copy}
    end
    expect_raises(NArray::Arena::ClosedError) { result[0] }
    saved.data.should eq([17.0, 125.0, 45.0])
  end
end
