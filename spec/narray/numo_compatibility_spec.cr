require "../spec_helper"

describe "Numo-style NArray operations" do
  it "constructs and converts typed rectangular arrays and scalars" do
    a = NArray(Float64)[[1, 2, 3], [4, 5, 6]]
    a.shape.should eq([2, 3])
    a.to_a(Array(Array(Float64))).should eq([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    a.to_i.data.should eq([1, 2, 3, 4, 5, 6])
    a.to_c[0].should eq(Complex.new(1))
    NArray(Int32).asarray([[1, 2], [3, 4]]).shape.should eq([2, 2])
    NArray(Float64).cast(2).extract.should eq(2.0)
    NArray(Int32)[[1, 2], [3, 4]].data.should eq([1, 2, 3, 4])
    NArray(Int32).cast(2).extract.should eq(2)
    NArray(Int32).asarray(2).shape.should eq([1])
    NArray(Float64).asarray(NArray(Float64).cast(2)).data.should eq([2.0])
    NArray(Float64)[].shape.should eq([0])
    NArray(Float64).zeros(2, 3).shape.should eq([2, 3])
    NArray(Float64)[1, 2.5].data.should eq([1.0, 2.5])
    NArray(Float64).zeros(2).fill(3).data.should eq([3.0, 3.0])
    NArray(Int32)[1..3].data.should eq([1, 2, 3])
    NArray(Int32).new(2, 2).seq(1, 2).data.should eq([1, 3, 5, 7])
    NArray(Int32).eye(2, 3, k: 1).data.should eq([0, 1, 0, 0, 0, 1])
    NArray(Float64).logspace(0, 2, 3).data.should eq([1.0, 10.0, 100.0])
    NArray(Float64).linspace(2, 4, 1).data.should eq([2.0])
    NArray(Float64).new.seq.extract.should eq(0.0)
    NArray(Bool).ones(2, 2).data.should eq([true, true, true, true])
    expect_raises(ArgumentError) { NArray(Float64).cast([[1, 2], [3]]) }
    expect_raises(ArgumentError) { NArray(Float64).zeros([-1, -1]) }
  end

  it "indexes and assigns scalars, ranges, index lists, and masks" do
    a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
    a[-1].should eq(6)
    a[-1, -2].should eq(5)
    a[0, true].shape.should eq([3])
    a[NArray(Int32)[[0, 1], [3, 5]]].data.should eq([1, 2, 4, 6])
    a.at(NArray(Int32)[0, 1], NArray(Int32)[2, 0]).data.should eq([3, 4])
    indices = NArray(Int32)[[0, -1], [-2, 2]].transpose
    source = a.transpose
    source[indices].shape.should eq([2, 2])
    source[indices].data.should eq([1, 3, 6, 2])
    source[NArray(Int32).zeros(0)].empty?.should be_true
    expect_raises(IndexError) { source[NArray(Int32)[6]] }
    a.slice(0, true).shape.should eq([1, 3])
    a[true, [2, 0]].data.should eq([3, 1, 6, 4])
    a[..2].data.should eq([1, 2, 3])
    a[2..].data.should eq([3, 4, 5, 6])
    a[true, 3...3].shape.should eq([2, 0])
    a[true, 2...1].shape.should eq([2, 0])
    a.at_set(-1, -2, 7).data.should eq([1, 2, 3, 4, 7, 6])
    a[0, 1] = 8
    a[1..2] = 9
    a[true, 1] = NArray(Int32)[10, 20]
    a[a.gt(10)] = 0
    a.data.should eq([1, 10, 9, 4, 0, 6])
    a[a.lt(5)].data.should eq([1, 4, 0])
    view = a.view
    view[NArray(Int32)[0, 5]] = a[NArray(Int32)[5, 0]]
    a.data.should eq([6, 10, 9, 4, 0, 1])
    expect_raises(IndexError) { a[true, ...-4] }
  end

  it "permutes and concatenates nonsquare arrays of rank three" do
    a = NArray(Int32).new(2, 3, 4).seq
    a.transpose.shape.should eq([4, 3, 2])
    a.transpose[3, 2, 1].should eq(23)
    a.transpose(1, 2, 0)[2, 3, 1].should eq(23)
    a.swapaxes(0, -1)[3, 2, 1].should eq(23)
    a.transpose!(1, 0, 2).shape.should eq([3, 2, 4])
    a.reshape(2, -1).shape.should eq([2, 12])
    expect_raises(ArgumentError) { a.transpose(0, 0, 1) }
    expect_raises(ArgumentError) { a.reshape!([-1, -1]) }
    a.shape.should eq([3, 2, 4])

    a = NArray(Int32).new(2, 2, 3).seq
    b = NArray(Int32).new(2, 1, 3).seq(100)
    c = NArray.concatenate([a, b], axis: -2)
    c.shape.should eq([2, 3, 3])
    c.data.should eq([0, 1, 2, 3, 4, 5, 100, 101, 102, 6, 7, 8, 9, 10, 11, 103, 104, 105])
    c.concatenate(NArray(Int32).zeros(2, 0, 3), axis: 1).data.should eq(c.data)
    expect_raises(ArgumentError) { NArray.vstack([NArray(Int32)[1, 2], NArray(Int32)[3]]) }
    NArray.dstack([NArray(Int32)[1, 2], NArray(Int32)[3, 4]]).shape.should eq([1, 2, 2])
    NArray.column_stack([NArray(Int32)[1, 2], NArray(Int32)[3, 4]]).data.should eq([1, 3, 2, 4])
  end

  it "reorders and splits axes, including empty selections" do
    a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
    a.rot90.data.should eq([3, 6, 2, 5, 1, 4])
    a.flipud.data.should eq([4, 5, 6, 1, 2, 3])
    a.fliplr.data.should eq([3, 2, 1, 6, 5, 4])
    a.hsplit([0, 1, 3]).map(&.shape).should eq([[2, 0], [2, 1], [2, 2], [2, 0]])
    a.repeat([0, 2, 1], axis: -1).data.should eq([2, 2, 3, 5, 5, 6])
    a.repeat(2).data.should eq([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    a.tile(2, 1).data.should eq(a.data + a.data)
    a.delete(-2, 1).data.should eq([1, 3, 4, 6])
    a.delete(0..1).data.should eq([3, 4, 5, 6])
    a.insert(1, 0, axis: 0).data.should eq([1, 2, 3, 0, 0, 0, 4, 5, 6])
    a.append(a, axis: 0).shape.should eq([4, 3])
    a.diff(2).data.should eq([0, 0])
    a.diff(3).shape.should eq([2, 0])
    rows = [] of Array(Int32)
    a.each_over_axis { |row| rows << row.data }
    rows.should eq([[1, 2, 3], [4, 5, 6]])
  end

  it "reduces axes with occupied and empty groups" do
    a = NArray(Float64)[[1, 2, 3], [4, 5, 6]]
    a.sum(axis: 0, keepdims: true).shape.should eq([1, 3])
    a.sum(axis: -1).data.should eq([6.0, 15.0])
    a.prod(axis: 0).data.should eq([4.0, 10.0, 18.0])
    a.mean(axis: {0, 1}).extract.should eq(3.5)
    a.median(axis: 0).data.should eq([2.5, 3.5, 4.5])
    a.percentile(50, axis: -1).data.should eq([2.0, 5.0])
    a.ptp(axis: 1).data.should eq([2.0, 2.0])
    a.var.should eq(3.5)
    a.stddev(axis: -1).data.should eq([1.0, 1.0])
    a.rms(axis: 0)[0].should be_close(Math.sqrt(8.5), 1e-12)
    a.cumsum.data.should eq([1.0, 3.0, 6.0, 10.0, 15.0, 21.0])
    a.cumprod(axis: 0).data.should eq([1.0, 2.0, 3.0, 4.0, 10.0, 18.0])
    a.min_index(axis: 1).data.should eq([0, 3])
    a.argmin(axis: 1).data.should eq([0, 0])
    a.max_index(axis: 1).data.should eq([2, 5])
    a.argmax(axis: 0).data.should eq([1, 1, 1])
    a.minmax(axis: 1)[0].data.should eq([1.0, 4.0])
    a.reshape(2, 1, 3).sum(axis: [0, 2]).data.should eq([21.0])
    NArray(Float64).new(0, 3).sum(axis: 0).data.should eq([0.0, 0.0, 0.0])
    NArray(Float64).new(0, 3).prod(axis: 0).data.should eq([1.0, 1.0, 1.0])
    b = NArray(Float64)[1.0, Float64::NAN, 3.0]
    b.mean.nan?.should be_true
    b.mean(nan: true).should eq(2.0)
    b.kahan_sum(nan: true).should eq(4.0)
    b.min.should eq(1.0)
    b.min(nan: true).nan?.should be_true
    b.median.should eq(2.0)
    b.median(nan: true).nan?.should be_true
    rows = NArray(Float64)[[1.0, Float64::NAN], [3.0, 5.0]]
    rows.median(axis: 1).data.should eq([1.0, 4.0])
    propagated = rows.median(axis: 1, nan: true)
    propagated[0].nan?.should be_true
    propagated[1].should eq(4.0)
    NArray(Int64)[Int64::MAX - 1, Int64::MAX].median.should eq(Int64::MAX - 1)
    b.cumsum(nan: true).data.should eq([1.0, 1.0, 4.0])
    NArray(Int8)[100_i8, 100_i8].mean.should eq(100)
  end

  it "sorts with relative argsort and flat sort_index" do
    a = NArray(Int32)[[6, 1, 4], [2, 5, 3]]
    a.sort.data.should eq([1, 2, 3, 4, 5, 6])
    a.argsort.data.should eq([1, 2, 0, 0, 2, 1])
    a.sort_index(axis: 1).data.should eq([1, 2, 0, 3, 5, 4])
    a.sort(axis: 0).data.should eq([2, 1, 3, 6, 5, 4])
    a.bincount(minlength: 8).shape.should eq([2, 8])
    a.bincount(NArray(Float64)[1, 2, 3])[1, 5].should eq(2.0)
  end

  it "contracts vectors and batches and builds diagonal matrices" do
    a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
    b = NArray(Int32)[1, 2, 3]
    a.dot(b).data.should eq([14, 32])
    b.dot(b).extract.should eq(14)
    a.dot(b.reshape(3, 1).to_f).data.should eq([14.0, 32.0])
    a.expand_dims(0).dot(a.transpose).data.should eq([14, 32, 32, 77])
    a.dot(a.transpose.expand_dims(0)).shape.should eq([1, 2, 2])
    NArray(Float64).zeros(2, 0).dot(NArray(Float64).zeros(0, 3)).data.should eq([0.0] * 6)
    a.inner(a).data.should eq([14, 77])
    b.outer(b).data.should eq([1, 2, 3, 2, 4, 6, 3, 6, 9])
    b.kron(NArray(Int32)[5, 6]).data.should eq([5, 6, 10, 12, 15, 18])
    a.diagonal(1).data.should eq([2, 6])
    b.diag(-1).diagonal(-1).data.should eq(b.data)
    a.trace.extract.should eq(6)
    a.tril.data.should eq([1, 0, 0, 4, 5, 0])
    a.triu.data.should eq([1, 2, 3, 0, 5, 6])
    a.diag_indices(1).data.should eq([1, 5])
    a.triu_indices(1).data.should eq([1, 2, 5])
    a.tril_indices(-1).data.should eq([3])
    a.cov.data.should eq([1.0, 1.0, 1.0, 1.0])
    a.cov(fweights: NArray(Int32)[1, 1, 1]).data.should eq(a.cov.data)
    a.cov(aweights: NArray(Float64)[1, 1, 1]).data.should eq(a.cov.data)
  end

  it "applies numerical and boolean operations across broadcast shapes" do
    a = NArray(Float64)[1, 2, 3]
    a.pow(2).data.should eq([1.0, 4.0, 9.0])
    a.square.data.should eq(a.pow(2).data)
    a.reciprocal.data[1].should eq(0.5)
    a.poly(1, 2).data.should eq([3.0, 5.0, 7.0])
    a.clip(1.5, 2.5).data.should eq([1.5, 2.0, 2.5])
    NArray(Float64).minimum(a, NArray(Float64)[2]).data.should eq([1.0, 2.0, 2.0])
    (a % 2).data.should eq([1.0, 0.0, 1.0])
    a.divmod(2)[0].data.should eq([0.5, 1.0, 1.5])
    (NArray(Float64)[-3.5] % 2).data.should eq([-1.5])
    a.close_to(2.0).data.should eq([false, true, false])
    NArray::Math.log1p(a)[0].should be_close(Math.log(2.0), 1e-12)
    NArray::Math.hypot(NArray(Float64)[3], NArray(Float64)[4])[0].should eq(5.0)
    NArray::Math.frexp(a)[1].data.should eq([1, 2, 2])
    a.copysign(-1).data.should eq([-1.0, -2.0, -3.0])
    NArray(Float64)[-1.5, 2.5].round.data.should eq([-2.0, 3.0])
    NArray(Float64)[-1.5, 2.5].rint.data.should eq([-2.0, 2.0])
    NArray(Float64)[Float64::NAN, Float64::INFINITY, -0.0].isfinite.data.should eq([false, false, true])
    NArray(Float64)[-0.0, 0.0].signbit.data.should eq([true, false])
    NArray(Float64)[1.5, -1.5].modf[0].data.should eq([0.5, -0.5])
    a.format("%.1f").data.should eq(["1.0", "2.0", "3.0"])

    bits = NArray(Bool)[[1, 0], [0, 1]]
    (~bits).data.should eq([false, true, true, false])
    (bits & NArray(Bool)[1, 0]).data.should eq([true, false, false, false])
    bits.count_true(axis: 0).data.should eq([1, 1])
    bits.all?(axis: 1).data.should eq([false, false])
    bits.where.data.should eq([0, 3])
    bits.where2[1].data.should eq([1, 2])
    bits.mask(NArray(Float64)[[1, 2], [3, 4]]).data.should eq([1.0, 4.0])
    bits.cast_to(Int32).data.should eq([1, 0, 0, 1])
    (NArray(Bool).zeros(2, 0) | NArray(Bool)[1]).shape.should eq([2, 0])
  end

  it "uses Complex storage and reads binary data in a chosen byte order" do
    a = NArray(Complex)[Complex.new(3, 4), Complex.new(5, -12)]
    a.abs.data.should eq([5.0, 13.0])
    a.conj.imag.data.should eq([-4.0, 12.0])
    a.sign.data.should eq([Complex.new(1, 1), Complex.new(1, -1)])
    a.copysign(Complex.new(-1, 1)).data.should eq([Complex.new(-3, 4), Complex.new(-5, 12)])
    NArray(Complex)[Complex.new(0, -Float64::INFINITY)].isneginf.data.should eq([true])
    a.real = NArray(Float64)[2.0, 3.0]
    a.real.data.should eq([2.0, 3.0])
    a.mean.should eq(Complex.new(2.5, -4))
    a.dot(a).extract.should eq(Complex.new(-147, -56))
    NArray(Complex).from_binary(a.to_binary, [2]).data.should eq(a.data)

    a = NArray(Int16).parse("1 2; 3 4")
    a.shape.should eq([2, 2])
    bytes = a.to_binary(format: IO::ByteFormat::BigEndian)
    bytes.to_a.should eq([0, 1, 0, 2, 0, 3, 0, 4])
    NArray(Int16).from_binary(bytes, [2, 2], format: IO::ByteFormat::BigEndian).data.should eq(a.data)
    NArray(Bool).from_binary(NArray(Bool)[1, 0].to_binary).data.should eq([true, false])
    expect_raises(ArgumentError) { NArray(Int16).from_binary(Bytes[0]) }
  end

  it "preserves integer data when an in-place calculation raises" do
    a = NArray(Int32)[4, 8]
    expect_raises(DivisionByZeroError) { a.inplace / NArray(Int32)[2, 0] }
    a.data.should eq([4, 8])
  end

  it "accepts seeded random generators" do
    a = NArray(Float64).zeros(6).rand(Random.new(9))
    b = NArray(Float64).zeros(6).rand(Random.new(9))
    a.data.should eq(b.data)
    a.data.all? { |value| 0.0 <= value < 1.0 }.should be_true
    a.rand_norm(random: Random.new(9)).data.all?(&.finite?).should be_true
    complex = NArray(Complex).new(4).rand_norm(random: Random.new(9))
    complex.imag.data.any? { |value| !value.zero? }.should be_true
  end
end
