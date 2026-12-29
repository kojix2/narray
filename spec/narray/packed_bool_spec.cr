require "../spec_helper"

private def check_comparisons(type : T.class) forall T
  random = Random.new(42)
  [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025].each do |size|
    values = Array.new(size) { T.new(random.rand(-3..3)) }
    a = NArray(T).new([size], values)
    b = NArray(T).zeros(size)
    zero = T.zero
    a.eq(zero).data.should eq(values.map { |x| x == zero })
    a.ne(zero).data.should eq(values.map { |x| x != zero })
    (a > zero).data.should eq(values.map { |x| x > zero })
    (a >= zero).data.should eq(values.map { |x| x >= zero })
    (a < zero).data.should eq(values.map { |x| x < zero })
    (a <= zero).data.should eq(values.map { |x| x <= zero })
    a.eq(b).should eq(a.eq(zero))
    a.ne(b).should eq(a.ne(zero))
    a.gt(b).should eq(a.gt(zero))
    a.ge(b).should eq(a.ge(zero))
    a.lt(b).should eq(a.lt(zero))
    a.le(b).should eq(a.le(zero))
    a[a.gt(zero)].data.should eq(values.select { |x| x > zero })
  end
end

describe "Packed comparisons" do
  it "matches scalar predicates for full and partial words" do
    check_comparisons(Float32)
    check_comparisons(Float64)
    check_comparisons(Int32)
  end

  it "preserves IEEE comparisons and mixed scalar precision" do
    a = NArray(Float32)[Float32::NAN, -0_f32, 0_f32, Float32::INFINITY, -Float32::INFINITY]
    a.eq(0_f32).data.should eq([false, true, true, false, false])
    a.ne(0_f32).data.should eq([true, false, false, true, true])
    a.ge(0_f32).data.should eq([false, true, true, true, false])
    a.le(0_f32).data.should eq([false, true, true, false, true])
    a.gt(Float32::NAN).count_true.should eq(0)
    a.lt(Float32::NAN).count_true.should eq(0)
    NArray(Float32)[1].lt(1.000000001).data.should eq([true])
    NArray(Int32)[1, 2].lt(1.5).data.should eq([true, false])
    NArray(Bool)[true, false].ne(true).data.should eq([false, true])
  end

  it "reads views and projections without changing snapshot semantics" do
    a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
    snapshot = a[true, 1..2].transpose
    view = a.view
    a[1] = 10
    snapshot.gt(3).data.should eq([false, true, false, true])
    snapshot.eq(NArray(Int32)[[2, 5], [3, 6]]).count_true.should eq(4)
    snapshot.gt(3).shape.should eq([2, 2])
    view.gt(6).data.should eq([false, true, false, false, false, false])
    a.gt(NArray(Int32)[2, 3, 4]).data.should eq([false, true, false, true, true, true])
  end
end

describe "NArray(Bool)" do
  it "packs equality masks with zero padding across the AVX2 threshold" do
    [1023, 1024, 1025, 1055, 1056].each do |size|
      values = Array.new(size) { |i| i.even? ? -1 : i }
      ints = NArray(Int32).new([size], values)
      mask = ints.eq(NArray(Int32).full([size], -1))
      mask.count_true.should eq((size + 1) // 2)
      mask.to_binary.to_a.should eq(values.map { |v| v == -1 ? 1_u8 : 0_u8 })

      floats = NArray(Float32).new([size], Array.new(size) { |i| i.even? ? -0_f32 : Float32::NAN })
      floats.eq(NArray(Float32).zeros(size)).should eq(mask)
      floats.eq(floats).should eq(mask)
    end
  end

  it "preserves values, counts, and binary bytes on both sides of word boundaries" do
    [0, 1, 31, 32, 33, 63, 64, 65].each do |size|
      values = Array(Bool).new(size) { |index| index % 3 == 0 }
      mask = NArray(Bool).new([size], values)
      inverse = ~mask
      mask.data.should eq(values)
      inverse.data.should eq(values.map { |value| !value })
      mask.count(true).should eq(values.count(true))
      mask.count(false).should eq(values.count(false))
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
    nullable.count(true).should eq(1)
    nullable.count(false).should eq(0)
  end

  it "combines distinct packed masks across full and partial words" do
    shape = [3, 97]
    size = 291
    left = NArray(Bool).new(shape, Array(Bool).new(size, &.even?))
    right = NArray(Bool).new(shape, Array(Bool).new(size) { |i| i % 3 != 1 })
    results = {left & right, left | right, left ^ right}
    expected = left.data.zip(right.data)
    results[0].data.should eq(expected.map { |a, b| a & b })
    results[1].data.should eq(expected.map { |a, b| a | b })
    results[2].data.should eq(expected.map { |a, b| a ^ b })

    results.each do |result|
      result.shape.should eq(shape)
      result.count_true.should eq(result.data.count(true))
    end
    results[0][32] = false
    left[32].should be_true
    right[32].should be_true

    row = NArray(Bool).new([1, 97], right.data.first(97))
    (left & row).data.should eq(Array(Bool).new(size) { |i| left[i] & row[i % 97] })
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

  it "copies aligned and unaligned slices across packed-word boundaries" do
    [96, 97].each do |source_width|
      rows = 5
      values = Array(Bool).new(rows * source_width) { |i| (i * 37 + i // 7) % 11 < 5 }
      source = NArray(Bool).new([rows, source_width], values)

      [0, 1, 31, 32].each do |start|
        [1, 15, 31, 32, 33, 63, 64, 65].each do |width|
          next if start + width > source_width
          expected = Array(Bool).new(rows * width) do |index|
            row, column = index.divmod(width)
            values[row * source_width + start + column]
          end
          sliced = source[true, start...(start + width)]
          copy = sliced.copy
          copy.shape.should eq([rows, width])
          copy.data.should eq(expected)
          copy.count_true.should eq(expected.count(true))
          (~copy).count_true.should eq(expected.count(false))

          copy[0, 0] = !expected.first
          sliced[0, 0].should eq(expected.first)
          sliced.view[0, 0] = !expected.first
          source[0, start].should eq(expected.first)
          copy[0, 0].should eq(!expected.first)
        end
      end
    end
  end

  it "copies multi-axis packed runs and preserves logical order on transposes" do
    values = Array(Bool).new(2 * 3 * 5 * 7) { |i| (i * 13 + i // 9) % 17 < 7 }
    source = NArray(Bool).new([2, 3, 5, 7], values)
    sliced = source[true, 0..1, true, true]
    expected = values[0, 70] + values[105, 70]
    copied = sliced.copy
    copied.shape.should eq([2, 2, 5, 7])
    copied.data.should eq(expected)
    copied.count_true.should eq(expected.count(true))

    matrix = NArray(Bool).new([3, 33], values.first(99))
    transposed = matrix.transpose.copy
    transposed.shape.should eq([33, 3])
    transposed.data.should eq(Array(Bool).new(99) { |i| values[(i % 3) * 33 + i // 3] })
  end

  it "copies transposed packed matrices across tile and storage-word boundaries" do
    [0, 1, 7, 8, 9, 31, 32, 33, 65].each do |rows|
      [0, 1, 7, 8, 9, 31, 32, 33].each do |columns|
        values = Array(Bool).new(rows * columns) { |i| (i * 17 + i // 3) % 23 < 11 }
        source = NArray(Bool).new([rows, columns], values)
        actual = source.transpose.copy
        expected = Array(Bool).new(rows * columns) { |i| values[(i % rows) * columns + i // rows] }
        actual.shape.should eq([columns, rows])
        actual.data.should eq(expected)
        actual.count_true.should eq(values.count(true))
        (~actual).count_true.should eq(values.count(false))
      end
    end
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
