require "../spec_helper"

describe NArray do
  it "copies large strided rows with an unaligned source offset" do
    width = 512
    source = NArray(Int32).new([width, width + 5], Array.new(width * (width + 5)) { |i| i })
    copied = source[true, 3...(3 + width)].copy
    copied.shape.should eq([width, width])
    copied.data.should eq(Array.new(width * width) { |i| i + 3 + (i // width) * 5 })
    source[0, 3] = -1
    copied[0, 0].should eq(3)
  end

  it "copies large contiguous data independently of the source" do
    source = NArray(Int32).new([512, 512]).seq(-37)
    copied = source.copy
    copied.shape.should eq([512, 512])
    copied.data.should eq(source.data)
    source[0, 0] = 100
    copied[0, 0].should eq(-37)
  end

  it "reads and writes slice and transpose snapshots independently of their source" do
    source = NArray(Int32)[[0, 1, 2], [3, 4, 5]]
    sliced = source.slice(true, 1..2)
    transposed = source.transpose
    row = transposed[1, true]
    sliced_view = sliced.view

    sliced[-1].should eq(5)
    transposed.at(2, 0).should eq(2)
    source.view[1] = 10
    sliced.to_a.should eq([1, 2, 4, 5])
    transposed.copy.to_a.should eq([0, 3, 1, 4, 2, 5])

    sliced_view[1, true] = NArray(Int32)[20, 21]
    sliced.to_a.should eq([1, 2, 20, 21])
    transposed.at_set(1, 1, 30)
    transposed.transpose.to_a.should eq([0, 1, 2, 3, 30, 5])
    row.to_a.should eq([1, 4])
    source.to_a.should eq([0, 10, 2, 3, 4, 5])
  end

  describe "Array#reshape" do
    it "isolates writes to either reshape while preserving explicit views" do
      source = NArray(Int32)[[1, 2], [3, 4]]
      source_view = source.view
      reshaped = source.reshape(4)
      reshaped_view = reshaped.view
      snapshot = reshaped.reshape(1, 4)

      source_view[1..2] = NArray(Int32)[9, 8]
      source.to_a.should eq([1, 9, 8, 4])
      reshaped.to_a.should eq([1, 2, 3, 4])

      reshaped_view.add!(10)
      reshaped.to_a.should eq([11, 12, 13, 14])
      snapshot.to_a.should eq([1, 2, 3, 4])
      source.to_a.should eq([1, 9, 8, 4])
    end

    it "keeps a snapshot stable when a map block updates its source" do
      source = NArray(Int32)[1, 2, 3]
      snapshot = source.reshape(1, 3)
      mapped = source.map do |value|
        source[1] = 7 if value == 1
        value
      end

      mapped.to_a.should eq([1, 7, 3])
      snapshot.to_a.should eq([1, 2, 3])
    end

    it "isolates binary stores and in-place math" do
      source = NArray(Float64)[1.0, 4.0, 9.0, 16.0]
      reshaped = source.reshape(2, 2)
      NArray::Math.sqrt!(reshaped)
      reshaped.to_a.should eq([1.0, 2.0, 3.0, 4.0])
      source.to_a.should eq([1.0, 4.0, 9.0, 16.0])

      saved = reshaped.reshape(4)
      reshaped.store_binary(NArray(Float64).zeros(4).to_binary)
      reshaped.to_a.should eq([0.0, 0.0, 0.0, 0.0])
      saved.to_a.should eq([1.0, 2.0, 3.0, 4.0])
    end

    it "reshapes a 1D array to 2D" do
      arr = NArray(Int32).arange(0, 6)
      reshaped = arr.reshape([2, 3])

      reshaped.shape.should eq([2, 3])
      reshaped.ndim.should eq(2)
      reshaped.size.should eq(6)
      reshaped.data.should eq([0, 1, 2, 3, 4, 5])
    end

    it "reshapes a 2D array to 1D" do
      arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      reshaped = arr.reshape([6])

      reshaped.shape.should eq([6])
      reshaped.ndim.should eq(1)
      reshaped.size.should eq(6)
      reshaped.data.should eq([1, 2, 3, 4, 5, 6])
    end

    it "raises an error if the new shape has a different number of elements" do
      arr = NArray(Int32).arange(0, 6)

      expect_raises(ArgumentError, /Cannot reshape/) do
        arr.reshape([2, 4])
      end
    end
  end

  describe "Array#reshape!" do
    it "reshapes a 1D array to 2D in-place" do
      arr = NArray(Int32).arange(0, 6)
      original_data = arr.data.dup
      result = arr.reshape!([2, 3])

      # Check that the result is the same object
      result.should be(arr)

      # Check that the shape was updated
      arr.shape.should eq([2, 3])
      arr.ndim.should eq(2)
      arr.size.should eq(6)

      # Check that the data was not changed
      arr.data.should eq(original_data)
    end

    it "reshapes a 2D array to 1D in-place" do
      arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      original_data = arr.data.dup
      result = arr.reshape!([6])

      # Check that the result is the same object
      result.should be(arr)

      # Check that the shape was updated
      arr.shape.should eq([6])
      arr.ndim.should eq(1)
      arr.size.should eq(6)

      # Check that the data was not changed
      arr.data.should eq(original_data)
    end

    it "raises an error if the new shape has a different number of elements" do
      arr = NArray(Int32).arange(0, 6)

      expect_raises(ArgumentError, /Cannot reshape/) do
        arr.reshape!([2, 4])
      end
    end
  end

  describe "Array#transpose" do
    it "transposes a 1D array" do
      arr = NArray(Int32).arange(0, 3)
      transposed = arr.transpose

      transposed.shape.should eq([3])
      transposed.data.should eq([0, 1, 2])
    end

    it "transposes a 2D array" do
      arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      transposed = arr.transpose

      transposed.shape.should eq([3, 2])
      transposed.data.should eq([1, 4, 2, 5, 3, 6])
    end

    it "transposes a 3D array" do
      arr = NArray.new([2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8])
      transposed = arr.transpose

      transposed.shape.should eq([2, 2, 2])
      transposed.data.should eq([1, 5, 3, 7, 2, 6, 4, 8])
    end

    it "transposes planes beyond the edges of a full tile" do
      source = NArray(Int32).new(19, 2, 21).seq
      transposed = source.transpose

      transposed.shape.should eq([21, 2, 19])
      transposed.data.each_with_index do |value, index|
        column, row = (index // 19).divmod(2)
        value.should eq(source[index % 19, row, column])
      end
    end

    it "copies contiguous tails and preserves element order under arbitrary permutations" do
      source = NArray(Int32).new(2, 3, 4, 5).seq
      runs = source.transpose(1, 0, 2, 3)
      axes = source.transpose(2, 0, 3, 1)

      runs.shape.should eq([3, 2, 4, 5])
      axes.shape.should eq([4, 2, 5, 3])
      source.data.each_with_index do |value, index|
        leading, fourth = index.divmod(5)
        pair, third = leading.divmod(4)
        first, second = pair.divmod(3)
        runs[second, first, third, fourth].should eq(value)
        axes[third, first, fourth, second].should eq(value)
      end
    end
  end

  describe "Array#transpose!" do
    it "does nothing for a 1D array" do
      arr = NArray(Int32).arange(0, 3)
      original_data = arr.data.dup
      original_shape = arr.shape.dup
      result = arr.transpose!

      # Check that the result is the same object
      result.should be(arr)

      # Check that nothing changed
      arr.shape.should eq(original_shape)
      arr.data.should eq(original_data)
    end

    it "transposes a 2D array in-place" do
      arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      result = arr.transpose!

      # Check that the result is the same object
      result.should be(arr)

      # Check that the shape was updated
      arr.shape.should eq([3, 2])

      # Check that the data was updated correctly
      arr.data.should eq([1, 4, 2, 5, 3, 6])
    end

    it "transposes a 3D array in-place" do
      arr = NArray.new([2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8])
      result = arr.transpose!

      # Check that the result is the same object
      result.should be(arr)

      # Check that the shape was updated
      arr.shape.should eq([2, 2, 2])

      # Check that the data was updated correctly
      arr.data.should eq([1, 5, 3, 7, 2, 6, 4, 8])
    end
  end

  it "takes independent snapshots after undoing the transpose of a projected matrix" do
    original = NArray(Int32).new([3, 5]).seq
    transposed = original.transpose
    transposed.data[1].should eq(5)
    restored = transposed.transpose([1, 0])
    reshaped = transposed.reshape([3, 5])
    reshaped.transpose.data.should eq(reshaped.copy.transpose.data)
    restored.data.should eq(original.data)
    original[0, 0] = -1
    restored[0, 0].should eq(0)
    restored[1, 2] = -2
    original[1, 2].should eq(7)
    transposed[2, 1].should eq(7)

    packed = NArray(Bool)[[false, true, false], [true, true, true]]
    restored_bits = packed.transpose.transpose
    restored_bits.data.should eq(packed.data)
    restored_bits[0, 0] = true
    packed[0, 0].should be_false
  end

  describe ".zeros" do
    it "preserves zero storage semantics across materializing and shared operations" do
      array = NArray(Float64).zeros(60, 19)
      view = array.view
      snapshot = array.reshape(array.size)
      view[59, 18].should eq(0.0)
      array[59, 18] = 17.0
      view[59, 18].should eq(17.0)
      snapshot.sum.should eq(0.0)
      copy = snapshot.copy
      copy[0] = 4.0
      snapshot[0].should eq(0.0)
      array.transpose[18, 59].should eq(17.0)

      packed = NArray(Bool).zeros(100, 333)
      packed.count_true.should eq(0)
      packed[99, 332] = true
      packed.count_true.should eq(1)
    end
  end

  it "packs floating equality in logical order and preserves IEEE comparisons in the tail" do
    special = [Float32::NAN, -0_f32, 0_f32, Float32::INFINITY, -Float32::INFINITY, 5_f32]
    first = Array.new(33 * 37) { |i| special[i % special.size] }
    second = Array.new(33 * 37) { |i| special[(i + (i % 11 == 0 ? 1 : 0)) % special.size] }
    left = NArray(Float32).new([33, 37], first).transpose
    right = NArray(Float32).new([33, 37], second).transpose
    mask = left.eq(right)
    expected = left.data.zip(right.data).map { |a, b| a == b }
    mask.shape.should eq([37, 33])
    mask.data.should eq(expected)
    mask.count_true.should eq(expected.count(true))
  end

  it "packs Int32 equality across complete words and a partial word" do
    values = [Int32::MIN, Int32::MAX, -1, 0, 1]
    first = Array.new(33 * 37) { |i| values[i % values.size] }
    second = first.map_with_index { |value, i| i % 7 == 0 ? value &+ 1 : value }
    left = NArray(Int32).new([33, 37], first).transpose
    right = NArray(Int32).new([33, 37], second).transpose
    expected = left.data.zip(right.data).map { |a, b| a == b }
    mask = left.eq(right)
    mask.shape.should eq([37, 33])
    mask.data.should eq(expected)
    mask.count_true.should eq(expected.count(true))
  end

  describe ".concatenate" do
    it "copies unequal widths into rows of a large result" do
      rows = 1024
      left = NArray(Float64).new([rows, 64]).seq(-9)
      empty = NArray(Float64).new([rows, 0])
      right = NArray(Float64).new([rows, 128]).seq(14)
      result = NArray.concatenate([left, empty, right], axis: 1)
      result.shape.should eq([rows, 192])
      expected = Array.new(rows * 192) do |i|
        row, column = i.divmod(192)
        column < 64 ? (row * 64 + column - 9).to_f64 : (row * 128 + column - 64 + 14).to_f64
      end
      result.data.should eq(expected)
    end

    it "concatenates 1D arrays along axis 0" do
      a = NArray.new([3], [1, 2, 3])
      b = NArray.new([3], [4, 5, 6])
      c = NArray.concatenate([a, b])

      c.shape.should eq([6])
      c.data.should eq([1, 2, 3, 4, 5, 6])
    end

    it "concatenates 2D arrays along axis 0" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      b = NArray.new([1, 3], [7, 8, 9])
      c = NArray.concatenate([a, b])

      c.shape.should eq([3, 3])
      c.data.should eq([1, 2, 3, 4, 5, 6, 7, 8, 9])
    end

    it "concatenates 2D arrays along axis 1" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([2, 3], [5, 6, 7, 8, 9, 10])
      c = NArray.concatenate([a, b], 1)

      c.shape.should eq([2, 5])
      c.data.should eq([1, 2, 5, 6, 7, 3, 4, 8, 9, 10])
    end

    it "copies reference elements and skips empty runs on an inner axis" do
      a = NArray(String)[["a", "b"], ["c", "d"]]
      empty = NArray(String).new([2, 0], [] of String)
      b = NArray(String).new([2, 1], ["e", "f"])

      result = NArray.concatenate([empty, a, empty, b], axis: -1)
      result.shape.should eq([2, 3])
      result.data.should eq(["a", "b", "e", "c", "d", "f"])
      result[0] = "changed"
      a[0].should eq("a")
      NArray.concatenate([empty, empty], axis: 1).shape.should eq([2, 0])
    end

    it "concatenates boolean runs across word boundaries" do
      a = NArray(Bool).ones(2, 33)
      b = NArray(Bool).zeros(2, 2)
      empty = NArray(Bool).zeros(2, 0)
      result = NArray.concatenate([a, empty, b], axis: 1)

      result.shape.should eq([2, 35])
      result.data.should eq((Array(Bool).new(33, true) + [false, false]) * 2)
      result.count_true.should eq(66)
      result[32] = false
      a[32].should be_true
    end

    it "raises an error if arrays have different shapes except for the concatenation axis" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([3, 3], [5, 6, 7, 8, 9, 10, 11, 12, 13])

      expect_raises(ArgumentError, /All arrays must have the same shape/) do
        NArray.concatenate([a, b])
      end
    end
  end

  describe ".vstack" do
    it "stacks 1D arrays vertically" do
      a = NArray.new([3], [1, 2, 3])
      b = NArray.new([3], [4, 5, 6])
      c = NArray.vstack([a, b])

      c.shape.should eq([2, 3])
      c.data.should eq([1, 2, 3, 4, 5, 6])
    end

    it "stacks 2D arrays vertically" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      b = NArray.new([1, 3], [7, 8, 9])
      c = NArray.vstack([a, b])

      c.shape.should eq([3, 3])
      c.data.should eq([1, 2, 3, 4, 5, 6, 7, 8, 9])
    end
  end

  describe ".hstack" do
    it "stacks 1D arrays horizontally" do
      a = NArray.new([3], [1, 2, 3])
      b = NArray.new([3], [4, 5, 6])
      c = NArray.hstack([a, b])

      c.shape.should eq([6])
      c.data.should eq([1, 2, 3, 4, 5, 6])
    end

    it "stacks 2D arrays horizontally" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([2, 3], [5, 6, 7, 8, 9, 10])
      c = NArray.hstack([a, b])

      c.shape.should eq([2, 5])
      c.data.should eq([1, 2, 5, 6, 7, 3, 4, 8, 9, 10])
    end
  end

  describe "Mask operations" do
    describe "Array#mask" do
      it "returns elements where mask is true" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = NArray.new([5], [true, false, true, false, true])
        result = arr.mask(mask)

        result.shape.should eq([3])
        result.data.should eq([1, 3, 5])
      end

      it "raises an error if mask shape does not match array shape" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = NArray.new([3], [true, false, true])

        expect_raises(ArgumentError, /Mask shape/) do
          arr.mask(mask)
        end
      end

      it "works with a block condition" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        result = arr.mask { |x| x > 2 }

        result.shape.should eq([3])
        result.data.should eq([3, 4, 5])
      end
    end

    describe "Array#mask_set" do
      it "sets elements where mask is true to a value" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = NArray.new([5], [true, false, true, false, true])
        arr.mask_set(mask, 0)

        arr.data.should eq([0, 2, 0, 4, 0])
      end

      it "sets elements where mask is true to values from another array" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = NArray.new([5], [true, false, true, false, true])
        values = NArray.new([3], [10, 20, 30])
        arr.mask_set(mask, values)

        arr.data.should eq([10, 2, 20, 4, 30])
      end

      it "raises an error if mask shape does not match array shape" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = NArray.new([3], [true, false, true])

        expect_raises(ArgumentError, /Mask shape/) do
          arr.mask_set(mask, 0)
        end
      end

      it "raises an error if values array size does not match true count in mask" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = NArray.new([5], [true, false, true, false, true])
        values = NArray.new([2], [10, 20])

        expect_raises(ArgumentError, /Values array size/) do
          arr.mask_set(mask, values)
        end
      end

      it "works with a block condition" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        arr.mask_set(0) { |x| x > 2 }

        arr.data.should eq([1, 2, 0, 0, 0])
      end
    end
  end

  describe "Comparison operations" do
    describe "Array#eq" do
      it "returns a boolean mask for equality with a value" do
        arr = NArray.new([5], [1, 2, 3, 2, 1])
        mask = arr.eq(2)

        mask.shape.should eq([5])
        mask.data.should eq([false, true, false, true, false])
      end
    end

    describe "Array#ne" do
      it "returns a boolean mask for inequality with a value" do
        arr = NArray.new([5], [1, 2, 3, 2, 1])
        mask = arr.ne(2)

        mask.shape.should eq([5])
        mask.data.should eq([true, false, true, false, true])
      end
    end

    describe "Array#gt" do
      it "returns a boolean mask for greater than a value" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = arr.gt(3)

        mask.shape.should eq([5])
        mask.data.should eq([false, false, false, true, true])
      end
    end

    describe "Array#ge" do
      it "returns a boolean mask for greater than or equal to a value" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = arr.ge(3)

        mask.shape.should eq([5])
        mask.data.should eq([false, false, true, true, true])
      end
    end

    describe "Array#lt" do
      it "returns a boolean mask for less than a value" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = arr.lt(3)

        mask.shape.should eq([5])
        mask.data.should eq([true, true, false, false, false])
      end
    end

    describe "Array#le" do
      it "returns a boolean mask for less than or equal to a value" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])
        mask = arr.le(3)

        mask.shape.should eq([5])
        mask.data.should eq([true, true, true, false, false])
      end
    end

    describe "Array comparison operations between arrays" do
      it "compares arrays with eq" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [1, 3, 3])
        mask = a.eq(b)

        mask.shape.should eq([3])
        mask.data.should eq([true, false, true])
      end

      it "compares arrays with ne" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [1, 3, 3])
        mask = a.ne(b)

        mask.shape.should eq([3])
        mask.data.should eq([false, true, false])
      end

      it "compares arrays with gt" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a.gt(b)

        mask.shape.should eq([3])
        mask.data.should eq([true, false, false])
      end

      it "compares arrays with broadcasting" do
        a = NArray.new([2, 1], [1, 2])
        b = NArray.new([1, 3], [0, 1, 2])
        mask = a.gt(b)

        mask.shape.should eq([2, 3])
        mask.data.should eq([true, false, false, true, true, false])
      end

      it "compares arrays with ge" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a.ge(b)

        mask.shape.should eq([3])
        mask.data.should eq([true, true, false])
      end

      it "compares arrays with lt" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a.lt(b)

        mask.shape.should eq([3])
        mask.data.should eq([false, false, true])
      end

      it "compares arrays with le" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a.le(b)

        mask.shape.should eq([3])
        mask.data.should eq([false, true, true])
      end
    end

    describe "Array comparison operations with operators" do
      it "compares the shape and values of entire arrays" do
        a = NArray(Int32)[1, 2]
        equal = NArray(Float64)[1, 2]
        different_values = NArray(Int32)[1, 3]
        different_shape = NArray.new([1, 2], [1, 2])

        matches : Bool = a == equal
        matches.should be_true
        (a != equal).should be_false
        (a == different_values).should be_false
        (a != different_values).should be_true
        (a == different_shape).should be_false
        (a != different_shape).should be_true
      end

      it "casts scalars to the element type when comparing zero-dimensional arrays" do
        scalar = NArray(Int32).cast(1)

        (scalar == 1).should be_true
        (scalar != 1).should be_false
        (scalar == 1.9).should be_true
        (scalar == 2).should be_false
        (scalar != 2).should be_true
        (scalar == NArray(Int32)[1]).should be_false
      end

      it "treats scalars and one-element vectors as different shapes" do
        vector = NArray(Int32)[1]

        (vector == 1).should be_false
        (vector != 1).should be_true
      end

      it "treats NaN as unequal in structural comparisons" do
        scalar = NArray(Float64).cast(Float64::NAN)

        (scalar == Float64::NAN).should be_false
        (scalar != Float64::NAN).should be_true
        (scalar == scalar.copy).should be_false
      end

      it "compares arrays with > operator" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a > b

        mask.shape.should eq([3])
        mask.data.should eq([true, false, false])
      end

      it "compares arrays with >= operator" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a >= b

        mask.shape.should eq([3])
        mask.data.should eq([true, true, false])
      end

      it "compares arrays with < operator" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a < b

        mask.shape.should eq([3])
        mask.data.should eq([false, false, true])
      end

      it "compares arrays with <= operator" do
        a = NArray.new([3], [1, 2, 3])
        b = NArray.new([3], [0, 2, 4])
        mask = a <= b

        mask.shape.should eq([3])
        mask.data.should eq([false, true, true])
      end

      it "compares arrays with scalars using ordering operators" do
        arr = NArray.new([5], [1, 2, 3, 4, 5])

        (arr > 3).data.should eq([false, false, false, true, true])
        (arr >= 3).data.should eq([false, false, true, true, true])
        (arr < 3).data.should eq([true, true, false, false, false])
        (arr <= 3).data.should eq([true, true, true, false, false])
      end

      it "compares arrays with broadcasting using operators" do
        a = NArray.new([2, 1], [1, 2])
        b = NArray.new([1, 3], [0, 1, 2])

        mask = a > b
        mask.shape.should eq([2, 3])
        mask.data.should eq([true, false, false, true, true, false])

        mask = a >= b
        mask.shape.should eq([2, 3])
        mask.data.should eq([true, true, false, true, true, true])

        mask = a < b
        mask.shape.should eq([2, 3])
        mask.data.should eq([false, false, true, false, false, false])

        mask = a <= b
        mask.shape.should eq([2, 3])
        mask.data.should eq([false, true, true, false, false, true])
      end
    end
  end
end
