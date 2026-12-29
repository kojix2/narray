require "../spec_helper"

private def check_mask_lifetime(input)
  size = input.size
  outer, saved = NArray::Arena.open do
    parent = input.eq(input)
    child, copy = NArray::Arena.open do
      mask = input.eq(input)
      {mask, mask.copy}
    end
    expect_raises(NArray::Arena::ClosedError) { child[0] }
    parent.count_true.should eq(size)
    {parent, copy}
  end
  expect_raises(NArray::Arena::ClosedError) { outer.count_true }
  saved.count_true.should eq(size)
end

describe NArray::Arena do
  it "allocates equality masks in the innermost arena across the AVX2 threshold" do
    [1023, 1024, 1025].each do |size|
      check_mask_lifetime(NArray(Int32).ones(size))
      check_mask_lifetime(NArray(Float32).ones(size))
    end
  end

  it "allocates arithmetic, matrix products and packed masks in the scope" do
    input = NArray(Float64)[[1, 2], [3, 4]]
    sum, product, mask, saved = NArray::Arena.open do
      sum = input + input
      product = sum.matmul(input)
      mask = product.gt(20)
      product.data.should eq([14.0, 20.0, 30.0, 44.0])
      mask.data.should eq([false, false, true, true])
      {sum, product, mask, product.copy}
    end

    saved.data.should eq([14.0, 20.0, 30.0, 44.0])
    expect_raises(NArray::Arena::ClosedError) { sum[0] }
    expect_raises(NArray::Arena::ClosedError) { product.data }
    expect_raises(NArray::Arena::ClosedError) { mask.count(true) }
  end

  it "keeps arena ownership through views, cached projections and reverse transposes" do
    escaped_shared, escaped_snapshot, escaped_restored, escaped_mask = NArray::Arena.open(chunk_size: 32) do
      input = NArray(Float64)[[1, 2, 3], [4, 5, 6]]
      shared = input.view
      snapshot = input.reshape(6)
      transposed = input.transpose
      transposed.data.should eq([1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
      restored = transposed.transpose
      input[0] = 10.0
      shared[0].should eq(10.0)
      snapshot[0].should eq(1.0)
      restored[0].should eq(1.0)
      bool_view = NArray(Bool)[[true, false], [true, true]].transpose
      bool_view.count(true).should eq(3)
      bool_view.count(false).should eq(1)
      bool_view.data.should eq([true, true, false, true])
      {shared, snapshot, restored, bool_view}
    end

    expect_raises(NArray::Arena::ClosedError) { escaped_shared[0] = 1.0 }
    expect_raises(NArray::Arena::ClosedError) { escaped_snapshot.copy }
    expect_raises(NArray::Arena::ClosedError) { escaped_restored[0] }
    expect_raises(NArray::Arena::ClosedError) { escaped_mask.data }
    expect_raises(NArray::Arena::ClosedError) { escaped_mask.count(true) }
  end

  it "reuses cached projections without extending their lifetime or losing snapshot data" do
    escaped = NArray::Arena.open do
      original = NArray(Float32).new([1025, 2]).seq(1)
      snapshot = original.transpose
      divisor = NArray(Float32).full([2, 1025], 3_f32)
      expected = snapshot.copy
      snapshot.gt(100_f32).should eq(expected.gt(100_f32))

      # Materializing in a child scope must keep the parent as the owner.
      NArray::Arena.open { snapshot.data.should eq(expected.data) }
      original[0] = -1_f32
      snapshot.gt(100_f32).should eq(expected.gt(100_f32))
      (snapshot / divisor).should eq(expected / divisor)
      (snapshot / 3_f32).should eq(expected / 3_f32)
      snapshot.mulsum(divisor).should eq(expected.mulsum(divisor))
      divisor.mulsum(snapshot, axis: 0).should eq(divisor.mulsum(expected, axis: 0))
      snapshot.transpose[0].should eq(1_f32)
      snapshot
    end

    expect_raises(NArray::Arena::ClosedError) { escaped.gt(0_f32) }
    expect_raises(NArray::Arena::ClosedError) { escaped / 2_f32 }
    expect_raises(NArray::Arena::ClosedError) { escaped.mulsum(escaped) }
  end

  it "preserves the lifetime of preexisting arrays during writes and materialization" do
    input = NArray(Float64)[[1, 2], [3, 4]]
    snapshot = input.transpose
    expanded = NArray(Float64)[[2, 3]]
    empty = NArray(Float64).zeros(0, 2)
    mask = NArray(Bool)[[true, false], [true, true]]
    bool_snapshot = mask.transpose

    NArray::Arena.open do
      snapshot.data.should eq([1.0, 3.0, 2.0, 4.0])
      bool_snapshot.data.should eq([true, true, false, true])
      input.inplace + 1.0
      expanded.inplace + NArray(Float64).ones(2, 2)
      empty.transpose!
      mask[0] = false
    end

    input.data.should eq([2.0, 3.0, 4.0, 5.0])
    snapshot.data.should eq([1.0, 3.0, 2.0, 4.0])
    expanded.shape.should eq([2, 2])
    expanded.data.should eq([3.0, 4.0, 3.0, 4.0])
    empty.shape.should eq([2, 0])
    empty.data.should be_empty
    mask.data.should eq([false, false, true, true])
    bool_snapshot.data.should eq([true, true, false, true])
  end

  it "rejects negative allocation counts and leaves the scope usable" do
    NArray::Arena.open do
      arena = NArray::Arena.current || fail "Expected an active arena"
      values = NArray(Int32).ones(4)
      expect_raises(ArgumentError, /negative/) { arena.allocate(-1, Int32) }
      NArray(Int32).zeros(4).data.should eq([0, 0, 0, 0])
      values.data.should eq([1, 1, 1, 1])
    end
  end

  it "restores the parent scope and closes the inner arena after an exception" do
    inner : NArray(Int128)? = nil
    escaped_parent = NArray::Arena.open do
      parent = NArray(Int128).ones(2)
      expect_raises(ArgumentError, "test exception") do
        NArray::Arena.open(chunk_size: 16) do
          inner = NArray(Int128).ones(4)
          parent[0].should eq(1_i128)
          raise ArgumentError.new("test exception")
        end
      end

      escaped = inner || fail "Expected an array from the inner scope"
      expect_raises(NArray::Arena::ClosedError) { escaped[0] }
      after = parent + parent
      after.data.should eq([2_i128, 2_i128])
      after
    end

    expect_raises(NArray::Arena::ClosedError) { escaped_parent[0] }
    NArray(Int128).ones(1)[0].should eq(1_i128)
  end

  it "preserves writes to a parent array while reusing chunks from child scopes" do
    NArray::Arena.open(chunk_size: 32) do
      parent = NArray(Float64).ones(8)
      snapshot = parent.reshape(2, 4)
      child = NArray::Arena.open(chunk_size: 32) do
        parent.inplace + 2.0
        NArray(Float64).ones(8)
      end

      NArray::Arena.open(chunk_size: 32) do
        NArray(Float64).full([8], 99.0)
        expect_raises(NArray::Arena::ClosedError) { child[0] }
      end
      parent.data.should eq(Array.new(8, 3.0))
      snapshot.data.should eq(Array.new(8, 1.0))
    end
  end

  it "keeps scopes local to their calling fibers" do
    escaped_independent = NArray::Arena.open do
      scoped = NArray(Float64).ones(2)
      response = Channel(Tuple(NArray(Float64), Bool)).new
      spawn do
        restricted = begin
          scoped[0]
          false
        rescue ArgumentError
          true
        end
        response.send({NArray(Float64).ones(2), restricted})
      end
      independent, restricted = response.receive
      restricted.should be_true
      independent
    end

    escaped_independent.data.should eq([1.0, 1.0])
  end

  it "retains GC storage for element types with references" do
    array = NArray::Arena.open { NArray(String).new([2], ["array", "elements"]) }
    array.data.should eq(["array", "elements"])
  end
end
