require "./spec_helper"

describe NArray do
  describe ".zeros" do
    it "creates an array filled with zeros" do
      arr = NArray(Float64).zeros([2, 3])
      arr.shape.should eq([2, 3])
      arr.ndim.should eq(2)
      arr.size.should eq(6)
      arr.data.all? { |x| x == 0.0 }.should be_true
    end

    it "creates an array with the specified data type" do
      arr = NArray(Int32).zeros([2, 2])
      arr.data.all? { |x| x == 0 }.should be_true
      arr.data[0].should be_a(Int32)
    end
  end

  describe ".ones" do
    it "creates an array filled with ones" do
      arr = NArray(Float64).ones([2, 3])
      arr.shape.should eq([2, 3])
      arr.ndim.should eq(2)
      arr.size.should eq(6)
      arr.data.all? { |x| x == 1.0 }.should be_true
    end

    it "creates an array with the specified data type" do
      arr = NArray(Int32).ones([2, 2])
      arr.data.all? { |x| x == 1 }.should be_true
      arr.data[0].should be_a(Int32)
    end
  end

  describe ".arange" do
    it "creates an array with evenly spaced values" do
      arr = NArray(Int32).arange(0, 10, 2)
      arr.shape.should eq([5])
      arr.ndim.should eq(1)
      arr.size.should eq(5)
      arr.data.should eq([0, 2, 4, 6, 8])
    end

    it "creates an array with the specified data type" do
      arr = NArray(Float64).arange(0, 5, 1_f64)
      arr.data.should eq([0.0, 1.0, 2.0, 3.0, 4.0])
      arr.data[0].should be_a(Float64)
    end
  end

  describe ".linspace" do
    it "creates an array with evenly spaced values over an interval" do
      arr = NArray(Float64).linspace(0, 1, 5)
      arr.shape.should eq([5])
      arr.ndim.should eq(1)
      arr.size.should eq(5)

      expected = [0.0, 0.25, 0.5, 0.75, 1.0]
      arr.data.size.should eq(expected.size)
      arr.data.each_with_index do |val, i|
        val.should be_close(expected[i], 1e-10)
      end
    end

    it "creates an array with the specified data type" do
      arr = NArray(Float32).linspace(0, 1, 3)
      arr.data[0].should be_a(Float32)
    end

    it "interpolates finite points even when the endpoint difference overflows" do
      limit = Float64::MAX
      NArray(Float64).linspace(-limit, limit, 3).data.should eq([-limit, 0.0, limit])
      NArray(Float64).linspace(limit, -limit, 3).data.should eq([limit, 0.0, -limit])
      NArray(Float32).linspace(-Float32::MAX, Float32::MAX, 3)[1].should eq(0_f32)
      NArray(Float64).linspace(0, 1, 0).data.should be_empty
    end

    it "preserves both endpoints and accepts descending unsigned bounds" do
      NArray(Float64).linspace(1e16, 1.0, 2).data.should eq([1e16, 1.0])
      NArray(Float64).linspace(5_u32, 1_u32, 3).data.should eq([5.0, 3.0, 1.0])
    end
  end

  describe ".new" do
    it "creates an array with the given shape and data" do
      arr : NArray(Int32) = NArray.new([2, 2], [1, 2, 3, 4])
      arr.shape.should eq([2, 2])
      arr.ndim.should eq(2)
      arr.size.should eq(4)
      arr.data.should eq([1, 2, 3, 4])
    end

    it "raises an error if data size doesn't match shape" do
      expect_raises(ArgumentError) do
        NArray.new([2, 2], [1, 2, 3])
      end
    end

    it "keeps its shape and data when the input arrays are resized" do
      shape = [2, 2]
      data = [1, 2, 3, 4]
      arr = NArray.new(shape, data)

      shape << 3
      data.pop
      data[0] = 9

      arr.shape.should eq([2, 2])
      arr.size.should eq(4)
      arr.transpose.data.should eq([1, 3, 2, 4])
    end
  end

  it "returns shape and data snapshots that can be resized independently" do
    arr = NArray.new([2, 2], [1, 2, 3, 4])
    shape = arr.shape
    data = arr.data

    shape.clear
    data.pop
    data[0] = 9
    arr[1] = 8

    arr.shape.should eq([2, 2])
    arr.size.should eq(4)
    arr.data.should eq([1, 8, 3, 4])
    arr.at(1, 1).should eq(4)
  end

  it "keeps a broadcast result independent of the requested shape array" do
    shape = [2, 2]
    arr = NArray.broadcast(NArray(Int32)[1, 2], shape)

    shape.pop

    arr.shape.should eq([2, 2])
    arr.size.should eq(4)
    arr.data.should eq([1, 2, 1, 2])
  end

  it "shares element updates through a view while protecting both arrays from external resizing" do
    arr = NArray.new([2, 2], [1, 2, 3, 4])
    view = arr.view

    view.shape.pop
    view.data.clear
    view.at_set(0, 1, 9)

    arr.shape.should eq([2, 2])
    arr.data.should eq([1, 9, 3, 4])
    view.shape.should eq([2, 2])
    view.size.should eq(4)

    arr.reshape!(4)
    arr.store(NArray(Int32)[5, 6, 7, 8])
    view.shape.should eq([2, 2])
    view.data.should eq([5, 6, 7, 8])
  end

  describe "#[]" do
    it "returns the element at the given indices" do
      arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      arr[[0, 0]].should eq(1)
      arr[[0, 1]].should eq(2)
      arr[[0, 2]].should eq(3)
      arr[[1, 0]].should eq(4)
      arr[[1, 1]].should eq(5)
      arr[[1, 2]].should eq(6)
    end

    it "raises an error for invalid indices" do
      arr = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])

      expect_raises(IndexError, /Wrong number of indices/) do
        arr[[0]]
      end

      expect_raises(IndexError, /out of bounds/) do
        arr[[2, 0]]
      end

      expect_raises(IndexError, /out of bounds/) do
        arr[[0, 3]]
      end
    end
  end

  describe "#[]=" do
    it "sets the element at the given indices" do
      arr = NArray(Int32).zeros([2, 3])
      arr[[0, 0]] = 1
      arr[[0, 1]] = 2
      arr[[1, 2]] = 3

      arr.data.should eq([1, 2, 0, 0, 0, 3])
    end

    it "raises an error for invalid indices" do
      arr = NArray(Int32).zeros([2, 3])

      expect_raises(IndexError, /Wrong number of indices/) do
        arr[[0]] = 1
      end

      expect_raises(IndexError, /out of bounds/) do
        arr[[2, 0]] = 1
      end

      expect_raises(IndexError, /out of bounds/) do
        arr[[0, 3]] = 1
      end
    end
  end

  describe "#to_s" do
    it "returns a string representation of the array" do
      arr = NArray.new([2, 2], [1, 2, 3, 4])
      arr.to_s.should eq("NArray(Int32).new([2, 2], [1, 2, 3, 4])")
    end
  end

  describe "#inspect" do
    it "returns a detailed string representation of a small array" do
      arr = NArray.new([2, 2], [1, 2, 3, 4])
      inspect_str = arr.inspect

      # Check that the inspect string contains all the required information
      inspect_str.should contain("NArray(Int32)")
      inspect_str.should contain("shape=[2, 2]")
      inspect_str.should contain("ndim=2")
      inspect_str.should contain("size=4")
      inspect_str.should contain("data=[1, 2, 3, 4]")
    end

    it "truncates the data for large arrays" do
      # Create a large array
      data = (1..30).to_a
      arr = NArray.new([30], data)
      inspect_str = arr.inspect

      # Check that the inspect string contains truncated data
      inspect_str.should contain("... (10 more elements) ...")
      inspect_str.should contain("1, 2, 3, 4, 5, 6, 7, 8, 9, 10")
      inspect_str.should contain("21, 22, 23, 24, 25, 26, 27, 28, 29, 30")
    end
  end
end
