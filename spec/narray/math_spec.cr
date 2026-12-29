require "../spec_helper"

describe NArray do
  describe "scalar arithmetic promotion" do
    it "uses floating-point scalars as typed operands for integer arrays" do
      a = NArray(Int32)[-3, 1, 2].reshape(1, 3)
      scalar = NArray(Float64).cast(0.5)

      sum = a + 0.5
      sum.should be_a(NArray(Float64))
      sum.shape.should eq([1, 3])
      sum.data.should eq([-2.5, 1.5, 2.5])
      sum.data.should eq((a + scalar).data)
      (a - 0.5).data.should eq([-3.5, 0.5, 1.5])
      (a * 0.5).data.should eq([-1.5, 0.5, 1.0])
      (a / 0.5).data.should eq([-6.0, 2.0, 4.0])
      (a / 2).data.should eq([-1, 0, 1])
    end

    it "applies the same promotion to remainder and divmod" do
      a = NArray(Int32)[1, 2]
      scalar = NArray(Float64).cast(0.75)
      quotient, remainder = a.divmod(0.75)

      (a % 0.75).data.should eq([0.25, 0.5])
      (a % 0.75).data.should eq((a % scalar).data)
      quotient.data.should eq([1.0 / 0.75, 2.0 / 0.75])
      remainder.data.should eq([0.25, 0.5])
    end

    it "supports complex scalars and preserves the shape of an empty result" do
      a = NArray(Int32)[1, 2]
      result = a + Complex.new(0.5, 2)
      result.data.should eq([Complex.new(1.5, 2), Complex.new(2.5, 2)])

      empty = NArray(Int32).zeros(0, 2) + 0.5_f32
      empty.should be_a(NArray(Float32))
      empty.shape.should eq([0, 2])
      empty.data.should be_empty
    end

    it "rejects fractional scalars for in-place integer arithmetic before mutating" do
      a = NArray(Int32)[1, 2]
      expect_raises(ArgumentError, /integer/) { a.inplace + 0.5 }
      expect_raises(ArgumentError, /integer/) { a.inplace * 0.5 }
      a.data.should eq([1, 2])

      (a.inplace + 2.0).should be(a)
      a.data.should eq([3, 4])
    end
  end

  describe "fixed-width integer wrapping" do
    it "wraps signed addition, subtraction, and multiplication at the type limits" do
      sum = NArray(Int8)[Int8::MAX, Int8::MIN] + NArray(Int8)[1, -1]
      sum.should be_a(NArray(Int8))
      sum.data.should eq([Int8::MIN, Int8::MAX])
      (NArray(Int8)[Int8::MIN] - 1).data.should eq([Int8::MAX])
      (NArray(Int8)[64, Int8::MIN] * -2).data.should eq([Int8::MIN, 0_i8])
    end

    it "wraps unsigned results with scalar and broadcast array operands" do
      sum = NArray(UInt8)[UInt8::MAX] + 1
      sum.should be_a(NArray(UInt8))
      sum.data.should eq([0_u8])
      (NArray(UInt8)[0, 1] - NArray(UInt8)[1]).data.should eq([UInt8::MAX, 0_u8])
      (NArray(UInt8)[128, UInt8::MAX] * NArray(UInt8)[2, 2]).data.should eq([0_u8, 254_u8])
      (NArray(UInt128)[UInt128::MAX] + 1_u128).data.should eq([0_u128])
    end

    it "wraps signed and unsigned in-place operations" do
      signed = NArray(Int8)[Int8::MAX]
      (signed.inplace + NArray(Int8)[1]).should be(signed)
      signed.data.should eq([Int8::MIN])
      (signed.inplace - 1).data.should eq([Int8::MAX])
      (signed.inplace * 2).data.should eq([-2_i8])

      unsigned = NArray(UInt8)[0]
      (unsigned.inplace - NArray(UInt8)[1]).should be(unsigned)
      unsigned.data.should eq([UInt8::MAX])
      (unsigned.inplace + 1).data.should eq([0_u8])
      unsigned[0] = 128_u8
      (unsigned.inplace * NArray(UInt8)[2]).data.should eq([0_u8])

      expect_raises(OverflowError) { unsigned.inplace + 256 }
      unsigned.data.should eq([0_u8])
    end
  end

  describe "integer array promotion" do
    it "uses the wider signed type in both operand orders and wraps after promotion" do
      narrow = NArray(Int8)[1, -2]
      wide = NArray(Int16)[Int16::MAX, 100]

      left_sum = narrow + wide
      right_sum = wide + narrow
      left_sum.should be_a(NArray(Int16))
      right_sum.should be_a(NArray(Int16))
      left_sum.data.should eq([Int16::MIN, 98_i16])
      right_sum.data.should eq(left_sum.data)

      left_difference = narrow - wide
      right_difference = wide - narrow
      left_difference.should be_a(NArray(Int16))
      right_difference.should be_a(NArray(Int16))
      left_difference.data.should eq([-32766_i16, -102_i16])
      right_difference.data.should eq([32766_i16, 102_i16])

      left_product = narrow * wide
      right_product = wide * narrow
      left_product.should be_a(NArray(Int16))
      right_product.should be_a(NArray(Int16))
      left_product.data.should eq([Int16::MAX, -200_i16])
      right_product.data.should eq(left_product.data)
      (NArray(Int8)[Int8::MAX] + 1).data.should eq([Int8::MIN])
    end

    it "keeps the wider unsigned type and broadcasts mixed-sign operands" do
      narrow = NArray(UInt8)[UInt8::MAX]
      wide = NArray(UInt16)[2]
      (narrow * wide).should be_a(NArray(UInt16))
      (wide * narrow).should be_a(NArray(UInt16))
      (narrow * wide).data.should eq([510_u16])
      (wide * narrow).data.should eq([510_u16])

      signed = NArray(Int8)[[-1], [1]]
      unsigned = NArray(UInt8)[255, 128]
      result = signed + unsigned
      result.should be_a(NArray(Int16))
      result.shape.should eq([2, 2])
      result.data.should eq([254_i16, 127_i16, 256_i16, 129_i16])
      (unsigned + signed).data.should eq(result.data)
      (signed - unsigned).data.should eq([-256_i16, -129_i16, -254_i16, -127_i16])
      (unsigned - signed).data.should eq([256_i16, 129_i16, 254_i16, 127_i16])
    end

    it "uses a signed type that covers both operands, up to the Int128 limit" do
      narrow = NArray(UInt8)[255]
      signed = NArray(Int32)[-1]
      (narrow + signed).should be_a(NArray(Int32))
      (signed + narrow).data.should eq([254_i32])

      large = NArray(UInt64)[UInt64::MAX]
      negative = NArray(Int64)[-1]
      (negative * large).should be_a(NArray(Int128))
      (large * negative).data.should eq([-18446744073709551615_i128])

      largest = NArray(UInt128)[UInt128::MAX]
      factor = NArray(Int8)[-2]
      (largest * factor).should be_a(NArray(Int128))
      (factor * largest).should be_a(NArray(Int128))
      (largest * factor).data.should eq([2_i128])
      (factor * largest).data.should eq([2_i128])
    end

    it "chooses the result type from the declared element types, including empty arrays" do
      mixed = NArray(Int8 | UInt16).new([2], [-1_i8, UInt16::MAX] of Int8 | UInt16)
      result = mixed + NArray(Int8)[1_i8]
      result.should be_a(NArray(Int32))
      result.data.should eq([0_i32, 65536_i32])

      empty = NArray(Int8).zeros(0, 1) * NArray(UInt8).ones(1, 3)
      empty.should be_a(NArray(Int16))
      empty.shape.should eq([0, 3])
    end
  end

  describe "#%" do
    it "preserves Float32 remainders and the sign of zero" do
      result = NArray(Float32)[-3.5_f32, -4.0_f32] % 2.0_f32

      result.should be_a(NArray(Float32))
      result.data.should eq([-1.5_f32, 0.0_f32])
      result.signbit[1].should be_true
    end

    it "preserves Float64 remainders for large and nonfinite operands" do
      values = NArray(Float64)[1e30, 3.5, 3.5, Float64::INFINITY, Float64::NAN]
      divisors = NArray(Float64)[3.0, Float64::INFINITY, 0.0, 2.0, 2.0]
      result = values % divisors

      result[0].should eq(1.0)
      result[1].should eq(3.5)
      result[2].nan?.should be_true
      result[3].nan?.should be_true
      result[4].nan?.should be_true
    end
  end

  describe "Array#+" do
    it "adds two arrays element-wise" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([2, 2], [5, 6, 7, 8])
      c = a + b

      c.shape.should eq([2, 2])
      c.data.should eq([6, 8, 10, 12])
    end

    it "adds a scalar to an array" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = a + 5

      b.shape.should eq([2, 2])
      b.data.should eq([6, 7, 8, 9])
    end

    it "raises an error when adding arrays with different shapes" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([3, 2], [5, 6, 7, 8, 9, 10])

      expect_raises(ArgumentError, /Cannot add arrays with incompatible shapes/) do
        a + b
      end
    end
  end

  describe "inplace +" do
    it "updates the receiver only for the first operator" do
      a = NArray(Int32)[1, 2]
      result = a.inplace + NArray(Int32)[3, 4] + 5

      a.data.should eq([4, 6])
      result.data.should eq([9, 11])
    end

    it "adds two arrays element-wise in-place" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([2, 2], [5, 6, 7, 8])
      result = a.inplace + b

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([6, 8, 10, 12])
    end

    it "adds a scalar to an array in-place" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      result = a.inplace + 5

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([6, 7, 8, 9])
    end

    it "raises an error when adding arrays with different shapes" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([3, 2], [5, 6, 7, 8, 9, 10])

      expect_raises(ArgumentError, /Cannot add arrays with incompatible shapes/) do
        a.inplace + b
      end
    end
  end

  describe "Array#-" do
    it "subtracts two arrays element-wise" do
      a = NArray.new([2, 2], [5, 6, 7, 8])
      b = NArray.new([2, 2], [1, 2, 3, 4])
      c = a - b

      c.shape.should eq([2, 2])
      c.data.should eq([4, 4, 4, 4])
    end

    it "subtracts a scalar from an array" do
      a = NArray.new([2, 2], [5, 6, 7, 8])
      b = a - 3

      b.shape.should eq([2, 2])
      b.data.should eq([2, 3, 4, 5])
    end
  end

  describe "inplace -" do
    it "subtracts two arrays element-wise in-place" do
      a = NArray.new([2, 2], [5, 6, 7, 8])
      b = NArray.new([2, 2], [1, 2, 3, 4])
      result = a.inplace - b

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([4, 4, 4, 4])
    end

    it "subtracts a scalar from an array in-place" do
      a = NArray.new([2, 2], [5, 6, 7, 8])
      result = a.inplace - 3

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([2, 3, 4, 5])
    end

    it "raises an error when subtracting arrays with different shapes" do
      a = NArray.new([2, 2], [5, 6, 7, 8])
      b = NArray.new([3, 2], [1, 2, 3, 4, 5, 6])

      expect_raises(ArgumentError, /Cannot subtract arrays with incompatible shapes/) do
        a.inplace - b
      end
    end
  end

  describe "Array#*" do
    it "multiplies two arrays element-wise" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([2, 2], [5, 6, 7, 8])
      c = a * b

      c.shape.should eq([2, 2])
      c.data.should eq([5, 12, 21, 32])
    end

    it "multiplies an array by a scalar" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = a * 2

      b.shape.should eq([2, 2])
      b.data.should eq([2, 4, 6, 8])
    end
  end

  describe "inplace *" do
    it "multiplies two arrays element-wise in-place" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([2, 2], [5, 6, 7, 8])
      result = a.inplace * b

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([5, 12, 21, 32])
    end

    it "multiplies an array by a scalar in-place" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      result = a.inplace * 2

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([2, 4, 6, 8])
    end

    it "raises an error when multiplying arrays with different shapes" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = NArray.new([3, 2], [5, 6, 7, 8, 9, 10])

      expect_raises(ArgumentError, /Cannot multiply arrays with incompatible shapes/) do
        a.inplace * b
      end
    end
  end

  describe "Array#/" do
    it "divides two arrays element-wise" do
      a = NArray.new([2, 2], [10, 12, 14, 16])
      b = NArray.new([2, 2], [2, 3, 2, 4])
      c = a / b

      c.shape.should eq([2, 2])
      c.data.should eq([5, 4, 7, 4])
    end

    it "divides an array by a scalar" do
      a = NArray.new([2, 2], [2, 4, 6, 8])
      b = a / 2

      b.shape.should eq([2, 2])
      b.data.should eq([1, 2, 3, 4])
    end
  end

  describe "inplace /" do
    it "divides two arrays element-wise in-place" do
      a = NArray.new([2, 2], [10, 12, 14, 16])
      b = NArray.new([2, 2], [2, 3, 2, 4])
      result = a.inplace / b

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([5, 4, 7, 4])
    end

    it "divides an array by a scalar in-place" do
      a = NArray.new([2, 2], [2, 4, 6, 8])
      result = a.inplace / 2

      # Check that the result is the same object
      result.should be(a)

      # Check that the array was modified in-place
      a.shape.should eq([2, 2])
      a.data.should eq([1, 2, 3, 4])
    end

    it "raises an error when dividing arrays with different shapes" do
      a = NArray.new([2, 2], [10, 12, 14, 16])
      b = NArray.new([3, 2], [2, 3, 2, 4, 5, 6])

      expect_raises(ArgumentError, /Cannot divide arrays with incompatible shapes/) do
        a.inplace / b
      end
    end
  end

  describe "Array#-@" do
    it "negates an array" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      b = -a

      b.shape.should eq([2, 2])
      b.data.should eq([-1, -2, -3, -4])
    end
  end

  describe "Array#sum" do
    it "returns the sum of all elements" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      a.sum.should eq(10)
    end
  end

  describe "Array#mean" do
    it "returns the mean of all elements" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      a.mean.should eq(2.5)
    end
  end

  describe "Array#min" do
    it "returns the minimum value" do
      a = NArray.new([2, 2], [3, 1, 4, 2])
      a.min.should eq(1)
    end
  end

  describe "Array#max" do
    it "returns the maximum value" do
      a = NArray.new([2, 2], [3, 1, 4, 2])
      a.max.should eq(4)
    end
  end

  describe "Array#std" do
    it "returns the standard deviation" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      a.std.should be_close(1.118, 0.001)
    end
  end

  describe ".dot" do
    it "contracts strided floating-point vectors and preserves the scalar type" do
      input = NArray(Float32)[[8, 1], [1, 2], [-4, 3]]
      result = input[true, 0].dot(NArray(Float32).ones(3))
      result.should be_a(NArray(Float32))
      result.shape.should eq([] of Int32)
      result.extract.should eq(5_f32)
      NArray(Float64).zeros(0).dot(NArray(Float64).zeros(0)).extract.should eq(0.0)
    end

    it "contracts floating-point vectors in order in the Crystal fallback" do
      next if NArray.blas_enabled?

      input = NArray(Float32)[16_777_216_f32, 1_f32, -16_777_216_f32]
      input.dot(NArray(Float32).ones(3)).extract.should eq(0_f32)
    end

    it "contracts complex vectors without conjugation" do
      input = NArray(Complex)[Complex.new(0, 1), Complex.new(2)]
      input.dot(input).extract.should eq(Complex.new(3))
    end

    it "computes the dot product of two matrices" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      b = NArray.new([3, 2], [7, 8, 9, 10, 11, 12])
      c = NArray.dot(a, b)

      c.shape.should eq([2, 2])
      c.data.should eq([58, 64, 139, 154])
    end

    it "raises an error when dimensions don't match" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      b = NArray.new([2, 2], [7, 8, 9, 10])

      expect_raises(ArgumentError, /Inner dimensions must match/) do
        NArray.dot(a, b)
      end
    end
  end

  describe ".matmul" do
    it "computes the matrix multiplication" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      b = NArray.new([3, 2], [7, 8, 9, 10, 11, 12])
      c = NArray.matmul(a, b)

      c.shape.should eq([2, 2])
      c.data.should eq([58, 64, 139, 154])
    end

    it "multiplies row-strided and transposed floating-point matrices" do
      a = NArray(Float64)[[99, 1, 2, 3], [99, 4, 5, 6]][true, 1..3]
      b = NArray(Float64)[[7, 9, 11], [8, 10, 12]].transpose
      result = a.matmul(b)

      result.shape.should eq([2, 2])
      result.data.should eq([58.0, 64.0, 139.0, 154.0])
      b.transpose.matmul(a.transpose).data.should eq([58.0, 139.0, 64.0, 154.0])
    end

    it "broadcasts different batch axes in floating-point multiplication" do
      a = NArray(Float32).new([2, 1, 1, 2], [1_f32, 2_f32, 3_f32, 4_f32])
      b = NArray(Float32).new([3, 2, 2], [1_f32, 0_f32, 0_f32, 1_f32,
                                          0_f32, 1_f32, 1_f32, 0_f32,
                                          2_f32, 0_f32, 0_f32, 3_f32])
      result = a.matmul(b)

      result.shape.should eq([2, 3, 1, 2])
      result.data.should eq([1_f32, 2_f32, 2_f32, 1_f32, 2_f32, 6_f32,
                             3_f32, 4_f32, 4_f32, 3_f32, 6_f32, 12_f32])
    end

    it "multiplies independent dense rectangular matrices in a batch" do
      a = NArray(Float64).ones(3, 20, 13)
      b = NArray(Float64).new([3, 13, 24], Array(Float64).new(3 * 13 * 24) do |i|
        (i // (13 * 24) + i % 24).to_f64
      end)
      result = a.matmul(b)

      result.shape.should eq([3, 20, 24])
      result.data.should eq(Array(Float64).new(3 * 20 * 24) do |i|
        13.0 * (i // (20 * 24) + i % 24)
      end)
    end

    it "multiplies complex numbers without conjugating a transposed operand" do
      i = Complex.new(0, 1)
      a = NArray.new([1, 2], [i, Complex.new(2)])
      result = a.matmul(a.transpose)

      result.shape.should eq([1, 1])
      result.data.should eq([Complex.new(3)])
    end
  end
end
