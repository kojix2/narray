require "../spec_helper"

{% if flag?(:narray_metal) %}
  describe NArray::Metal do
    if NArray::Metal.available?
      it "chains rectangular matrix products in Metal storage" do
        a = NArray(Float32)[[1, 2, 3], [4, 5, 6]]
        b = NArray(Float32)[[1, 2], [3, 4], [5, 6]]
        c = NArray(Float32)[[2], [3]]
        tensor = NArray::Metal.upload(a).matmul(NArray::Metal.upload(b)).matmul(NArray::Metal.upload(c))

        tensor.shape.should eq([2, 1])
        GC.collect
        tensor.to_cpu.data.should eq(a.matmul(b).matmul(c).data)
      end

      it "uploads a logical snapshot independent of views, arenas and subsequent writes" do
        tensor = NArray::Arena.open do
          cpu = NArray(Float32)[[1, 2, 3], [4, 5, 6]]
          uploaded = NArray::Metal.upload(cpu.transpose)
          cpu[0, 0] = 99_f32
          uploaded
        end
        cpu = NArray::Arena.open { tensor.to_cpu }
        cpu.shape.should eq([3, 2])
        cpu.data.should eq([1_f32, 4_f32, 2_f32, 5_f32, 3_f32, 6_f32])
      end

      it "matches CPU row-major order for equal and broadcast batch shapes" do
        a = NArray(Float32).arange(0, 24).reshape(2, 1, 3, 4)
        b = NArray(Float32).arange(0, 24).reshape(1, 3, 4, 2)
        NArray::Metal.upload(a).matmul(NArray::Metal.upload(b)).to_cpu.should eq(a.matmul(b))

        a = a.reshape(2, 3, 4)
        b = NArray(Float32).arange(0, 16).reshape(2, 4, 2)
        NArray::Metal.upload(a).matmul(NArray::Metal.upload(b)).to_cpu.should eq(a.matmul(b))
      end

      it "contracts vectors and handles zero and invalid dimensions" do
        vector = NArray::Metal.upload(NArray(Float32)[2, 3])
        scalar = vector.dot(vector)
        scalar.shape.should be_empty
        scalar.to_cpu.extract.should eq(13_f32)

        empty_left = NArray::Metal.zeros(Float32, [3, 0])
        empty_right = NArray::Metal.zeros(Float32, [0, 2])
        empty_left.matmul(empty_right).to_cpu.data.should eq(Array.new(6, 0_f32))
        expect_raises(ArgumentError, /Inner dimensions/) { empty_left.matmul(vector) }
      end

      it "round trips integer and unpacked mask storage" do
        signed = NArray(Int32)[Int32::MIN, -1, 3]
        unsigned = NArray(UInt32)[UInt32::MAX, 0_u32, 3_u32]
        mask = NArray(Bool)[true, false, true, true, false]
        NArray::Metal.upload(signed).to_cpu.should eq(signed)
        NArray::Metal.upload(unsigned).to_cpu.should eq(unsigned)
        copied = NArray::Arena.open { NArray::Metal.upload(mask).to_cpu }
        copied.should eq(mask)
      end

      it "broadcasts values and selects from GPU branches without a readback" do
        a = NArray::Metal.upload(NArray(Float32)[[1, 2, 3], [4, 5, 6]])
        b = NArray::Metal.upload(NArray(Float32)[10, 20, 30])
        products = (a + b) * 2
        mask = products.gt(45)
        result = NArray::Metal.where(mask, products, NArray::Metal.scalar(-1_f32))
        result.to_cpu.data.should eq([-1_f32, -1_f32, 66_f32, -1_f32, 50_f32, 72_f32])
        (mask & 0).to_cpu.data.should eq(Array.new(6, false))
        expect_raises(ArgumentError, /Cannot broadcast/) { a + a.transpose }
      end

      it "evaluates math and IEEE predicates on Metal" do
        items = NArray::Metal.upload(NArray(Float32)[-0.0_f32, Float32::INFINITY, Float32::NAN, 4_f32])
        items.signbit.to_cpu.data[0].should be_true
        items.isfinite.to_cpu.data.should eq([true, false, false, true])
        items.isnan.to_cpu.data.should eq([false, false, true, false])
        items.clip(1, 3).to_cpu.data[0..1].should eq([1_f32, 3_f32])
        NArray::Metal::Math.sqrt(items).to_cpu.data.last.should be_close(2_f32, 1e-6)
        NArray::Metal.scalar(-2_f32).pow(3).to_cpu.extract.should eq(-8_f32)
        NArray::Metal.scalar(1e-8_f32).log1p.to_cpu.extract.should be_close(1e-8_f32, 1e-12)
      end

      it "keeps integer operands exact and casts masks on the GPU" do
        integers = NArray::Metal.upload(NArray(Int32)[Int32::MAX, -2, 3])
        (integers + 1).to_cpu.data.should eq([Int32::MIN, -1, 4])
        integers.gt(3).cast_to(Int32).to_cpu.data.should eq([1, 0, 0])
        (~integers).to_cpu.data.should eq([Int32::MIN, 1, -4])
        NArray::Metal.zeros(Bool, [5]).to_cpu.data.should eq(Array.new(5, false))
      end

      it "remaps transposes, reverse strides and slices on the device" do
        cpu = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
        gpu = NArray::Metal.upload(cpu)
        gpu.transpose.reverse(axis: 0)[true, 1].to_cpu.data.should eq([6, 5, 4])
        gpu[1, 2].to_cpu.extract.should eq(6)
        gpu[1..3].to_cpu.data.should eq([2, 3, 4])
        gpu[1, 1...1].to_cpu.shape.should eq([0])
        gpu[0, true].broadcast_to([2, 3]).to_cpu.data.should eq([1, 2, 3, 1, 2, 3])
        expect_raises(IndexError) { gpu[-7] }
      end
    else
      pending "requires an Apple Silicon device with access to Metal"
    end
  end
{% end %}
