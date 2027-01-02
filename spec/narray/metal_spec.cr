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
        NArray::Metal.upload(mask).to_cpu.should eq(mask)
      end
    else
      pending "requires an Apple Silicon device with access to Metal"
    end
  end
{% end %}
