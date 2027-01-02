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

      it "reduces large and noncontiguous groups and reuses GPU scalars" do
        values = Array.new(2 * 1025) { |i| (i % 17 - 8).to_f32 }
        cpu = NArray(Float32).new([2, 1025], values)
        gpu = NArray::Metal.upload(cpu)
        gpu.sum(axis: 1, keepdims: true).to_cpu.should eq(cpu.sum(axis: 1, keepdims: true))
        gpu.sum(axis: 0).to_cpu.should eq(cpu.sum(axis: 0))
        gpu.sum.shape.should be_empty
        (gpu.sum + gpu.sum).to_cpu.extract.should eq(cpu.sum * 2)
        gpu.argmax(axis: -1).to_cpu.should eq(cpu.argmax(axis: -1))
        gpu.max_index(axis: -1).to_cpu.should eq(cpu.max_index(axis: -1))
        gpu.sum(axis: {0, 1}).to_cpu.extract.should eq(cpu.sum)
      end

      it "reduces masks and fixed-width integers without rounding their inputs" do
        unsigned = NArray(UInt64)[UInt64::MAX, 2, 7]
        gpu = NArray::Metal.upload(unsigned)
        gpu.max.to_cpu.extract.should eq(UInt64::MAX)
        gpu.sum.to_cpu.extract.should eq(8_u64)
        gpu.gt(3).count_true.to_cpu.extract.should eq(2)
        gpu.gt(3).any?.to_cpu.extract.should be_true
        gpu.gt(3).all?.to_cpu.extract.should be_false
        short = NArray::Metal.upload(NArray(Int16)[-2, 4])
        (short * -2).sum.to_cpu.extract.should eq(-4_i64)
      end

      it "preserves empty identities, extremum ties and the requested NaN policies" do
        empty = NArray::Metal.zeros(Float32, [3, 0])
        empty.sum(axis: 1).to_cpu.data.should eq([0_f32, 0_f32, 0_f32])
        empty.prod(axis: 1).to_cpu.data.should eq([1_f32, 1_f32, 1_f32])
        empty.mean.to_cpu.extract.nan?.should be_true
        expect_raises(Enumerable::EmptyError) { empty.max }
        gpu = NArray::Metal.upload(NArray(Float32)[Float32::NAN, 6, 2, 6])
        gpu.argmax.to_cpu.extract.should eq(1)
        gpu.argmax(nan: true).to_cpu.extract.should eq(0)
        gpu.sum(nan: true).to_cpu.extract.should eq(14_f32)
        gpu.sum.to_cpu.extract.nan?.should be_true
        gpu.var(nan: true, ddof: 0).to_cpu.extract.should be_close(32_f32 / 9, 1e-5)
        big = NArray::Metal.scalar(1e38_f32).broadcast_to([1025])
        big.mean.to_cpu.extract.should eq(1e38_f32)
        (big.rms.to_cpu.extract / 1e38_f32).should be_close(1_f32, 1e-6)
      end

      it "scans across a threadgroup boundary and restores non-last axes" do
        cpu = NArray(Int32).new([257, 3], Array.new(257 * 3) { |i| i % 5 - 2 })
        gpu = NArray::Metal.upload(cpu)
        gpu.cumsum(axis: 0).to_cpu.should eq(cpu.cumsum(axis: 0))
        gpu.cumprod.to_cpu.should eq(cpu.cumprod)
        special = NArray::Metal.upload(NArray(Float32)[Float32::NAN, 3, Float32::NAN, 2])
        prefix = special.cumsum(nan: true).to_cpu.data
        prefix.first.nan?.should be_true
        prefix[1..].should eq([3_f32, 3_f32, 5_f32])
      end

      it "sorts stably with NaNs last and distinguishes flat from axis indices" do
        cpu = NArray(Float32)[[3, 4, 2], [1, 4, 2], [1, 5, Float32::NAN]]
        gpu = NArray::Metal.upload(cpu)
        gpu.argsort(axis: 0).to_cpu.should eq(cpu.argsort(axis: 0))
        gpu.sort_index(axis: 0).to_cpu.should eq(cpu.sort_index(axis: 0))
        gpu.sort_index.to_cpu.should eq(cpu.sort_index)
        sorted = gpu.sort.to_cpu.data
        sorted[0...-1].should eq([1_f32, 1_f32, 2_f32, 2_f32, 3_f32, 4_f32, 4_f32, 5_f32])
        sorted.last.nan?.should be_true
      end

      it "computes median and percentiles without a host sort" do
        gpu = NArray::Metal.upload(NArray(Float32)[[0, 10, 20], [30, 40, Float32::NAN]])
        gpu.median(axis: 1).to_cpu.data.should eq([10_f32, 35_f32])
        gpu.median(nan: true).to_cpu.extract.nan?.should be_true
        gpu.percentile(25, axis: 1, nan: true).to_cpu.data.should eq([5_f32, 32.5_f32])
        large = NArray::Metal.upload(NArray(UInt64)[UInt64::MAX, UInt64::MAX - 2])
        large.median.to_cpu.extract.should eq(UInt64::MAX - 1)
      end
    else
      pending "requires an Apple Silicon device with access to Metal"
    end
  end
{% end %}
