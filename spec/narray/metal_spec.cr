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

      it "gathers device indices, tracks invalid indices through later operations, and compacts masks" do
        cpu = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
        gpu = NArray::Metal.upload(cpu)
        indices = NArray::Metal.upload(NArray(Int32)[-1, 0, 0])
        gpu.take(indices, axis: 1).to_cpu.should eq(cpu.take([-1, 0, 0], axis: 1))
        selection = gpu[gpu.ge(4)]
        selection.count.to_cpu.extract.should eq(3)
        selection.to_cpu.data.should eq([4, 5, 6])
        gpu[gpu.gt(100)].to_cpu.shape.should eq([0])
        gpu.gt(4).where.to_cpu.data.should eq([4, 5])
        invalid = gpu.take(NArray::Metal.scalar(99)) + 1
        expect_raises(NArray::Metal::Error, /out of bounds/) { invalid.to_cpu }
        gpu.sum.to_cpu.extract.should eq(21)
      end

      it "generates sequences, random values, identity matrices, and histograms on the GPU" do
        NArray::Metal.arange(Int16, 5, 0, -2).to_cpu.data.should eq([5_i16, 3_i16, 1_i16])
        NArray::Metal.arange(UInt64, UInt64::MAX - 3, UInt64::MAX).to_cpu.data.last.should eq(UInt64::MAX - 1)
        NArray::Metal.linspace(0, 1, 5).to_cpu.data.should eq([0_f32, 0.25_f32, 0.5_f32, 0.75_f32, 1_f32])
        NArray::Metal.eye(Float32, 2, 3, 1).to_cpu.should eq(NArray(Float32).eye(2, 3, 1))
        a = NArray::Metal.rand([300], min: -2, max: 3, seed: 9_u64).to_cpu
        b = NArray::Metal.rand([300], min: -2, max: 3, seed: 9_u64).to_cpu
        a.should eq(b)
        a.data.all? { |value| -2 <= value < 3 }.should be_true
        norm = NArray::Metal.rand_norm([4096], seed: 9_u64)
        norm.mean.to_cpu.extract.abs.should be < 0.1
        norm.std.to_cpu.extract.should be_close(1_f32, 0.1)
        data = NArray::Metal.upload(NArray(Int32)[0, 2, 2])
        data.bincount(bins: 4).to_cpu.data.should eq([1_u32, 0_u32, 2_u32, 0_u32])
        NArray::Metal.zeros(Int32, [0]).bincount(bins: 2).to_cpu.data.should eq([0_u32, 0_u32])
      end

      it "manipulates tensors by concatenating, splitting, repeating and tiling" do
        cpu = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
        gpu = NArray::Metal.upload(cpu)
        gpu.concatenate(gpu, axis: 1).to_cpu.should eq(cpu.concatenate(cpu, axis: 1))
        gpu.append(7).to_cpu.should eq(cpu.append(7))
        gpu.tile(2, 3).to_cpu.should eq(cpu.tile(2, 3))
        gpu.repeat(3, axis: 0).to_cpu.should eq(cpu.repeat(3, axis: 0))
        gpu.repeat([1, 0, 3], axis: 1).to_cpu.should eq(cpu.repeat([1, 0, 3], axis: 1))
        gpu.split([1, -1], axis: 1).map(&.to_cpu).should eq(cpu.split([1, -1], axis: 1))
        gpu.diff(axis: 0).to_cpu.should eq(cpu.diff(axis: 0))
        gpu.delete(0, axis: 1).to_cpu.should eq(cpu.delete(0, axis: 1))
        gpu.insert(1, gpu, axis: 0).to_cpu.should eq(cpu.insert(1, cpu, axis: 0))
      end

      it "matches CPU matrix utilities and tiled integer products" do
        cpu = NArray(Int16).arange(-19, 19).reshape(2, 19)
        other = NArray(Int16).arange(-152, 152).reshape(19, 16)
        gpu, right = NArray::Metal.upload(cpu), NArray::Metal.upload(other)
        gpu.matmul(right).to_cpu.should eq(cpu.matmul(other))
        gpu.diagonal(1).to_cpu.should eq(cpu.diagonal(1))
        gpu[0, 0..2].diag(-1).to_cpu.should eq(cpu[0, 0..2].diag(-1))
        gpu.triu.to_cpu.should eq(cpu.triu)
        gpu.trace.to_cpu.should eq(cpu.trace)
        (gpu.cov.to_cpu.data.first - cpu.cov.data.first).abs.should be < 1e-4
        a, b = NArray::Metal.scalar(2_i16), NArray::Metal.arange(Int16, 1, 4)
        a.kron(b).to_cpu.data.should eq([2_i16, 4_i16, 6_i16])
      end

      it "factorizes and solves with GPU pivots, including singular status" do
        a = NArray::Metal.upload(NArray(Float32)[[0, 2, 1], [1, 1, 0], [2, 0, 1]])
        a.det.to_cpu.extract.should be_close(-4_f32, 1e-5)
        inverse = a.inv
        identity = NArray::Metal.eye(Float32, 3)
        (a.matmul(inverse) - identity).abs.max.to_cpu.extract.should be < 1e-5
        rhs = NArray::Metal.upload(NArray(Float32)[3, 2, 3])
        (a.matmul(a.solve(rhs)) - rhs).abs.max.to_cpu.extract.should be < 1e-5

        singular = NArray::Metal.upload(NArray(Float32)[[1, 2], [2, 4]])
        singular.det.to_cpu.extract.should eq(0_f32)
        expect_raises(NArray::Metal::Error, /Singular/) { (singular.inv + 2).to_cpu }
      end

      it "returns sorted real eigenpairs and rejects unsupported spectra at readback" do
        a = NArray::Metal.upload(NArray(Float32)[[2, 1, 0], [1, 2, 1], [0, 1, 2]])
        values, vectors = a.eig
        values.to_cpu.data.first.should be_close(3.41421356, 1e-5)
        (a.matmul(vectors) - vectors.matmul(values.diag)).abs.max.to_cpu.extract.should be < 1e-5
        (vectors.transpose.matmul(vectors) - NArray::Metal.eye(Float32, 3)).abs.max.to_cpu.extract.should be < 1e-5

        nonsymmetric = NArray::Metal.upload(NArray(Float32)[[2, 1], [0, 3]])
        values, vectors = nonsymmetric.eig
        found = values.to_cpu.data
        found[0].should be_close(3_f32, 1e-5)
        found[1].should be_close(2_f32, 1e-5)
        (nonsymmetric.matmul(vectors) - vectors.matmul(values.diag)).abs.max.to_cpu.extract.should be < 1e-5

        rotation = NArray::Metal.upload(NArray(Float32)[[0, -1], [1, 0]])
        expect_raises(NArray::Metal::Error, /invalid/) { rotation.eig.first.to_cpu }
      end

      it "reconstructs tall and wide SVDs and completes a rank-deficient basis" do
        tall = NArray::Metal.upload(NArray(Float32)[[1, 2], [3, 4], [5, 6]])
        rank_one = NArray::Metal.upload(NArray(Float32)[[1, 2], [2, 4], [3, 6]])
        [tall, tall.transpose, rank_one].each do |a|
          u, s, vt = a.svd
          s.shape.should eq([2])
          (u.matmul(s.diag).matmul(vt) - a).abs.max.to_cpu.extract.should be < 2e-5
          (u.transpose.matmul(u) - NArray::Metal.eye(Float32, 2)).abs.max.to_cpu.extract.should be < 1e-5
          (vt.matmul(vt.transpose) - NArray::Metal.eye(Float32, 2)).abs.max.to_cpu.extract.should be < 1e-5
        end
        rank_one.svd[1].to_cpu.data.last.should eq(0_f32)
      end

      it "uses checked integer division, powers and type conversions" do
        cpu = NArray(Int64)[Int64::MAX, Int64::MIN, -7, 7]
        gpu = NArray::Metal.upload(cpu)
        quotient, remainder = gpu.divmod(3)
        quotient.to_cpu.should eq(cpu / 3)
        remainder.to_cpu.should eq(cpu % 3)
        (NArray::Metal.scalar(-2_i64) ** 63).to_cpu.extract.should eq(Int64::MIN)
        (NArray::Metal.scalar(UInt64::MAX) / (UInt64::MAX - 1)).to_cpu.extract.should eq(1_u64)
        expect_raises(NArray::Metal::Error, /division by zero/) { (gpu / 0).sum.to_cpu }
        expect_raises(NArray::Metal::Error, /overflow/) { (gpu / -1).to_cpu }
        expect_raises(NArray::Metal::Error, /overflow/) { gpu.abs.to_cpu }
        expect_raises(NArray::Metal::Error, /overflow/) { gpu.cast_to(Int8).to_cpu }
        expect_raises(NArray::Metal::Error, /nonnegative/) { gpu.pow(-1).to_cpu }
        expect_raises(NArray::Metal::Error, /overflow/) { NArray::Metal.scalar(Float32::INFINITY).cast_to(Int64).to_cpu }
      end

      it "uses dividend signs for remainders and fractional parts" do
        a = NArray::Metal.upload(NArray(Float32)[-7_f32, 7_f32, -2.25_f32, -Float32::INFINITY])
        (a % 3).to_cpu.data[0..1].should eq([-1_f32, 1_f32])
        fraction, integer = a.modf
        fraction.to_cpu.data[2].should eq(-0.25_f32)
        fraction.signbit.to_cpu.data.last.should be_true
        integer.to_cpu.data.last.should eq(-Float32::INFINITY)
        a[0...2].poly(1, 2, 3).to_cpu.data.should eq([134_f32, 162_f32])
      end

      it "computes weighted covariance and histograms with device weights" do
        observations = NArray(Float32)[[1, 2, 5], [4, 9, 1]]
        frequency = NArray(Int32)[1, 3, 2]
        analytic = NArray(Float32)[0.5_f32, 1_f32, 2_f32]
        gpu = NArray::Metal.upload(observations)
        values = gpu.cov(fweights: NArray::Metal.upload(frequency), aweights: NArray::Metal.upload(analytic))
        expected = observations.cov(fweights: frequency, aweights: analytic).data
        values.to_cpu.data.each_with_index { |value, index| value.should be_close(expected[index], 2e-5) }
        bad = gpu.cov(fweights: NArray::Metal.arange(Int32, -1, 2))
        expect_raises(NArray::Metal::Error, /weights/) { bad.synchronize }

        indices = NArray::Metal.upload(NArray(Int32)[0, 2, 2])
        indices.bincount(NArray::Metal.upload(analytic), bins: 3).to_cpu.data.should eq([0.5_f32, 0_f32, 3_f32])
      end

      it "stacks, rotates and inserts values in Metal storage" do
        cpu = NArray(Int32)[[1, 2], [3, 4]]
        gpu = NArray::Metal.upload(cpu)
        NArray::Metal.vstack([gpu, gpu]).to_cpu.should eq(NArray.vstack([cpu, cpu]))
        NArray::Metal.hstack([gpu, gpu]).to_cpu.should eq(NArray.hstack([cpu, cpu]))
        NArray::Metal.dstack([gpu, gpu]).to_cpu.should eq(NArray.dstack([cpu, cpu]))
        NArray::Metal.column_stack([gpu[0, true], gpu[1, true]]).to_cpu.should eq(cpu.transpose)
        gpu.rot90(-1).to_cpu.should eq(cpu.rot90(-1))
        gpu.insert(1, 7, axis: 1).to_cpu.should eq(cpu.insert(1, 7, axis: 1))
      end

      it "retains inputs and independently submitted results on different host threads" do
        original = NArray::Metal.arange(Int32, 1, 2050)
        results = Array(Int64).new(3, 0_i64)
        threads = 3.times.map do |index|
          Thread.new { results[index] = (original + index).sum.synchronize.to_cpu.extract }
        end.to_a
        threads.each(&.join)
        results.should eq(Array.new(3) { |index| (1_i64..2049_i64).sum + 2049_i64 * index })
      end

      it "checks residuals on nontrivial decompositions and scaled input" do
        square = NArray::Metal.rand([13, 13], min: -1, max: 1, seed: 726_u64)
        symmetric = square + square.transpose
        eig, vectors = symmetric.eig
        residual = symmetric.matmul(vectors) - vectors.matmul(eig.diag)
        residual.abs.max.to_cpu.extract.should be < 2e-5

        original = NArray::Metal.rand([21, 11], min: -1, max: 1, seed: 726_u64)
        [1e-20_f32, 1e20_f32].each do |scale|
          u, s, vt = (original * scale).svd
          restored = u.matmul((s / scale).diag).matmul(vt)
          (restored - original).abs.max.to_cpu.extract.should be < 2e-5
        end
      end
    else
      if ENV["NARRAY_METAL_REQUIRE_DEVICE"]? == "1"
        raise "A Metal device is required for this test run"
      end
      pending "requires an Apple Silicon device with access to Metal"
    end
  end
{% end %}
