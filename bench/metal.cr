require "../src/narray"

private def time_result(& : -> Float32) : Float64
  samples = Array(Float64).new(7) do
    GC.collect
    measured = 0_f32
    elapsed = Time.measure { measured = yield }
    raise "non-finite benchmark result" unless measured.finite?
    elapsed.total_milliseconds
  end
  samples.shift(2)
  samples.sort![2]
end

private def random_matrix(size : Int32, random : Random) : NArray(Float32)
  scale = 1_f32 / Math.sqrt(size.to_f32)
  NArray(Float32).new([size, size], Array.new(size * size) { (random.rand(2_f32) - 1_f32) * scale })
end

private def check_product(expected : NArray(Float32), result : NArray(Float32)) : Nil
  raise "different result shape" unless expected.shape == result.shape

  values = result.data
  expected.data.each_with_index do |reference, index|
    actual = values[index]
    unless (reference - actual).abs <= 2e-5_f32 + 1e-4_f32 * reference.abs
      raise "matrix product mismatch"
    end
  end
end

private def matrix_benchmark(size : Int32, random : Random) : Nil
  a, b, c = random_matrix(size, random), random_matrix(size, random), random_matrix(size, random)
  ga, gb, gc = NArray::Metal.upload(a), NArray::Metal.upload(b), NArray::Metal.upload(c)
  check_product(a.matmul(b), ga.matmul(gb).to_cpu)
  check_product(a.matmul(b).matmul(c), ga.matmul(gb).matmul(gc).to_cpu)

  cpu_single = time_result { a.matmul(b)[0] }
  metal_single = time_result { NArray::Metal.upload(a).matmul(NArray::Metal.upload(b)).to_cpu[0] }
  cpu_chain = time_result { a.matmul(b).matmul(c)[0] }
  metal_chain = time_result do
    NArray::Metal.upload(a).matmul(NArray::Metal.upload(b)).matmul(NArray::Metal.upload(c)).to_cpu[0]
  end
  metal_split = time_result do
    intermediate = NArray::Metal.upload(a).matmul(NArray::Metal.upload(b)).to_cpu
    NArray::Metal.upload(intermediate).matmul(NArray::Metal.upload(c)).to_cpu[0]
  end
  resident_chain = time_result { ga.matmul(gb).matmul(gc).to_cpu[0] }

  printf "%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n", size,
    cpu_single, metal_single, cpu_chain, metal_chain, metal_split, resident_chain
  STDOUT.flush
end

private def reduction_benchmark(size : Int32, random : Random) : Nil
  x = NArray(Float32).new([size], Array.new(size) { random.rand(2_f32) - 1_f32 })
  resident = NArray::Metal.upload(x)
  reference = (x * 1.5_f32 + 0.25_f32).square.sum
  observed = (resident * 1.5_f32 + 0.25_f32).square.sum.to_cpu.extract
  raise "reduction mismatch" if (reference - observed).abs > 0.005_f32 * reference.abs

  cpu = time_result { (x * 1.5_f32 + 0.25_f32).square.sum }
  gpu = time_result { (NArray::Metal.upload(x) * 1.5_f32 + 0.25_f32).square.sum.to_cpu.extract }
  existing = time_result { (resident * 1.5_f32 + 0.25_f32).square.sum.to_cpu.extract }
  printf "%d\t%.4f\t%.4f\t%.4f\n", size, cpu, gpu, existing
end

raise "Metal device unavailable" unless NArray::Metal.available?
raise "Build the benchmark with Accelerate BLAS enabled" unless NArray.blas_enabled?
random = Random.new(472_u64)
sizes = ARGV.empty? ? [128, 512, 1024, 2048] : ARGV.map(&.to_i32)
raise "matrix sizes must be positive" unless sizes.all?(&.positive?)
puts "Square size\tCPU single ms\tMetal single ms\tCPU chain ms\tMetal chain ms\tMetal split chain ms\tMetal resident chain ms"
sizes.each { |size| matrix_benchmark(size, random) }
puts "Reduction length\tCPU ms\tMetal including input copy ms\tMetal resident input ms"
[1_048_576, 4_194_304].each { |size| reduction_benchmark(size, random) }
