require "../src/narray"

private def measure(type : T.class, rows, length, cols) forall T
  left = Array.new(rows * length) { |i| T.new(i % 17 - 8) / T.new(3) }
  right = Array.new(length * cols) { |i| T.new(i % 23 - 11) / T.new(7) }
  a = NArray(T).new([rows, length], left)
  b = NArray(T).new([length, cols], right)
  product = a.matmul(b)
  raise "unexpected matmul shape" unless product.shape == [rows, cols]
  product.data.each_with_index do |value, i|
    row, col = i.divmod(cols)
    expected = T.zero
    length.times { |k| expected += left[row * length + k] * right[k * cols + col] }
    raise "matmul mismatch at #{row}, #{col}" unless value == expected
  end

  repetitions = (3_000_000 // (rows * length * cols)).clamp(1, 6000)
  checksum = 0.0
  samples = Array(Float64).new(10) do
    NArray::Arena.open do
      elapsed = Time.measure do
        repetitions.times { |i| checksum += a.matmul(b)[i % (rows * cols)] }
      end
      elapsed.total_nanoseconds / repetitions
    end
  end
  samples.shift # warm-up
  puts "#{type}\t#{rows}\t#{length}\t#{cols}\t#{samples.sort[4].round(1)}\t#{checksum}"
end

raise "Build without BLAS to check Crystal's accumulation order" if NArray.blas_enabled?
puts "type\trows\tlength\tcols\tns/product\tchecksum"
NArray::Arena.open do
  # With rows divisible by 8, widths 20, 28 and 60 select the narrow
  # Float64 tile and exercise the general loop for Float32.
  [{8, 8, 8}, {16, 16, 16}, {16, 16, 20}, {20, 13, 24}, {24, 24, 24},
   {31, 32, 32}, {32, 32, 28}, {32, 32, 31}, {32, 32, 32}, {32, 32, 33},
   {33, 32, 32}, {64, 64, 60}, {64, 64, 64}, {128, 128, 128}, {256, 256, 256},
   {16, 512, 16}].each do |rows, length, cols|
    measure(Float32, rows, length, cols)
    measure(Float64, rows, length, cols)
  end
end
