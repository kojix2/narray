require "../src/narray"

# Run each batch in a fresh child scope so an arena can reuse its chunks.
private def batch(&)
  if NArray::Arena.current
    NArray::Arena.open { yield }
  else
    yield
  end
end

private def measure(type, size, name, &)
  repetitions = (1_048_576 // size).clamp(1, 4096)
  checksum = 0.0
  samples = Array(Float64).new(10) do
    batch do
      elapsed = Time.measure do
        repetitions.times { |i| checksum += yield(i % size) }
      end
      elapsed.total_nanoseconds / repetitions / size
    end
  end
  samples.shift # warm-up
  mode = NArray::Arena.current ? "arena" : "gc"
  puts "#{mode}\t#{type}\t#{size}\t#{name}\t#{samples.sort[4].round(5)}\t#{checksum}"
end

private def extrema(type, a)
  expected = {a.min, a.max}
  raise "minmax" unless a.minmax == expected
  raise "ptp" unless a.ptp == expected[1] - expected[0]

  measure(type, a.size, "minmax") do
    low, high = a.minmax
    low.to_f64 + high
  end
  measure(type, a.size, "ptp") { a.ptp.to_f64 }
end

private def products(type, a, b)
  size = a.size
  columns = size.divisible_by?(128) ? 128 : size
  rows = size // columns
  x = a.reshape(rows, columns)
  y = b.reshape(rows, columns)
  product = a * b
  matrix = product.reshape(rows, columns)
  raise "mulsum" unless a.mulsum(b) == product.sum
  raise "mulsum axis 0" unless x.mulsum(y, axis: 0) == matrix.sum(axis: 0)
  raise "inner" unless x.inner(y) == matrix.sum(axis: 1)

  measure(type, size, "mulsum") { a.mulsum(b).to_f64 }
  measure(type, size, "mulsum0") { |i| x.mulsum(y, axis: 0)[i % columns].to_f64 }
  measure(type, size, "inner") { |i| x.inner(y)[i % rows].to_f64 }
end

private def division(type : T.class, a, b, left, right) forall T
  size = a.size
  width = size.divisible_by?(1024) ? 1024 : size
  matrix = a.reshape(size // width, width)
  # NArray#copy always escapes the arena. Construct both inputs in this scope.
  row = NArray(T).new([width], right.first(width))
  scalar = T.new(3)
  # Divisors near one keep repeated updates away from overflow and underflow.
  weights = NArray(T).new([size], Array.new(size) { |i| T.new(i.even? ? 1.000001 : 0.999999) })
  target = NArray(T).new([size], left)
  raise "div" unless (a / b).data == left.map_with_index { |v, i| v / right[i] }
  raise "div scalar" unless (a / scalar).data == left.map { |v| v / scalar }
  raise "div row" unless (matrix / row).data == left.map_with_index { |v, i| v / right[i % width] }
  raise "div inplace" unless (target.inplace / weights).data == left.map_with_index { |v, i| v / weights[i] }

  measure(type, size, "div") { |i| (a / b)[i].to_f64 }
  measure(type, size, "div_scalar") { |i| (a / scalar)[i].to_f64 }
  measure(type, size, "div_row") { |i| (matrix / row)[i].to_f64 }
  measure(type, size, "div_inplace") { |i| (target.inplace / weights)[i].to_f64 }
end

private def run(type : T.class, size : Int32) forall T
  left = Array.new(size) { |i| T.new(i % 251 + 1) }
  right = Array.new(size) { |i| T.new(i % 250 + 1) }
  a = NArray(T).new([size], left)
  b = NArray(T).new([size], right)
  threshold = T.new(100)

  raise "gt" unless a.gt(threshold).data == left.map { |v| v > threshold }
  raise "eq" unless a.eq(b).data == left.map_with_index { |v, i| v == right[i] }
  raise "min/max" unless {a.min, a.max} == left.minmax
  raise "sqrt" unless NArray::Math.sqrt(a).data == left.map { |v| Math.sqrt(v) }
  raise "add" unless (a + b).data == left.map_with_index { |v, i| v + right[i] }

  measure(type, size, "gt") { |i| a.gt(threshold)[i] ? 1.0 : 0.0 }
  measure(type, size, "eq") { |i| a.eq(b)[i] ? 1.0 : 0.0 }
  measure(type, size, "min") { a.min.to_f64 }
  measure(type, size, "max") { a.max.to_f64 }
  extrema(type, a)
  products(type, a, b)
  division(type, a, b, left, right)
  measure(type, size, "sqrt") { |i| NArray::Math.sqrt(a)[i].to_f64 }
  measure(type, size, "add") { |i| (a + b)[i].to_f64 }
end

sizes = ARGV.empty? ? [128, 1024, 16_384, 262_144] : ARGV.map(&.to_i)
puts "storage\ttype\tsize\toperation\tns/element\tchecksum"
sizes.each do |size|
  raise "Expected a positive size" unless size > 0
  run(Float32, size)
  run(Float64, size)
  extrema(Int32, NArray(Int32).new([size], Array.new(size) { |i| i % 251 - 100 }))
  extrema(UInt32, NArray(UInt32).new([size], Array.new(size) { |i| (i % 251).to_u32 }))
  NArray::Arena.open { run(Float32, size) }
  NArray::Arena.open { run(Float64, size) }
end
