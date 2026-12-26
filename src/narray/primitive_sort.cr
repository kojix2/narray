class NArray(T)
  private def sort_contiguous_runs(width : Int32) : NArray(T)
    arena = self.class.storage_arena
    output = @buffer.copy_data(arena).as(Slice(T))
    if width > 0
      {% if T <= Float %}
        (output.size // width).times do |row|
          values = output[row * width, width]
          if values.any? { |value| value.nan? || negative_zero?(value) }
            values.sort! { |a, b| compare_values(a, b) }
          else
            # Equal values have identical bits after excluding signed-zero
            # ambiguity and distinct NaN representations.
            values.unstable_sort!
          end
        end
      {% else %}
        if width >= 64
          scratch = Slice(T).new(width, T.zero)
          (output.size // width).times { |row| radix_sort_run(output[row * width, width], scratch) }
        else
          (output.size // width).times { |row| output[row * width, width].sort! }
        end
      {% end %}
    end
    NArray(T).from_storage(@shape.dup, Buffer(T).new(output, arena: arena))
  end

  private def negative_zero?(value : Float32) : Bool
    value.unsafe_as(UInt32) == 0x8000_0000_u32
  end

  private def negative_zero?(value : Float64) : Bool
    value.unsafe_as(UInt64) == 0x8000_0000_0000_0000_u64
  end

  private def radix_key(value : T) : UInt64
    {% if T <= Int::Signed %}
      value.to_i64.unsafe_as(UInt64) ^ (1_u64 << 63)
    {% else %}
      value.to_u64
    {% end %}
  end

  private def radix_sort_run(data : Slice(T), scratch : Slice(T)) : Nil
    count = data.size
    source = data.to_unsafe
    target = scratch.to_unsafe
    base, variation = radix_bounds(source, count)
    return if variation.zero?

    counts = StaticArray(Int32, 256).new(0)
    buckets = counts.to_unsafe
    (0...64).step(8) do |shift|
      remaining = variation >> shift
      break if remaining.zero?
      width = remaining < 255 ? remaining.to_i + 1 : 256

      buckets.clear(width)
      count.times do |i|
        digit = (((radix_key(source[i]) - base) >> shift) & 255_u64).to_i
        buckets[digit] += 1
      end

      total = 0
      width.times do |i|
        start = total
        total += buckets[i]
        buckets[i] = start
      end

      # Visiting in source order makes each digit pass stable.
      count.times do |i|
        value = source[i]
        digit = (((radix_key(value) - base) >> shift) & 255_u64).to_i
        index = buckets[digit]
        target[index] = value
        buckets[digit] = index + 1
      end
      source, target = target, source
    end
    data.to_unsafe.copy_from(source, count) unless source == data.to_unsafe
  end

  private def radix_bounds(input : Pointer(T), count : Int32) : Tuple(UInt64, UInt64)
    first = radix_key(input[0])
    minimum = maximum = first
    count.times do |i|
      key = radix_key(input[i])
      minimum = key if key < minimum
      maximum = key if key > maximum
    end
    {minimum, maximum - minimum}
  end
end
