class NArray(T)
  private def sort_contiguous_runs(width : Int32) : NArray(T)
    output = @buffer.copy_data.as(Slice(T))
    if width > 0
      {% if T <= Float %}
        repeated = FloatRunCounts(T).new if width >= 64
        (output.size // width).times do |row|
          values = output[row * width, width]
          next if repeated && repeated.sort_known(values)

          if values.any? { |value| value.nan? || negative_zero?(value) }
            values.sort! { |a, b| compare_values(a, b) }
          elsif !repeated || !repeated.sort_new(values)
            # Equal values have identical bits after excluding signed-zero
            # ambiguity and distinct NaN representations.
            values.unstable_sort!
          end
        end
      {% else %}
        if width >= 64
          scratch = Slice(T).new(width, T.zero)
          (output.size // width).times do |row|
            values = output[row * width, width]
            {% if (T == Int32 || T == UInt32) && flag?(:linux) && flag?(:x86_64) &&
                    compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
              if width == 64 && CpuFeatures::AVX2
                sort_int32_network(values.to_unsafe)
                next
              end
            {% end %}
            radix_sort_run(values, scratch) unless try_counting_sort(values)
          end
        else
          (output.size // width).times { |row| output[row * width, width].sort! }
        end
      {% end %}
    end
    NArray(T).from_storage(@shape.dup, output)
  end

  {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
    {% for type in [Int32, UInt32] %}
      # A bitonic network sorts 64 values in eight 256-bit registers.
      @[TargetFeature("+avx2")]
      private def sort_int32_network(input : Pointer({{type}})) : Nil
        {% minimum = type == Int32 ? "vpminsd" : "vpminud" %}
        {% maximum = type == Int32 ? "vpmaxsd" : "vpmaxud" %}
        {% code = [] of String %}
        {% for reg in 0..7 %}
          {% code << "vmovdqu #{32 * reg}($0), %ymm#{reg}" %}
        {% end %}
        {% for phase in 1..6 %}
          {% direction = 1 << phase %}
          {% for step in 1..phase %}
            {% stride = 1 << (phase - step) %}
            {% for reg in 0..7 %}
              {% if stride >= 8 %}
                # This comparison is between two registers in the same lanes.
                {% peer = reg ^ (stride // 8) %}
                {% if reg < peer %}
                  {% ascending = (reg * 8 & direction) == 0 %}
                  {% first = ascending ? minimum : maximum %}
                  {% second = ascending ? maximum : minimum %}
                  {% code << "#{first} %ymm#{peer}, %ymm#{reg}, %ymm8" %}
                  {% code << "#{second} %ymm#{reg}, %ymm#{peer}, %ymm#{peer}" %}
                  {% code << "vmovdqa %ymm8, %ymm#{reg}" %}
                {% end %}
              {% else %}
                # Shuffle the comparison partners within the same register.
                {% if stride == 4 %}
                  {% code << "vperm2i128 $$1, %ymm#{reg}, %ymm#{reg}, %ymm8" %}
                {% else %}
                  {% code << "vpshufd $$#{stride == 1 ? 177 : 78}, %ymm#{reg}, %ymm8" %}
                {% end %}
                {% mask = 0 %}
                {% for lane in 0..7 %}
                  {% index = reg * 8 + lane %}
                  {% if ((index & stride) == 0) != ((index & direction) == 0) %}
                    {% mask = mask | (1 << lane) %}
                  {% end %}
                {% end %}
                {% code << "#{maximum} %ymm8, %ymm#{reg}, %ymm9" %}
                {% code << "#{minimum} %ymm8, %ymm#{reg}, %ymm8" %}
                {% code << "vpblendd $$#{mask}, %ymm9, %ymm8, %ymm#{reg}" %}
              {% end %}
            {% end %}
          {% end %}
        {% end %}
        {% for reg in 0..7 %}
          {% code << "vmovdqu %ymm#{reg}, #{32 * reg}($0)" %}
        {% end %}
        asm({{code.join("\n")}} : : "r"(input)
          : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "memory"
          : "volatile")
      end
    {% end %}
  {% end %}

  # Adjacent rows often contain the same small set of values. Reuse
  # its sorted order whenever all values in the current row are known.
  private struct FloatRunCounts(U)
    @keys = StaticArray(U, 32).new(U.zero)
    @slots = StaticArray(Int32, 64).new(0)
    @size = 0
    @gave_up = false

    def sort_known(values : Slice(U)) : Bool
      @size > 0 && write_sorted(values)
    end

    def sort_new(values : Slice(U)) : Bool
      return false if @gave_up

      @slots.to_unsafe.clear(@slots.size)
      @size = 0
      values.each do |value|
        slot = lookup(value)
        next if @slots[slot] > 0
        if @size == @keys.size
          @size = 0
          @gave_up = true
          return false
        end
        @keys[@size] = value
        @size += 1
        @slots[slot] = @size
      end

      keys = @keys.to_unsafe.to_slice(@size)
      keys.unstable_sort!
      @slots.to_unsafe.clear(@slots.size)
      keys.each_with_index { |key, index| @slots[lookup(key)] = index + 1 }
      write_sorted(values)
    end

    @[AlwaysInline]
    private def bits_of(value : U) : UInt64
      {% if U == Float32 %}
        value.unsafe_as(UInt32).to_u64
      {% else %}
        value.unsafe_as(UInt64)
      {% end %}
    end

    @[AlwaysInline]
    private def lookup(value : U) : Int32
      bits = bits_of(value)
      slot = (((bits ^ (bits >> 32)) &* 0x9e3779b97f4a7c15_u64) >> 58).to_i
      slots = @slots.to_unsafe
      keys = @keys.to_unsafe
      loop do
        entry = slots[slot]
        return slot if entry == 0 || bits_of(keys[entry - 1]) == bits
        slot = (slot + 1) & 63
      end
    end

    private def write_sorted(values : Slice(U)) : Bool
      counts = uninitialized StaticArray(Int32, 32)
      counts.to_unsafe.clear(@size)
      values.each do |value|
        entry = @slots[lookup(value)]
        return false if entry == 0
        counts[entry - 1] += 1
      end
      cursor = values.to_unsafe
      @size.times do |i|
        count = counts[i]
        if count > 0
          cursor.to_slice(count).fill(@keys[i])
          cursor += count
        end
      end
      true
    end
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

  # Count values in a small range centered near the first item. Abort
  # before writing any results if a later value falls outside the range.
  private def try_counting_sort(data : Slice(T)) : Bool
    input = data.to_unsafe
    first = radix_key(input[0])
    base = first >= 32 ? {first - 32, UInt64::MAX - 63}.min : 0_u64
    counts = StaticArray(Int32, 64).new(0)
    buckets = counts.to_unsafe
    size = data.size
    size.times do |i|
      offset = radix_key(input[i]) &- base
      return false if offset >= 64
      buckets[offset.to_i] += 1
    end

    minimum = {% if T <= Int::Signed %}
                (base ^ (1_u64 << 63)).unsafe_as(Int64)
              {% else %}
                base.unsafe_as(Int64)
              {% end %}
    cursor = input
    counts.each_with_index do |count, offset|
      next if count == 0
      cursor.to_slice(count).fill(T.new!(minimum &+ offset.to_i64))
      cursor += count
    end
    true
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
