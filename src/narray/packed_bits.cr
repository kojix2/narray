class NArray(T)
  # Fixed-length storage shared by boolean views. Unused bits in the last word are zero.
  private class PackedBits
    include Indexable::Mutable(Bool)

    WORD_BITS = 32

    getter size : Int32
    getter arena : Arena?
    protected getter words : Slice(UInt32)

    def initialize(@size : Int32, value : Bool = false, *, @arena : Arena? = Arena.current)
      word = value ? UInt32::MAX : 0_u32
      count = word_count
      @arena = nil if count == 0
      @words = if arena = @arena
                 arena.allocate(count, UInt32).to_slice(count).fill(word)
               else
                 Slice(UInt32).new(count, word)
               end
      clear_padding if value
    end

    def initialize(@size : Int32, @words : Slice(UInt32), @arena : Arena? = nil)
    end

    # Yield only complete words. The caller fills the remaining bits individually.
    def self.build_full_words(size : Int32, & : Int32 -> UInt32) : self
      bits = new(size)
      words = bits.words
      (size // WORD_BITS).times do |index|
        words.unsafe_put(index, yield(index * WORD_BITS))
      end
      bits
    end

    def self.build(size : Int32, & : Int32 -> Bool) : self
      bits = new(size)
      words = bits.words
      full_words = size // WORD_BITS
      full_words.times do |index|
        offset = index * WORD_BITS
        word = 0_u32
        WORD_BITS.times do |bit|
          word |= (yield(offset + bit) ? 1_u32 : 0_u32) << bit
        end
        words.unsafe_put(index, word)
      end
      if (tail = size % WORD_BITS) > 0
        offset = full_words * WORD_BITS
        word = 0_u32
        tail.times { |bit| word |= (yield(offset + bit) ? 1_u32 : 0_u32) << bit }
        words.unsafe_put(full_words, word)
      end
      bits
    end

    # Streams row-major output when a broadcast run can end partway through a word.
    def self.build_stream(size : Int32, *, arena : Arena? = Arena.current, &) : self
      bits = new(size, arena: arena)
      writer = Writer.new(bits.words)
      yield writer
      writer.finish
      bits
    end

    private class Writer
      def initialize(@words : Slice(UInt32))
        @index = 0
        @used = 0
        @word = 0_u32
      end

      def push(value : Bool) : Nil
        @word |= (value ? 1_u32 : 0_u32) << @used
        @used += 1
        finish if @used == WORD_BITS
      end

      def finish : Nil
        return if @used == 0
        @words[@index] = @word
        @index += 1
        @used = 0
        @word = 0_u32
      end
    end

    def unsafe_fetch(index : Int) : Bool
      (@words.unsafe_fetch(index // WORD_BITS) & (1_u32 << (index % WORD_BITS))) != 0
    end

    def unsafe_put(index : Int, value : Bool) : Nil
      word_index, bit = index.divmod(WORD_BITS)
      mask = 1_u32 << bit
      word = @words.unsafe_fetch(word_index)
      @words.unsafe_put(word_index, value ? word | mask : word & ~mask)
    end

    def fill(value : Bool) : self
      @words.fill(value ? UInt32::MAX : 0_u32)
      clear_padding if value
      self
    end

    # Copies a run from a separate buffer, preserving bits outside the run.
    def copy_run_from(source : PackedBits, source_offset : Int32, output_offset : Int32, count : Int32) : Nil
      return if count == 0

      input = source.words.to_unsafe
      output = @words.to_unsafe
      output_word, output_bit = output_offset.divmod(WORD_BITS)

      if output_bit > 0
        prefix = {count, WORD_BITS - output_bit}.min
        mask = ((1_u32 << prefix) - 1) << output_bit
        value = read_partial_word(input, source_offset, prefix) << output_bit
        output[output_word] = (output[output_word] & ~mask) | value
        source_offset += prefix
        count -= prefix
        output_word += 1
      end

      full_words, tail = count.divmod(WORD_BITS)
      if full_words > 0
        source_word, source_bit = source_offset.divmod(WORD_BITS)
        if source_bit == 0
          if full_words <= 4
            full_words.times { |i| output[output_word + i] = input[source_word + i] }
          else
            (output + output_word).copy_from(input + source_word, full_words)
          end
        else
          # An unaligned source word spans two consecutive storage words.
          previous = input[source_word]
          full_words.times do |index|
            following = input[source_word + index + 1]
            output[output_word + index] = (previous >> source_bit) | (following << (WORD_BITS - source_bit))
            previous = following
          end
        end
      end

      if tail > 0
        index = output_word + full_words
        mask = (1_u32 << tail) - 1
        value = read_partial_word(input, source_offset + full_words * WORD_BITS, tail)
        output[index] = (output[index] & ~mask) | value
      end
    end

    # Count is strictly less than a word. Read the next word only if the run crosses into it.
    private def read_partial_word(input : Pointer(UInt32), offset : Int32, count : Int32) : UInt32
      word, bit = offset.divmod(WORD_BITS)
      value = input[word] >> bit
      if count > WORD_BITS - bit
        value |= input[word + 1] << (WORD_BITS - bit)
      end
      value & ((1_u32 << count) - 1)
    end

    def transpose_matrix(start : Int32, rows : Int32, columns : Int32, arena : Arena?) : self
      result = self.class.new(rows * columns, arena: arena)
      input = @words.to_unsafe
      output = result.words.to_unsafe

      (0...rows).step(8) do |row|
        height = {rows - row, 8}.min
        (0...columns).step(8) do |column|
          width = {columns - column, 8}.min
          tile = 0_u64
          height.times do |i|
            offset = start + (row + i) * columns + column
            tile |= read_partial_word(input, offset, width).to_u64 << (8 * i)
          end
          tile = transpose_tile(tile)
          width.times do |i|
            offset = (column + i) * rows + row
            word, bit = offset.divmod(WORD_BITS)
            value = ((tile >> (8 * i)) & 255_u64).to_u32
            output[word] |= value << bit
            if height > WORD_BITS - bit
              output[word + 1] |= value >> (WORD_BITS - bit)
            end
          end
        end
      end
      result
    end

    # Swap adjacent power-of-two blocks on opposite sides of the diagonal.
    private def transpose_tile(tile : UInt64) : UInt64
      {% for shift, mask in {7 => 0x00aa00aa00aa00aa_u64, 14 => 0x0000cccc0000cccc_u64, 28 => 0x00000000f0f0f0f0_u64} %}
        changes = (tile ^ (tile >> {{ shift }})) & {{ mask }}
        tile ^= changes ^ (changes << {{ shift }})
      {% end %}
      tile
    end

    def replace(other : PackedBits) : self
      raise ArgumentError.new("Packed bit sizes do not match") unless size == other.size
      @words.copy_from(other.words) unless same?(other)
      self
    end

    def dup(arena : Arena? = Arena.current) : self
      count = @words.size
      return self.class.new(0, Slice(UInt32).empty) if count == 0

      output = arena ? arena.allocate(count, UInt32) : GC.malloc_atomic(count.to_i64 * sizeof(UInt32)).as(UInt32*)
      output.copy_from(@words.to_unsafe, count)
      self.class.new(size, output.to_slice(count), arena)
    end

    def ==(other : PackedBits) : Bool
      size == other.size && @words == other.words
    end

    def count(value : Bool) : Int32
      set = @words.sum(&.popcount)
      value ? set : size - set
    end

    def all? : Bool
      count(true) == size
    end

    def each_true_run(& : Int32, Int32 ->) : Nil
      @words.each_with_index do |packed, index|
        offset = index * WORD_BITS
        if packed == UInt32::MAX
          yield offset, WORD_BITS
        else
          word = packed
          until word == 0
            yield offset + word.trailing_zeros_count, 1
            word &= word &- 1
          end
        end
      end
    end

    def combine(other : PackedBits, & : UInt32, UInt32 -> UInt32) : self
      raise ArgumentError.new("Packed bit sizes do not match") unless size == other.size
      count = @words.size
      return self.class.new(0, Slice(UInt32).empty) if count == 0

      left = @words.to_unsafe
      right = other.words.to_unsafe
      # Every word is overwritten, and AND, OR, and XOR preserve zero padding.
      arena = Arena.current
      output = arena ? arena.allocate(count, UInt32) : GC.malloc_atomic(count.to_i64 * sizeof(UInt32)).as(UInt32*)
      count.times do |index|
        output[index] = yield(left[index], right[index])
      end
      self.class.new(size, output.to_slice(count), arena)
    end

    def invert : self
      result = self.class.new(size)
      @words.each_with_index { |word, index| result.words.unsafe_put(index, ~word) }
      result.clear_padding
      result
    end

    private def word_count : Int32
      ((size.to_i64 + WORD_BITS - 1) // WORD_BITS).to_i32
    end

    protected def clear_padding : Nil
      tail = size % WORD_BITS
      @words[-1] &= (1_u32 << tail) - 1 if tail > 0
    end
  end
end
