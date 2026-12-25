class NArray(T)
  # Fixed-length storage shared by boolean views. Unused bits in the last word are zero.
  private class PackedBits
    include Indexable::Mutable(Bool)

    WORD_BITS = 32

    getter size : Int32
    protected getter words : Slice(UInt32)

    def initialize(@size : Int32, value : Bool = false)
      @words = Slice(UInt32).new(word_count, value ? UInt32::MAX : 0_u32)
      clear_padding if value
    end

    def initialize(@size : Int32, @words : Slice(UInt32))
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
    def self.build_stream(size : Int32, &) : self
      bits = new(size)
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

    def replace(other : PackedBits) : self
      raise ArgumentError.new("Packed bit sizes do not match") unless size == other.size
      @words.copy_from(other.words) unless same?(other)
      self
    end

    def dup : self
      self.class.new(size).replace(self)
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
      output = GC.malloc_atomic(count * sizeof(UInt32)).as(UInt32*)
      count.times do |index|
        output[index] = yield(left[index], right[index])
      end
      self.class.new(size, output.to_slice(count))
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
