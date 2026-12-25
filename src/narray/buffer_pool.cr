class NArray(T)
  # Allocates disjoint regions of pointer-free, GC-managed chunks. A Slice
  # keeps its chunk alive through its data pointer, even after rollover.
  private class BufferPool
    @@medium = new(8 * 1024 * 1024)
    @@large = new(32 * 1024 * 1024)

    def self.allocate(length : Int) : UInt8*
      case length
      when 256 * 1024..1024 * 1024
        @@medium.allocate(length.to_i32)
      when 1024 * 1024..8 * 1024 * 1024
        @@large.allocate(length.to_i32)
      else
        GC.malloc_atomic(length).as(UInt8*)
      end
    end

    def initialize(@capacity : Int32)
      @lock = Mutex.new
      @chunk = Pointer(UInt8).null
      @offset = @capacity
    end

    def allocate(length : Int32) : UInt8*
      aligned = (length + 15) & ~15
      if pointer = @lock.synchronize { reserve(aligned) }
        return pointer
      end

      # The allocator can run finalizers. Keep it outside the reservation lock.
      chunk = GC.malloc_atomic(@capacity).as(UInt8*)
      @lock.synchronize do
        reserve(aligned) || begin
          @chunk = chunk
          @offset = aligned
          chunk
        end
      end
    end

    private def reserve(length : Int32) : UInt8*?
      return if length > @capacity - @offset
      pointer = @chunk + @offset
      @offset += length
      pointer
    end
  end
end
