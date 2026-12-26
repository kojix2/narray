require "c/stdlib"

class NArray(T)
  # **Experimental API.** The interface may change in future releases.
  # Stores temporary numeric array elements in native memory owned by a block.
  class Arena
    class ClosedError < Exception
    end

    private record Chunk, data : UInt8*, capacity : Int64

    # Nested scopes share spare chunks. Each scope keeps its active chunks
    # separate so an outer array can still allocate while a child is active.
    private class Pool
      @spare = [] of Chunk

      def acquire(capacity : Int64) : Chunk
        if index = @spare.rindex { |chunk| chunk.capacity >= capacity }
          return @spare.delete_at(index)
        end

        data = LibC.malloc(LibC::SizeT.new(capacity)).as(UInt8*)
        raise "Unable to allocate NArray arena chunk" if data.null?

        Chunk.new(data, capacity)
      end

      def recycle(chunks : ::Array(Chunk)) : Nil
        @spare.concat(chunks)
      end

      def release : Nil
        @spare.each { |chunk| LibC.free(chunk.data.as(Void*)) }
        @spare.clear
      end
    end

    # malloc provides the base alignment. Preserve it for primitive values,
    # including 128-bit integers, when carving out individual buffers.
    private ALIGNMENT = 16_i64

    @chunks = [] of Chunk
    @used = 0_i64
    @closed = false

    private def initialize(@chunk_size : Int64, @fiber_id : UInt64, @pool : Pool?, @owns_pool : Bool)
    end

    # **Experimental.** Uses this arena for new numeric array data on the calling fiber.
    # Call `NArray#copy` inside the block to keep an array after it ends.
    def self.open(*, chunk_size : Int = 64 * 1024, &)
      raise ArgumentError.new("Arena chunk size must be positive") unless chunk_size > 0

      fiber = Fiber.current
      previous = fiber.narray_active_arena
      pool = previous.try(&.pool) || Pool.new
      arena = new(chunk_size.to_i64, fiber.object_id, pool, previous.nil?)
      fiber.narray_active_arena = arena
      begin
        yield
      ensure
        fiber.narray_active_arena = previous
        arena.release
      end
    end

    # :nodoc:
    def self.current : Arena?
      Fiber.current.narray_active_arena
    end

    # :nodoc:
    def check_access : Nil
      raise ClosedError.new("NArray arena has closed. Call copy inside the arena to keep its data.") if @closed
      unless Fiber.current.object_id == @fiber_id
        raise ArgumentError.new("NArray arena storage belongs to a different fiber")
      end
    end

    # :nodoc:
    def allocate(count : Int32, type : U.class) : U* forall U
      check_access
      bytes = count.to_i64 * sizeof(U)
      start = (@used + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
      chunk = @chunks.last?
      if !chunk || bytes > chunk.capacity - start
        chunk = pool.acquire({@chunk_size, bytes}.max)
        @chunks << chunk
        start = 0_i64
      end

      @used = start + bytes
      (chunk.data + start).as(U*)
    end

    protected def release : Nil
      @closed = true
      if @owns_pool
        @chunks.each { |chunk| LibC.free(chunk.data.as(Void*)) }
        pool.release
      else
        pool.recycle(@chunks)
      end
      @chunks = [] of Chunk
      @pool = nil
    end

    protected def pool : Pool
      @pool.not_nil!
    end
  end
end

class Fiber
  # :nodoc:
  property narray_active_arena : NArray::Arena?
end
