require "c/stdlib"

class NArray(T)
  # **Experimental API.** The interface may change in future releases.
  #
  # `NArray::Arena.open` places new primitive numeric, `Complex`, and packed
  # `Bool` array data in native memory on the calling fiber. Array metadata and
  # other element types use garbage-collected storage. Arrays created before
  # opening the arena retain their storage lifetime when updated inside it.
  # Each fiber can open its own arena in a parallel execution context. Copy an
  # arena-backed array in its owning fiber before sending it to another fiber.
  #
  # ## Keeping a result
  #
  # Arena-backed data, including views of that data, becomes invalid when its
  # block ends. Reading those elements afterward raises `ClosedError`. Return a
  # scalar or call `NArray#copy` inside the block to keep an independent array.
  #
  # ```
  # require "narray"
  #
  # total, saved = NArray::Arena.open do
  #   values = NArray(Float64)[1, 2, 3] + 10
  #   {values.sum, values.copy}
  # end
  #
  # p total      # => 36.0
  # p saved.to_a # => [11.0, 12.0, 13.0]
  # ```
  #
  # ## Reusing memory in a loop
  #
  # Use one block for a group of arrays with the same lifetime. To reuse memory
  # between loop iterations, open another block inside each iteration. Closing
  # an inner block makes its chunks available for reuse and keeps the outer
  # arrays valid. The outermost block frees all chunks when it exits, including
  # on exceptions.
  #
  # ```
  # require "narray"
  #
  # NArray::Arena.open do
  #   input = NArray(Float64)[1, 2, 3]
  #   2.times do
  #     total = NArray::Arena.open do
  #       (input + 2).sum
  #     end
  #     p total # => 12.0 on each iteration
  #   end
  #   p input.to_a # => [1.0, 2.0, 3.0]
  # end
  # ```
  class Arena
    # Raised when accessing array storage owned by a closed arena.
    #
    # ```
    # a = NArray::Arena.open { NArray(Int32)[1, 2] }
    # status = begin
    #   a[0]
    # rescue NArray::Arena::ClosedError
    #   :closed
    # end
    # status # => :closed
    # ```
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
    # Other fibers can inspect this flag when rejecting access. Only the owning
    # fiber can use the chunks, so the flag does not publish their contents.
    @closed = Atomic(Bool).new(false)

    private def initialize(@chunk_size : Int64, @fiber_id : UInt64, @pool : Pool?, @owns_pool : Bool)
    end

    # Runs a block with an active arena and returns the block's result.
    #
    # *chunk_size* sets the minimum size of a newly allocated chunk in bytes.
    # The arena acquires more chunks as needed. A nonpositive size raises
    # `ArgumentError`.
    #
    # ```
    # total = NArray::Arena.open(chunk_size: 4096) do
    #   NArray(Int32)[1, 2, 3].sum
    # end
    # total # => 6
    # ```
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
      if @closed.get(:relaxed)
        raise ClosedError.new("NArray arena has closed. Call copy inside the arena to keep its data.")
      end
      unless Fiber.current.object_id == @fiber_id
        raise ArgumentError.new("NArray arena storage belongs to a different fiber")
      end
    end

    # :nodoc:
    def allocate(count : Int32, type : U.class) : U* forall U
      check_access
      raise ArgumentError.new("Arena allocation count cannot be negative") if count < 0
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
      @closed.set(true, :relaxed)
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
      @pool || raise ClosedError.new("NArray arena has closed.")
    end
  end
end

# :nodoc:
class Fiber
  # :nodoc:
  property narray_active_arena : NArray::Arena?
end
