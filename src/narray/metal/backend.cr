class NArray(T)
  # GPU-resident arrays for Apple silicon. Enable with `-D narray_metal` and
  # link the native backend. Use `upload` and `Tensor#to_cpu` for transfers.
  module Metal
    class Error < Exception
    end

    @[Link(framework: "Foundation")]
    @[Link(framework: "Metal")]
    @[Link(framework: "MetalPerformanceShaders")]
    private lib LibMetal
      fun narray_metal_available : LibC::Int
      fun narray_metal_error : UInt8*
      fun narray_metal_upload(data : Void*, bytes : LibC::SizeT) : Void*
      fun narray_metal_download(handle : Void*, data : Void*, bytes : LibC::SizeT) : LibC::Int
      fun narray_metal_wait(handle : Void*) : LibC::Int
      fun narray_metal_release(handle : Void*)
      fun narray_metal_zeros(bytes : LibC::SizeT) : Void*
      fun narray_metal_dispatch(name : UInt8*, first : Void*, second : Void*, third : Void*,
                                bytes : LibC::SizeT, count : UInt32, parameters : UInt32*,
                                parameter_bytes : LibC::SizeT, group_width : UInt32, options : UInt32) : Void*
      fun narray_metal_matmul(left : Void*, right : Void*, rows : UInt32, length : UInt32,
                              columns : UInt32, batches : UInt32, left_offsets : Int32*,
                              right_offsets : Int32*) : Void*
      fun narray_metal_lu(source : Void*, order : UInt32) : Void*
    end

    # The GC accounts for the small Crystal owners, while Metal accounts for
    # their much larger allocations. Reclaim orphaned owners periodically
    # even in loops that allocate very little Crystal heap memory.
    private COLLECTION_INTERVAL = 512_u64 * 1024 * 1024
    @@allocated = Atomic(UInt64).new(0_u64)

    private class Storage
      def initialize(@handle : Void*)
        raise Error.new(String.new(LibMetal.narray_metal_error)) if @handle.null?
      end

      @[AlwaysInline]
      def with_handle(& : Void* -> U) : U forall U
        yield @handle
      ensure
        # Keep the finalizable owner live through the C call, even when the
        # call is the last use of its Crystal tensor.
        asm("" :: "r"(self) : "memory" : "volatile") # ameba:disable Lint/UnusedExpression
      end

      def finalize
        LibMetal.narray_metal_release(@handle) unless @handle.null?
      end
    end

    def self.available? : Bool
      LibMetal.narray_metal_available != 0
    end

    # Copies the CPU array's logical values into independent Metal storage.
    def self.upload(source : NArray(U)) : Tensor(U) forall U
      flat = {% if U == Bool %}
               # CPU masks use packed bits. A GPU mask uses a byte per element.
               source.data
             {% else %}
               source.elements
             {% end %}
      storage = Storage.new(LibMetal.narray_metal_upload(flat.to_unsafe.as(Void*), allocation_size(flat.size, U)))
      Tensor(U).new(storage, source.shape)
    end

    def self.zeros(type : U.class, shape : ::Array(Int32)) : Tensor(U) forall U
      storage = Storage.new(LibMetal.narray_metal_zeros(allocation_size(Layout.size(shape), U)))
      Tensor(U).new(storage, shape.dup)
    end

    # Places a scalar in a zero-dimensional GPU tensor.
    def self.scalar(value : U) : Tensor(U) forall U
      storage = Storage.new(LibMetal.narray_metal_upload(pointerof(value).as(Void*), allocation_size(1, U)))
      Tensor(U).new(storage, [] of Int32)
    end

    protected def self.bytes(count : Int32, type : U.class) : LibC::SizeT forall U
      dtype(U)
      count.to_u64 * sizeof(U)
    end

    protected def self.allocation_size(count : Int32, type : U.class) : LibC::SizeT forall U
      amount = bytes(count, U)
      previous = @@allocated.add(amount, :relaxed)
      if previous + amount >= COLLECTION_INTERVAL && @@allocated.swap(0_u64, :relaxed) >= COLLECTION_INTERVAL
        GC.collect
      end
      amount
    end

    # Keep the ABI tags in sync with the shader's DataType enum.
    protected def self.dtype(type : U.class) : UInt32 forall U
      {% if U == Float32 %}
        0_u32
      {% elsif U == Int32 %}
        1_u32
      {% elsif U == UInt32 %}
        2_u32
      {% elsif U == Bool %}
        3_u32
      {% elsif U == Int64 %}
        4_u32
      {% elsif U == UInt64 %}
        5_u32
      {% elsif U == Int8 %}
        6_u32
      {% elsif U == UInt8 %}
        7_u32
      {% elsif U == Int16 %}
        8_u32
      {% elsif U == UInt16 %}
        9_u32
      {% else %}
        {{ raise "NArray::Metal supports Float32, Bool and 8-, 16-, 32- or 64-bit integer storage" }}
      {% end %}
    end

    protected def self.with_handle(tensor : Tensor?, &)
      if tensor
        tensor.with_handle { |handle| yield handle }
      else
        yield Pointer(Void).null
      end
    end

    protected def self.launch(name : String, shape : ::Array(Int32), type : U.class,
                              params : ::Array(UInt32), first : Tensor? = nil,
                              second : Tensor? = nil, third : Tensor? = nil,
                              *, groups : Int32? = nil, width : UInt32 = 0_u32,
                              checked : Bool = false, clear : Bool = false) : Tensor(U) forall U
      size = Layout.size(shape)
      output_bytes = allocation_size(size, U)
      options = (checked ? 1_u32 : 0_u32) | (clear ? 2_u32 : 0_u32)
      result = with_handle(first) do |first_handle|
        with_handle(second) do |second_handle|
          with_handle(third) do |third_handle|
            LibMetal.narray_metal_dispatch(name, first_handle, second_handle, third_handle,
              output_bytes, (groups || size).to_u32,
              params.to_unsafe, params.size.to_u64 * sizeof(UInt32), width, options)
          end
        end
      end
      Tensor(U).new(Storage.new(result), shape)
    end

    protected def self.broadcast_layout(output : ::Array(Int32), *shapes : ::Array(Int32)) : ::Array(UInt32)
      return [0_u32] if shapes.all? { |shape| shape == output }

      layout = [output.size.to_u32]
      layout.concat(output.map(&.to_u32))
      shapes.each do |shape|
        # A zero-length output dispatches no threads. Skip strides for its
        # possibly oversized trailing dimensions.
        strides = output.includes?(0) ? ::Array(Int32).new(output.size, 0) : Layout.broadcast_strides(shape, output)
        layout.concat(strides.map(&.to_u32))
      end
      layout
    end

    # An immutable dense array whose values live in a Metal buffer.
    class Tensor(U)
      getter size : Int32

      def initialize(@storage : Storage, @shape : ::Array(Int32))
        @size = Layout.size(@shape)
      end

      def shape : ::Array(Int32)
        @shape.dup
      end

      def ndim : Int32
        @shape.size
      end

      def empty? : Bool
        size == 0
      end

      def size_bytes : UInt64
        Metal.bytes(size, U)
      end

      # Waits for the tensor without copying its contents back to Crystal.
      def synchronize : self
        with_handle do |handle|
          if LibMetal.narray_metal_wait(handle) == 0
            raise Error.new(String.new(LibMetal.narray_metal_error))
          end
        end
        self
      end

      # Downloads the result into independent CPU storage. This is a
      # synchronization point for the Metal commands that produced it.
      def to_cpu : NArray(U)
        download_to_cpu(shape, size)
      end

      def reshape(new_shape : ::Array(Int32)) : self
        self.class.new(@storage, Layout.reshape(new_shape, size))
      end

      def reshape(*dimensions : Int32) : self
        reshape(dimensions.to_a)
      end

      # Matrix multiplication with batch broadcasting and vector contraction.
      # A vector-vector product is a GPU-resident zero-dimensional tensor.
      def matmul(other : Tensor(U)) : self
        {% if U == Bool %}
          {{ raise "NArray::Metal matrix multiplication requires numeric operands" }}
        {% end %}
        a_vector, b_vector = ndim == 1, other.ndim == 1
        right = other.dimensions
        return self * other if ndim == 0 || other.ndim == 0
        rows = a_vector ? 1 : @shape[-2]
        length = @shape[-1]
        columns = b_vector ? 1 : right[-1]
        unless length == (b_vector ? right[0] : right[-2])
          raise ArgumentError.new("Inner dimensions must match: #{@shape} and #{right}")
        end

        a_batch = a_vector ? [] of Int32 : @shape[...-2]
        b_batch = b_vector ? [] of Int32 : right[...-2]
        batch = NArray.broadcast_shapes(a_batch, b_batch) ||
                raise ArgumentError.new("Incompatible matrix batch shapes: #{a_batch} and #{b_batch}")
        result_shape = batch.dup
        result_shape << rows unless a_vector
        result_shape << columns unless b_vector
        return Metal.zeros(U, result_shape) if Layout.size(result_shape) == 0 || length == 0

        a_offsets, b_offsets = if a_batch == batch && b_batch == batch
                                 {nil, nil}
                               else
                                 {matrix_offsets(a_batch, batch, rows * length),
                                  matrix_offsets(b_batch, batch, length * columns)}
                               end
        batches = Layout.size(batch)
        {% if U == Float32 %}
          Metal.allocation_size(Layout.size(result_shape), U)
          result = with_handle do |left_handle|
            other.with_handle do |right_handle|
              LibMetal.narray_metal_matmul(left_handle, right_handle, rows.to_u32, length.to_u32,
                columns.to_u32, batches.to_u32, a_offsets ? a_offsets.to_unsafe : Pointer(Int32).null,
                b_offsets ? b_offsets.to_unsafe : Pointer(Int32).null)
            end
          end
          self.class.new(Storage.new(result), result_shape)
        {% else %}
          integer_matmul(other, result_shape, rows, length, columns, batches, a_offsets, b_offsets)
        {% end %}
      end

      def dot(other : Tensor(U)) : self
        matmul(other)
      end

      protected def dimensions : ::Array(Int32)
        @shape
      end

      protected def with_handle(& : Void* -> V) : V forall V
        @storage.with_handle { |handle| yield handle }
      end

      protected def download_prefix(length : Int32) : NArray(U)
        unless ndim == 1 && 0 <= length <= size
          raise ArgumentError.new("Invalid Metal selection length")
        end
        download_to_cpu([length], length)
      end

      private def download_to_cpu(dimensions : ::Array(Int32), length : Int32) : NArray(U)
        {% if U == Bool %}
          flat = ::Array(Bool).new(length, false)
          download(flat.to_unsafe, length)
          packed = PackedBits.build_stream(length, arena: nil) do |writer|
            flat.each { |value| writer.push(value) }
          end
          NArray(Bool).from_storage(dimensions, packed)
        {% else %}
          buffer = NArray(U).build_buffer(length, arena: nil) { |output| download(output, length) }
          download(Pointer(U).null, 0) if length.zero?
          NArray(U).from_storage(dimensions, buffer)
        {% end %}
      end

      private def download(output : U*, length : Int32) : Nil
        with_handle do |handle|
          if LibMetal.narray_metal_download(handle, output.as(Void*), Metal.bytes(length, U)) == 0
            raise Error.new(String.new(LibMetal.narray_metal_error))
          end
        end
      end

      private def matrix_offsets(source : ::Array(Int32), target : ::Array(Int32), cells : Int32)
        offsets = ::Array(Int32).new(Layout.size(target), 0)
        Layout.each_offset(target, Layout.broadcast_strides(source, target)) do |index, offset|
          offsets[index] = offset * cells
        end
        offsets
      end
    end

    alias Matrix = Tensor(Float32)
  end
end

require "./elementwise"
require "./layout"
require "./statistics"
require "./ordering"
require "./manipulation"
require "./matrix"
require "./linalg"
