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
      fun narray_metal_release(handle : Void*)
      fun narray_metal_zeros(bytes : LibC::SizeT) : Void*
      fun narray_metal_matmul(left : Void*, right : Void*, rows : UInt32, length : UInt32,
                              columns : UInt32, batches : UInt32, left_offsets : Int32*,
                              right_offsets : Int32*) : Void*
    end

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
      storage = Storage.new(LibMetal.narray_metal_upload(flat.to_unsafe.as(Void*), bytes(flat.size, U)))
      Tensor(U).new(storage, source.shape)
    end

    def self.zeros(type : U.class, shape : ::Array(Int32)) : Tensor(U) forall U
      storage = Storage.new(LibMetal.narray_metal_zeros(bytes(Layout.size(shape), U)))
      Tensor(U).new(storage, shape.dup)
    end

    protected def self.bytes(count : Int32, type : U.class) : LibC::SizeT forall U
      {% unless U == Float32 || U == Int32 || U == UInt32 || U == Bool %}
        {{ raise "NArray::Metal supports Float32, Int32, UInt32 and Bool storage" }}
      {% end %}
      count.to_u64 * sizeof(U)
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

      # Downloads the result into independent CPU storage. This is a
      # synchronization point for the Metal commands that produced it.
      def to_cpu : NArray(U)
        {% if U == Bool %}
          flat = ::Array(Bool).new(size, false)
          download(flat.to_unsafe)
          NArray(Bool).from_storage(shape, flat)
        {% else %}
          buffer = NArray(U).build_buffer(size, arena: nil) { |output| download(output) }
          download(Pointer(U).null) if empty?
          NArray(U).from_storage(shape, buffer)
        {% end %}
      end

      def reshape(new_shape : ::Array(Int32)) : self
        self.class.new(@storage, Layout.reshape(new_shape, size))
      end

      def reshape(*dimensions : Int32) : self
        reshape(dimensions.to_a)
      end

      # Matrix multiplication with batch broadcasting and vector contraction.
      # A vector-vector product is a GPU-resident zero-dimensional tensor.
      def matmul(other : Tensor(Float32)) : Tensor(Float32)
        {% unless U == Float32 %}
          {{ raise "NArray::Metal matrix multiplication requires Float32 operands" }}
        {% end %}
        a_vector, b_vector = ndim == 1, other.ndim == 1
        right = other.dimensions
        if ndim == 0 || other.ndim == 0
          raise ArgumentError.new("Matrix multiplication requires rank one or higher")
        end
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
        return Metal.zeros(Float32, result_shape) if Layout.size(result_shape) == 0 || length == 0

        a_offsets, b_offsets = if a_batch == batch && b_batch == batch
                                 {nil, nil}
                               else
                                 {matrix_offsets(a_batch, batch, rows * length),
                                  matrix_offsets(b_batch, batch, length * columns)}
                               end
        result = with_handle do |left_handle|
          other.with_handle do |right_handle|
            LibMetal.narray_metal_matmul(left_handle, right_handle, rows.to_u32, length.to_u32,
              columns.to_u32, Layout.size(batch).to_u32, a_offsets ? a_offsets.to_unsafe : Pointer(Int32).null,
              b_offsets ? b_offsets.to_unsafe : Pointer(Int32).null)
          end
        end
        self.class.new(Storage.new(result), result_shape)
      end

      def dot(other : Tensor(Float32)) : Tensor(Float32)
        matmul(other)
      end

      protected def dimensions : ::Array(Int32)
        @shape
      end

      protected def with_handle(& : Void* -> V) : V forall V
        @storage.with_handle { |handle| yield handle }
      end

      private def download(output : U*) : Nil
        with_handle do |handle|
          if LibMetal.narray_metal_download(handle, output.as(Void*), Metal.bytes(size, U)) == 0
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
