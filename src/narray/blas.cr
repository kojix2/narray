require "complex"

{% if (flag?(:linux) || flag?(:darwin) || flag?(:freebsd)) && !flag?(:static) %}
  require "c/dlfcn"
{% end %}

class NArray(T)
  private module BLAS
    ROW_MAJOR = 101
    NO_TRANS  = 111
    TRANS     = 112

    alias ComplexDot = Proc(Int32, Complex*, Int32, Complex*, Int32, Complex*, Void)
    alias ComplexGemm = Proc(Int32, Int32, Int32, Int32, Int32, Int32, Complex*, Complex*, Int32, Complex*, Int32, Complex*, Complex*, Int32, Void)

    private def self.load_library : Tuple(Void*, String?)
      {% if (flag?(:linux) || flag?(:darwin) || flag?(:freebsd)) && !flag?(:static) %}
        setting = ENV["NARRAY_BLAS"]?
        return {Pointer(Void).null, nil} if setting == "0"

        candidates = if setting && !setting.empty?
                       [setting]
                     else
                       {% if flag?(:darwin) %}
                         ["libopenblas.dylib", "libblas.dylib",
                          "/System/Library/Frameworks/Accelerate.framework/Accelerate"]
                       {% else %}
                         ["libopenblas.so.0", "libopenblas.so", "libblas.so.3", "libcblas.so.3",
                          "libblas.so", "libcblas.so"]
                       {% end %}
                     end
        candidates.each do |name|
          handle = LibC.dlopen(name, LibC::RTLD_NOW | LibC::RTLD_LOCAL)
          next if handle.null?
          if lp64?(handle) && supported_functions?(handle)
            # Function pointers remain valid for the lifetime of the process.
            return {handle, name}
          end
          LibC.dlclose(handle)
        end
      {% end %}
      {Pointer(Void).null, nil}
    end

    {% if (flag?(:linux) || flag?(:darwin) || flag?(:freebsd)) && !flag?(:static) %}
      private def self.supported_functions?(handle : Void*) : Bool
        {"cblas_sdot", "cblas_ddot", "cblas_zdotu_sub", "cblas_sgemm", "cblas_dgemm", "cblas_zgemm"}.any? do |symbol|
          !LibC.dlsym(handle, symbol).null?
        end
      end

      private def self.lp64?(handle : Void*) : Bool
        entry = LibC.dlsym(handle, "openblas_get_config")
        return true if entry.null?
        config = Proc(LibC::Char*).new(entry, Pointer(Void).null).call
        !config.null? && !String.new(config).includes?("USE64BITINT")
      end
    {% end %}

    LIBRARY = load_library

    private def self.function(name : String, signature : F.class) : F? forall F
      {% if (flag?(:linux) || flag?(:darwin) || flag?(:freebsd)) && !flag?(:static) %}
        handle = LIBRARY[0]
        unless handle.null?
          address = LibC.dlsym(handle, name)
          return signature.new(address, Pointer(Void).null) unless address.null?
        end
      {% end %}
      nil
    end

    def self.library_name : String?
      LIBRARY[1]
    end

    {% for type, prefix in {Float32 => "s", Float64 => "d"} %}
      {{prefix.upcase.id}}DOT = function("cblas_{{prefix.id}}dot",
        Proc(Int32, {{type}}*, Int32, {{type}}*, Int32, {{type}}))
      {{prefix.upcase.id}}GEMM = function("cblas_{{prefix.id}}gemm",
        Proc(Int32, Int32, Int32, Int32, Int32, Int32, {{type}}, {{type}}*, Int32, {{type}}*, Int32, {{type}}, {{type}}*, Int32, Void))

      def self.dot(left : Slice({{type}}), right : Slice({{type}})) : {{type}}?
        {{prefix.upcase.id}}DOT.try &.call(left.size, left.to_unsafe, 1, right.to_unsafe, 1)
      end

      def self.gemm(type : {{type}}.class)
        {{prefix.upcase.id}}GEMM
      end
    {% end %}

    ZDOT  = function("cblas_zdotu_sub", ComplexDot)
    ZGEMM = function("cblas_zgemm", ComplexGemm)

    def self.dot(left : Slice(Complex), right : Slice(Complex)) : Complex?
      if kernel = ZDOT
        result = Complex.zero
        kernel.call(left.size, left.to_unsafe, 1, right.to_unsafe, 1, pointerof(result))
        result
      end
    end

    def self.gemm(type : Complex.class) : ComplexGemm?
      ZGEMM
    end

    def self.multiply(kernel, rows : Int32, columns : Int32, length : Int32,
                      left : U*, left_stride : Int32, left_transpose : Int32,
                      right : U*, right_stride : Int32, right_transpose : Int32,
                      output : U*) : Nil forall U
      {% if U == Complex %}
        one, zero = Complex.new(1), Complex.zero
        kernel.call(ROW_MAJOR, left_transpose, right_transpose, rows, columns, length,
          pointerof(one), left, left_stride, right, right_stride, pointerof(zero), output, columns)
      {% else %}
        kernel.call(ROW_MAJOR, left_transpose, right_transpose, rows, columns, length,
          U.new(1), left, left_stride, right, right_stride, U.zero, output, columns)
      {% end %}
    end
  end

  # The loaded CBLAS library name, or nil when no backend is available.
  def self.blas_library : String?
    BLAS.library_name
  end
end
