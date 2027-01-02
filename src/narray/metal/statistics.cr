class NArray(T)
  module Metal
    # These values match ReduceMode in the Metal reduction kernels.
    private enum Reduction
      Sum
      Product
      Minimum
      Maximum
      ArgMin
      ArgMax
      Mean
      Rms
      CountTrue
      Kahan
    end

    private struct ReductionLayout
      getter inner : ::Array(Int32)
      getter outer : ::Array(Int32)
      getter order : ::Array(Int32)
      getter result : ::Array(Int32)
      getter length : Int32
      getter rows : Int32

      def initialize(shape : ::Array(Int32), axis, keepdims : Bool)
        axes = case axis
               when Nil   then (0...shape.size).to_a
               when Int32 then [axis]
               else            axis.to_a
               end
        axes = axes.map { |dim| Layout.axis(dim, shape.size) }.uniq!.sort!
        outer_axes = (0...shape.size).reject { |dim| axes.includes?(dim) }
        @order = outer_axes + axes
        @outer = outer_axes.map { |dim| shape[dim] }
        @inner = axes.map { |dim| shape[dim] }
        @rows = Layout.size(@outer)
        @length = @rows.zero? ? 0 : Layout.size(@inner)
        @result = keepdims ? shape.map_with_index { |length, dim| axes.includes?(dim) ? 1 : length } : @outer
      end
    end

    class Tensor(U)
      private REDUCTION_WIDTH = 128_u32
      private REDUCTION_TILE  =    1024

      # Returns the sum in Metal storage. The full reduction has rank zero.
      def sum(*, axis = nil, keepdims : Bool = false, nan : Bool = false)
        {% if U == Bool %}
          count_true(axis: axis, keepdims: keepdims)
        {% elsif U <= Int::Signed %}
          reduce(Reduction::Sum, Int64, Int64, axis, keepdims, nan)
        {% elsif U <= Int::Unsigned %}
          reduce(Reduction::Sum, UInt64, UInt64, axis, keepdims, nan)
        {% else %}
          reduce(Reduction::Sum, U, U, axis, keepdims, nan)
        {% end %}
      end

      def prod(*, axis = nil, keepdims : Bool = false, nan : Bool = false)
        {% if U <= Int::Signed %}
          reduce(Reduction::Product, Int64, Int64, axis, keepdims, nan)
        {% elsif U <= Int::Unsigned %}
          reduce(Reduction::Product, UInt64, UInt64, axis, keepdims, nan)
        {% elsif U == Float32 %}
          reduce(Reduction::Product, U, U, axis, keepdims, nan)
        {% else %}
          {{ raise "Use all? for the logical product of a Metal mask" }}
        {% end %}
      end

      def mean(*, axis = nil, keepdims : Bool = false, nan : Bool = false) : Tensor(Float32)
        reduce(Reduction::Mean, Float32, Float32, axis, keepdims, nan)
      end

      def rms(*, axis = nil, keepdims : Bool = false, nan : Bool = false) : Tensor(Float32)
        reduce(Reduction::Rms, Float32, Float32, axis, keepdims, nan)
      end

      def kahan_sum(*, axis = nil, keepdims : Bool = false, nan : Bool = false)
        {% if U == Float32 %}
          reduce(Reduction::Kahan, Float32, Float32, axis, keepdims, nan)
        {% else %}
          sum(axis: axis, keepdims: keepdims, nan: nan)
        {% end %}
      end

      {% for name, mode in {min: :Minimum, max: :Maximum, argmin: :ArgMin, argmax: :ArgMax} %}
        def {{ name.id }}(*, axis = nil, keepdims : Bool = false, nan : Bool = false)
          result_type = {{ name == :argmin || name == :argmax ? "Int32".id : "U".id }}
          accumulator = \{% if U <= Int::Signed %} Int64 \{% elsif U <= Int::Unsigned || U == Bool %} UInt64 \{% else %} U \{% end %}
          reduce(Reduction::{{ mode.id }}, result_type, accumulator, axis, keepdims, nan, reject_empty: true)
        end
      {% end %}

      def minmax(*, axis = nil, keepdims : Bool = false, nan : Bool = false) : Tuple(self, self)
        {min(axis: axis, keepdims: keepdims, nan: nan), max(axis: axis, keepdims: keepdims, nan: nan)}
      end

      def ptp(*, axis = nil, keepdims : Bool = false, nan : Bool = false) : self
        low, high = minmax(axis: axis, keepdims: keepdims, nan: nan)
        high - low
      end

      {% for name, index in {min_index: :argmin, max_index: :argmax} %}
        def {{ name.id }}(*, axis = nil, keepdims : Bool = false, nan : Bool = false) : Tensor(Int32)
          reduced = {{ index.id }}(axis: axis, keepdims: keepdims, nan: nan)
          return reduced if axis.nil? || reduced.empty?

          groups = ReductionLayout.new(@shape, axis, keepdims)
          strides = dense_strides
          params = [groups.outer.size.to_u32, groups.inner.size.to_u32]
          params.concat(groups.outer.map(&.to_u32)).concat(groups.inner.map(&.to_u32))
          params.concat(groups.order.map { |dim| strides[dim].to_u32 })
          Metal.launch("na_flat_extremum_index", groups.result, Int32, params, reduced)
        end
      {% end %}

      def var(*, axis = nil, keepdims : Bool = false, ddof : Int32 = 1, nan : Bool = false) : Tensor(Float32)
        raise ArgumentError.new("ddof must be nonnegative") if ddof < 0
        groups = ReductionLayout.new(@shape, axis, keepdims)
        values = cast_to(Float32)
        centered = values - mean(axis: axis, keepdims: true, nan: nan)
        squares = centered.square.sum(axis: axis, keepdims: keepdims, nan: nan)
        if nan
          count = values.isnan.logical_not.count_true(axis: axis, keepdims: keepdims)
          valid = count.gt(ddof)
          denominator = (count - ddof).cast_to(Float32)
          Metal.where(valid, squares / denominator, Metal.scalar(Float32::NAN))
        elsif groups.length <= ddof
          Metal.scalar(Float32::NAN).broadcast_to(groups.result)
        else
          squares / (groups.length - ddof)
        end
      end

      def stddev(*, axis = nil, keepdims : Bool = false, ddof : Int32 = 1, nan : Bool = false) : Tensor(Float32)
        var(axis: axis, keepdims: keepdims, ddof: ddof, nan: nan).sqrt
      end

      def std(*, axis = nil, keepdims : Bool = false, nan : Bool = false) : Tensor(Float32)
        stddev(axis: axis, keepdims: keepdims, ddof: 0, nan: nan)
      end

      def count_true(*, axis = nil, keepdims : Bool = false) : Tensor(Int32)
        {% unless U == Bool %}
          {{ raise "Counting true values requires a Metal mask" }}
        {% end %}
        reduce(Reduction::CountTrue, Int32, UInt64, axis, keepdims, false)
      end

      def count_false(*, axis = nil, keepdims : Bool = false) : Tensor(Int32)
        (~self).count_true(axis: axis, keepdims: keepdims)
      end

      def any?(*, axis = nil, keepdims : Bool = false) : Tensor(Bool)
        count_true(axis: axis, keepdims: keepdims).gt(0)
      end

      def none?(*, axis = nil, keepdims : Bool = false) : Tensor(Bool)
        count_true(axis: axis, keepdims: keepdims).eq(0)
      end

      def all?(*, axis = nil, keepdims : Bool = false) : Tensor(Bool)
        groups = ReductionLayout.new(@shape, axis, keepdims)
        return Metal.zeros(Bool, groups.result) if groups.length.zero?
        count_true(axis: axis, keepdims: keepdims).eq(groups.length)
      end

      def mulsum(other : Tensor(U), *, axis = nil, keepdims : Bool = false, nan : Bool = false)
        (self * other).sum(axis: axis, keepdims: keepdims, nan: nan)
      end

      def inner(other : Tensor(U), *, axis : Int32 = -1)
        mulsum(other, axis: axis)
      end

      private def reduce(mode : Reduction, result_type : V.class, accumulator : W.class, axis,
                         keepdims : Bool, nan : Bool, *, reject_empty : Bool = false) : Tensor(V) forall V, W
        groups = ReductionLayout.new(@shape, axis, keepdims)
        return Metal.zeros(V, groups.result) if groups.rows.zero?
        raise Enumerable::EmptyError.new if reject_empty && groups.length.zero?

        input = grouped_values(groups)
        parts = {1_i64, (groups.length.to_i64 + REDUCTION_TILE - 1) // REDUCTION_TILE}.max.to_i32
        params = [mode.value.to_u32, Metal.dtype(U), Metal.dtype(V), groups.length.to_u32,
                  parts.to_u32, nan ? 1_u32 : 0_u32, Metal.dtype(W)]

        if parts == 1
          Metal.launch("na_reduce", groups.result, V, params, input, groups: groups.rows, width: REDUCTION_WIDTH)
        else
          partial = Metal.launch("na_reduce", [groups.rows, parts, 4], UInt32, params, input,
            groups: groups.rows * parts, width: REDUCTION_WIDTH)
          Metal.launch("na_reduce_finish", groups.result, V, params, partial,
            groups: groups.rows, width: REDUCTION_WIDTH)
        end
      end

      private def grouped_values(groups : ReductionLayout) : self
        groups.order == (0...ndim).to_a ? self : transpose(groups.order)
      end
    end
  end
end
