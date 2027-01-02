class NArray(T)
  module Metal
    class Tensor(U)
      private SCAN_WIDTH = 128

      def cumsum(*, axis : Int32? = nil, nan : Bool = false) : self
        scan(axis, product: false, nan: nan)
      end

      def cumprod(*, axis : Int32? = nil, nan : Bool = false) : self
        scan(axis, product: true, nan: nan)
      end

      def sort(*, axis : Int32? = nil) : self
        groups = ReductionLayout.new(@shape, axis, false)
        return self if empty?

        values = grouped_values(groups)
        restore_order(values.sorted_rows(groups.length), groups)
      end

      # Indices relative to each sort group. Equal values keep their order.
      def argsort(*, axis : Int32 = -1) : Tensor(Int32)
        groups = ReductionLayout.new(@shape, axis, false)
        return Metal.zeros(Int32, shape) if empty?

        values = grouped_values(groups)
        restore_order(values.order_indices(groups.length), groups)
      end

      # Flat indices into the original tensor, even when sorting along an axis.
      def sort_index(*, axis : Int32? = nil) : Tensor(Int32)
        return Metal.zeros(Int32, shape) if empty?
        return order_indices(size) if axis.nil?

        index = Layout.axis(axis, ndim)
        params = [@shape[index].to_u32, dense_strides[index].to_u32]
        Metal.launch("na_order_absolute_index", shape, Int32, params, argsort(axis: index))
      end

      def median(*, axis = nil, keepdims : Bool = false, nan : Bool = false) : self
        quantile(U, 0.5_f32, axis, keepdims, skip_nan: !nan, median: true)
      end

      def percentile(q : Number, *, axis = nil, keepdims : Bool = false, nan : Bool = false) : Tensor(Float32)
        raise ArgumentError.new("Percentile must be between 0 and 100") unless 0 <= q <= 100

        quantile(Float32, q.to_f32 / 100_f32, axis, keepdims, skip_nan: nan, median: false)
      end

      protected def scan_rows(rows : Int32, length : Int32, *, product : Bool, nan : Bool) : self
        blocks = ((length.to_i64 + SCAN_WIDTH - 1) // SCAN_WIDTH).to_i32
        params = [Metal.dtype(U), length.to_u32, blocks.to_u32, product ? 1_u32 : 0_u32, nan ? 1_u32 : 0_u32]
        partial = Metal.launch("na_scan_blocks", shape, U, params, self, groups: rows * blocks, width: SCAN_WIDTH.to_u32)
        return partial if blocks == 1

        totals = Metal.launch("na_scan_totals", [rows, blocks], U, params, partial)
        carry = totals.scan_rows(rows, blocks, product: product, nan: false)
        Metal.launch("na_scan_carry", shape, U, params, partial, carry)
      end

      protected def order_indices(length : Int32) : Tensor(Int32)
        indices = Metal.launch("na_order_indices", shape, Int32, [length.to_u32], self)
        width = 1_i64
        while width < length
          params = [Metal.dtype(U), length.to_u32, width.to_u32]
          indices = Metal.launch("na_merge_indices", shape, Int32, params, self, indices)
          width *= 2
        end
        indices
      end

      protected def sorted_rows(length : Int32) : self
        return self if length <= 1
        Metal.launch("na_order_values", shape, U, [Metal.dtype(U), length.to_u32], self, order_indices(length))
      end

      private def scan(axis : Int32?, *, product : Bool, nan : Bool) : self
        {% if U == Bool %}
          {{ raise "Cast boolean Metal tensors to integers before scanning" }}
        {% end %}
        groups = ReductionLayout.new(@shape, axis, false)
        return self if empty?

        scanned = grouped_values(groups).scan_rows(groups.rows, groups.length, product: product, nan: nan)
        result = restore_order(scanned, groups)
        {% if U == Float32 %}
          if nan
            # The CPU version preserves leading NaNs until the first value in
            # each group. Keep the same policy after scanning identities.
            seen = isnan.logical_not.cast_to(Int32).cumsum(axis: axis)
            result = Metal.where(seen.gt(0), result, self)
          end
        {% end %}
        result
      end

      private def quantile(type : V.class, fraction : Float32, axis, keepdims : Bool,
                           *, skip_nan : Bool, median : Bool) : Tensor(V) forall V
        groups = ReductionLayout.new(@shape, axis, keepdims)
        return Metal.zeros(V, groups.result) if groups.rows.zero?
        if groups.length.zero? && V != Float32
          raise Enumerable::EmptyError.new
        end

        sorted = grouped_values(groups).sorted_rows(groups.length)
        params = [Metal.dtype(U), groups.length.to_u32, skip_nan ? 1_u32 : 0_u32,
                  median ? 1_u32 : 0_u32, fraction.unsafe_as(UInt32)]
        Metal.launch("na_quantile", groups.result, V, params, sorted)
      end

      private def restore_order(values : Tensor(V), groups : ReductionLayout) : Tensor(V) forall V
        return values if groups.order == (0...ndim).to_a

        inverse = ::Array(Int32).new(ndim, 0)
        groups.order.each_with_index { |axis, i| inverse[axis] = i }
        values.transpose(inverse)
      end
    end
  end
end
