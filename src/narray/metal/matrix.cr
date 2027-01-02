class NArray(T)
  module Metal
    def self.matmul(a : Tensor(U), b : Tensor(U)) : Tensor(U) forall U
      a.matmul(b)
    end

    def self.dot(a : Tensor(U), b : Tensor(U)) : Tensor(U) forall U
      a.dot(b)
    end

    class Tensor(U)
      def diagonal(offset : Int32 = 0, axis : Tuple(Int32, Int32) | ::Array(Int32) = {-2, -1}) : self
        raise ArgumentError.new("Expected two diagonal axes") unless axis.size == 2
        a, b = Layout.axis(axis[0], ndim), Layout.axis(axis[1], ndim)
        raise ArgumentError.new("Diagonal axes must be distinct") if a == b
        row, col, length = Layout.diagonal(@shape[a], @shape[b], offset)
        axes = (0...ndim).reject { |dim| dim == a || dim == b }
        output = axes.map { |dim| @shape[dim] } + [length]
        strides = dense_strides
        step = length > 1 ? strides[a] + strides[b] : 0
        remap(output, axes.map { |dim| strides[dim] } + [step], row * strides[a] + col * strides[b])
      end

      def diag(k : Int32 = 0) : self
        length = @shape.last? || raise ArgumentError.new("diag requires rank one or higher")
        width = (length.to_i64 + k.to_i64.abs).to_i32
        params = [Metal.dtype(U), width.to_u32, length.to_u32, k.to_u32!]
        Metal.launch("na_diagonal_matrix", @shape[...-1] + [width, width], U, params, self)
      end

      def trace(offset : Int32 = 0, axis : Tuple(Int32, Int32) | ::Array(Int32) = {-2, -1}, *, nan : Bool = false)
        diagonal(offset, axis).sum(axis: -1, nan: nan)
      end

      def tril(k : Int32 = 0) : self
        triangle(k, upper: false)
      end

      def triu(k : Int32 = 0) : self
        triangle(k, upper: true)
      end

      def outer(other : Tensor(U), *, axis : Int32? = nil) : self
        if axis
          relative = Layout.axis(axis, ndim) - {ndim, other.ndim}.max
          if relative < -{ndim, other.ndim}.min
            raise ArgumentError.new("Outer-product axis has no corresponding dimension")
          end
          expand_dims(relative + ndim + 1) * other.expand_dims(relative + other.ndim)
        elsif other.ndim == 0
          self * other
        else
          expand_dims(-1) * other.expand_dims(-2)
        end
      end

      def kron(other : Tensor(U)) : self
        rank = {ndim, other.ndim}.max
        left = ::Array(Int32).new(rank - ndim, 1).concat(@shape)
        right = ::Array(Int32).new(rank - other.ndim, 1).concat(other.dimensions)
        a = left.flat_map { |length| [length, 1] }
        b = right.flat_map { |length| [1, length] }
        dimensions = left.map_with_index { |length, dim| Layout.size([length, right[dim]]) }
        (reshape(a) * other.reshape(b)).reshape(dimensions)
      end

      # Covariance of rows (variables), with observations in the last axis.
      def cov(other : Tensor? = nil, *, ddof : Int32 = 1,
              fweights : Tensor? = nil, aweights : Tensor? = nil) : Tensor(Float32)
        raise ArgumentError.new("ddof must be nonnegative") if ddof < 0
        a = covariance_matrix
        input = other ? a.concatenate(other.covariance_matrix) : a
        length = input.dimensions[1]
        frequency = fweights.try { |values| covariance_weights(values, length) }
        analytic = aweights.try { |values| covariance_weights(values, length) }
        weights = frequency && analytic ? frequency * analytic : frequency || analytic

        if weights
          total = weights.sum
          valid = total.gt(0) & total.isfinite & weights_valid(frequency, analytic)
          weighted = input * weights
          centered = input - weighted.sum(axis: 1, keepdims: true) / total
          adjustment = analytic ? (weights * analytic).sum / total : Metal.scalar(1_f32)
          denominator = (total - adjustment * ddof).maximum(0)
          result = centered.matmul((centered * weights).transpose) / denominator
          return Metal.launch("na_check_weights", result.shape, Float32, [0_u32], result, valid, checked: true)
        end
        centered = input - input.mean(axis: 1, keepdims: true)
        centered.matmul(centered.transpose) / {length - ddof, 0}.max
      end

      protected def covariance_matrix : Tensor(Float32)
        raise ArgumentError.new("Covariance requires one or two dimensions") unless 1 <= ndim <= 2
        values = cast_to(Float32)
        ndim == 1 ? values.reshape(1, size) : values
      end

      private def covariance_weights(values : Tensor, length : Int32) : Tensor(Float32)
        unless values.dimensions == [length]
          raise ArgumentError.new("Covariance needs one weight per observation")
        end
        values.cast_to(Float32)
      end

      private def weights_valid(frequency : Tensor(Float32)?, analytic : Tensor(Float32)?) : Tensor(Bool)
        clean = if frequency
                  (frequency.isfinite & frequency.ge(0) & frequency.eq(frequency.floor)).all?
                else
                  Metal.scalar(true)
                end
        analytic ? clean & (analytic.isfinite & analytic.ge(0)).all? : clean
      end

      private def triangle(k : Int32, *, upper : Bool) : self
        raise ArgumentError.new("Expected at least two dimensions") if ndim < 2
        params = [Metal.dtype(U), @shape[-2].to_u32, @shape[-1].to_u32, k.to_u32!, upper ? 1_u32 : 0_u32]
        Metal.launch("na_triangle", shape, U, params, self)
      end

      private def integer_matmul(other : Tensor(U), result : ::Array(Int32), rows : Int32, length : Int32,
                                 columns : Int32, batches : Int32, left : ::Array(Int32)?, right : ::Array(Int32)?) : self
        tile_size = 16
        a_tiles = ((rows.to_i64 + tile_size - 1) // tile_size).to_i32
        b_tiles = ((columns.to_i64 + tile_size - 1) // tile_size).to_i32
        params = [Metal.dtype(U), rows.to_u32, length.to_u32, columns.to_u32, batches.to_u32, left ? 1_u32 : 0_u32]
        if left && right
          params.concat(left.map(&.to_u32)).concat(right.map(&.to_u32))
        end
        Metal.launch("na_matmul_integer", result, U, params, self, other,
          groups: batches * a_tiles * b_tiles, width: (tile_size * tile_size).to_u32)
      end
    end
  end
end
