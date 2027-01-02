class NArray(T)
  module Metal
    class Tensor(U)
      private FACTOR_WIDTH = 128_u32

      # Computes a zero-dimensional determinant using pivoted LU in MPS.
      def det : Tensor(Float32)
        order = square_order
        return Metal.scalar(1_f32) if order.zero?

        factors, finite = lu_factors(order)
        Metal.launch("na_determinant", ([] of Int32), Float32, [order.to_u32], factors, finite, checked: true)
      end

      def determinant : Tensor(Float32)
        det
      end

      # Solves A · X = rhs with a vector or a matrix of right-hand sides.
      # An invalid factorization raises when the result is read back.
      def solve(rhs : Tensor(V)) : Tensor(Float32) forall V
        order = square_order
        dimensions = rhs.dimensions
        unless 1 <= rhs.ndim <= 2 && dimensions[0] == order
          raise ArgumentError.new("A Metal solve needs one right-hand-side row per matrix row")
        end
        return rhs.cast_to(Float32) if rhs.empty?

        columns = rhs.ndim == 1 ? 1 : dimensions[1]
        factors, finite = lu_factors(order)
        Metal.launch("na_solve", rhs.shape, Float32, [order.to_u32, columns.to_u32],
          factors, rhs.cast_to(Float32), finite, groups: columns, checked: true)
      end

      def inv : Tensor(Float32)
        order = square_order
        solve(Metal.eye(Float32, order))
      end

      def inverse : Tensor(Float32)
        inv
      end

      # Real eigenvalues in descending order and eigenvectors as columns.
      # Higher than order two, the input must be symmetric.
      def eig : Tuple(Tensor(Float32), Tensor(Float32))
        order = square_order
        if order <= 1
          return {cast_to(Float32).flatten, Metal.eye(Float32, order)}
        end
        cells = size
        total = (order.to_i64 + 2_i64 * cells).to_i32
        packed = Metal.launch("na_eigen", [total], Float32, [order.to_u32], cast_to(Float32),
          groups: 1, width: FACTOR_WIDTH, checked: true)
        values = packed[0...order]
        vectors = packed[order...(order + cells)].reshape(order, order)
        order_indices = values.argsort.reverse
        {values.take(order_indices), vectors.take(order_indices, axis: 1)}
      end

      def eigen : Tuple(Tensor(Float32), Tensor(Float32))
        eig
      end

      # Computes the reduced SVD with a one-sided Jacobi factorization.
      def svd : Tuple(Tensor(Float32), Tensor(Float32), Tensor(Float32))
        raise ArgumentError.new("SVD requires a two-dimensional tensor") unless ndim == 2
        rows, columns = @shape
        count, height = {rows, columns}.min, {rows, columns}.max
        if count.zero?
          return {Metal.zeros(Float32, [rows, 0]), Metal.zeros(Float32, [0]), Metal.zeros(Float32, [0, columns])}
        end
        transposed = rows >= columns ? cast_to(Float32).transpose : cast_to(Float32)
        left_end = count + size
        total = (left_end.to_i64 + count.to_i64 * count).to_i32
        packed = Metal.launch("na_svd", [total], Float32, [count.to_u32, height.to_u32], transposed,
          groups: 1, width: FACTOR_WIDTH, checked: true)
        values = packed[0...count]
        order = values.argsort.reverse
        left = packed[count...left_end].reshape(count, height).take(order, axis: 0)
        right = packed[left_end...total].reshape(count, count).take(order, axis: 0)
        singular_values = values.take(order)
        rows >= columns ? {left.transpose, singular_values, right} : {right.transpose, singular_values, left}
      end

      private def square_order : Int32
        unless ndim == 2 && @shape[0] == @shape[1]
          raise ArgumentError.new("Expected a square Metal matrix")
        end
        @shape[0]
      end

      private def lu_factors(order : Int32) : Tuple(Tensor(Float32), Tensor(Bool))
        values = cast_to(Float32)
        valid = values.isfinite
        safe = Metal.where(valid, values, Metal.scalar(0_f32))
        length = (size.to_i64 + order + 1).to_i32
        Metal.allocation_size(length, Float32)
        handle = safe.with_handle { |input| LibMetal.narray_metal_lu(input, order.to_u32) }
        {Tensor(Float32).new(Storage.new(handle), [length]), valid.all?}
      end
    end

    {% for name in [:det, :determinant, :inv, :inverse, :eig, :eigen, :svd] %}
      def self.{{ name.id }}(a : Tensor)
        a.{{ name.id }}
      end
    {% end %}

    def self.solve(a : Tensor, rhs : Tensor) : Tensor(Float32)
      a.solve(rhs)
    end
  end
end
