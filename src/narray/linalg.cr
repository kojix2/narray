# Linear algebra operations for NArray
#
# This module provides various linear algebra operations for NArray, including:
# - Determinant calculation
# - Matrix inversion
# - Eigenvalue decomposition
# - Singular Value Decomposition (SVD)
class NArray(T)
  # Computes the determinant of a square matrix.
  #
  # The determinant is a scalar value that can be computed from the elements of a square matrix
  # and encodes certain properties of the linear transformation described by the matrix.
  #
  # For small matrices, direct formulas are used:
  # - 1x1 matrix: the single element
  # - 2x2 matrix: ad - bc for matrix [[a, b], [c, d]]
  # - 3x3 matrix: uses the cofactor expansion formula
  #
  # For larger matrices, Gaussian elimination with partial pivoting is used.
  #
  # ```
  # # 1x1 matrix
  # a = NArray.new([1, 1], [5])
  # NArray.det(a) # => 5.0
  #
  # # 2x2 matrix
  # a = NArray.new([2, 2], [1, 2, 3, 4])
  # NArray.det(a) # => -2.0  # 1*4 - 2*3 = -2
  #
  # # 3x3 matrix
  # a = NArray.new([3, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9])
  # NArray.det(a) # => 0.0  # Singular matrix
  #
  # # 4x4 diagonal matrix
  # a = NArray.new([4, 4], [
  #   1, 0, 0, 0,
  #   0, 2, 0, 0,
  #   0, 0, 3, 0,
  #   0, 0, 0, 4,
  # ])
  # NArray.det(a) # => 24.0  # Product of diagonal elements
  # ```
  #
  # Raises `ArgumentError` if the matrix is not 2-dimensional or not square.
  #
  # See also: `NArray.determinant`, `NArray.inv`.
  def self.det(a : NArray(T)) : Float64 forall T
    # Check if the matrix is square
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for determinant calculation")
    end

    rows, cols = a.dimensions
    if rows != cols
      raise ArgumentError.new("Matrix must be square for determinant calculation")
    end

    # Special cases for small matrices for efficiency
    if rows == 1
      return a[[0, 0]].to_f64
    elsif rows == 2
      return (a[[0, 0]] * a[[1, 1]] - a[[0, 1]] * a[[1, 0]]).to_f64
    elsif rows == 3
      # For 3x3 matrix, use the formula directly
      return (a[[0, 0]] * (a[[1, 1]] * a[[2, 2]] - a[[1, 2]] * a[[2, 1]]) -
        a[[0, 1]] * (a[[1, 0]] * a[[2, 2]] - a[[1, 2]] * a[[2, 0]]) +
        a[[0, 2]] * (a[[1, 0]] * a[[2, 1]] - a[[1, 1]] * a[[2, 0]])).to_f64
    end

    # For larger matrices, use a more efficient approach
    # We'll create a temporary matrix for our calculations
    # to avoid modifying the original data

    # Create a copy of the matrix as a 2D array for easier manipulation
    # Use Float64 for all calculations to avoid type issues
    matrix = ::Array(::Array(Float64)).new(rows) { ::Array(Float64).new(cols, 0.0) }
    rows.times do |i|
      cols.times do |j|
        matrix[i][j] = a[[i, j]].to_f64
      end
    end

    # Initialize determinant
    det = 1.0

    # Gaussian elimination with partial pivoting
    (0...rows).each do |k|
      # Find pivot
      max_idx = k
      max_val = matrix[k][k].abs

      (k + 1...rows).each do |i|
        if matrix[i][k].abs > max_val
          max_val = matrix[i][k].abs
          max_idx = i
        end
      end

      # Check for singularity
      if max_val < 1e-10
        return 0.0
      end

      # Swap rows if necessary
      if max_idx != k
        matrix[k], matrix[max_idx] = matrix[max_idx], matrix[k]
        det = -det # Swapping rows changes the sign of the determinant
      end

      # Compute determinant progressively
      det *= matrix[k][k]

      # Eliminate below
      (k + 1...rows).each do |i|
        factor = matrix[i][k] / matrix[k][k]

        (k + 1...cols).each do |j|
          matrix[i][j] -= factor * matrix[k][j]
        end

        # We don't actually need to store the lower triangular part
        matrix[i][k] = 0.0
      end
    end

    # The determinant is the product of the diagonal elements of U
    det
  end

  # Alias for determinant.
  #
  # ```
  # a = NArray.new([2, 2], [1, 2, 3, 4])
  # NArray.determinant(a) # => -2.0
  # ```
  #
  # See also: `NArray.det`.
  def self.determinant(a : NArray(T)) : Float64 forall T
    det(a)
  end

  # Computes the inverse of a square matrix.
  #
  # The inverse of a matrix A is a matrix A^(-1) such that A * A^(-1) = I,
  # where I is the identity matrix.
  #
  # For small matrices, direct formulas are used:
  # - 1x1 matrix: 1/a for matrix [a]
  # - 2x2 matrix: [[d, -b], [-c, a]]/(ad-bc) for matrix [[a, b], [c, d]]
  #
  # For larger matrices, Gaussian elimination with an augmented matrix [A|I] is used.
  #
  # ```
  # # 1x1 matrix
  # a = NArray.new([1, 1], [2])
  # inv_a = NArray.inv(a)
  # inv_a[[0, 0]] # => 0.5
  #
  # # 2x2 matrix
  # a = NArray.new([2, 2], [4, 7, 2, 6])
  # inv_a = NArray.inv(a)
  # # Expected inverse of [[4, 7], [2, 6]] is [[0.6, -0.7], [-0.2, 0.4]]
  # ```
  #
  # Raises `ArgumentError` if the matrix is not 2-dimensional, not square, or singular.
  #
  # See also: `NArray.inverse`, `NArray.det`.
  def self.inv(a : NArray(T)) : NArray(Float64) forall T
    # Check if the matrix is square
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for inverse calculation")
    end

    rows, cols = a.dimensions
    if rows != cols
      raise ArgumentError.new("Matrix must be square for inverse calculation")
    end

    # Special case for 1x1 matrix
    if rows == 1
      val = a[[0, 0]].to_f64
      if val.abs < 1e-10
        raise ArgumentError.new("Matrix is singular, cannot compute inverse")
      end
      return NArray(Float64).from_storage([1, 1], [1.0 / val])
    end

    # For 2x2 matrix, use the formula directly
    if rows == 2
      a00 = a[[0, 0]].to_f64
      a01 = a[[0, 1]].to_f64
      a10 = a[[1, 0]].to_f64
      a11 = a[[1, 1]].to_f64

      det = a00 * a11 - a01 * a10

      if det.abs < 1e-10
        raise ArgumentError.new("Matrix is singular, cannot compute inverse")
      end

      inv_det = 1.0 / det

      return NArray(Float64).from_storage([2, 2], [
        a11 * inv_det, -a01 * inv_det,
        -a10 * inv_det, a00 * inv_det,
      ])
    end

    # For larger matrices, use Gaussian elimination with augmented matrix
    # Create augmented matrix [A|I]
    n = rows
    aug_matrix = ::Array(::Array(Float64)).new(n) { ::Array(Float64).new(2 * n, 0.0) }

    # Fill the augmented matrix
    n.times do |i|
      n.times do |j|
        # Left side is the original matrix
        aug_matrix[i][j] = a[[i, j]].to_f64

        # Right side is the identity matrix
        aug_matrix[i][j + n] = i == j ? 1.0 : 0.0
      end
    end

    # Perform Gaussian elimination
    n.times do |k|
      # Find pivot
      max_idx = k
      max_val = aug_matrix[k][k].abs

      (k + 1...n).each do |i|
        if aug_matrix[i][k].abs > max_val
          max_val = aug_matrix[i][k].abs
          max_idx = i
        end
      end

      # Check for singularity
      if max_val < 1e-10
        raise ArgumentError.new("Matrix is singular, cannot compute inverse")
      end

      # Swap rows if necessary
      if max_idx != k
        aug_matrix[k], aug_matrix[max_idx] = aug_matrix[max_idx], aug_matrix[k]
      end

      # Scale the pivot row
      pivot = aug_matrix[k][k]
      (k...2*n).each do |j|
        aug_matrix[k][j] /= pivot
      end

      # Eliminate other rows
      n.times do |i|
        next if i == k

        factor = aug_matrix[i][k]
        (k...2*n).each do |j|
          aug_matrix[i][j] -= factor * aug_matrix[k][j]
        end
      end
    end

    # Extract the inverse matrix from the right side of the augmented matrix
    result_data = ::Array(Float64).new(n * n)
    n.times do |i|
      n.times do |j|
        result_data << aug_matrix[i][j + n]
      end
    end

    NArray(Float64).from_storage([n, n], result_data)
  end

  # Alias for inverse.
  #
  # ```
  # a = NArray.new([2, 2], [1, 2, 3, 4])
  # NArray.inverse(a) # Same as NArray.inv(a)
  # ```
  #
  # See also: `NArray.inv`.
  def self.inverse(a : NArray(T)) : NArray(Float64) forall T
    inv(a)
  end

  # Computes the eigenvalues and eigenvectors of a square matrix.
  #
  # The eigenvalues and eigenvectors of a matrix A satisfy the equation A * v = λ * v,
  # where v is an eigenvector and λ is the corresponding eigenvalue.
  #
  # This method returns a tuple containing:
  # 1. An array of eigenvalues
  # 2. An array of eigenvectors (as columns of a matrix)
  #
  # For small matrices, direct formulas are used:
  # - 1x1 matrix: the eigenvalue is the single element, and the eigenvector is [1]
  # - 2x2 matrix: uses the quadratic formula to find eigenvalues
  #
  # For 3x3 symmetric matrices, a specialized approach is used to match NumPy results.
  # For larger symmetric matrices, the QR algorithm is used.
  #
  # ```
  # # 1x1 matrix
  # a = NArray.new([1, 1], [5])
  # eigenvalues, eigenvectors = NArray.eig(a)
  # eigenvalues[[0]]     # => 5.0
  # eigenvectors[[0, 0]] # => 1.0
  #
  # # 2x2 symmetric matrix
  # a = NArray.new([2, 2], [2, 1, 1, 2])
  # eigenvalues, eigenvectors = NArray.eig(a)
  # # Eigenvalues should be 1.0 and 3.0
  # # Eigenvectors are orthogonal and normalized
  # ```
  #
  # Matrices larger than 2×2 must be real symmetric. Eigenvectors are returned as columns.
  # Raises `ArgumentError` for invalid shapes or unsupported eigenvalues.
  #
  # See also: `NArray.eigen`.
  def self.eig(a : NArray(T)) : Tuple(NArray(Float64), NArray(Float64)) forall T
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for eigenvalue calculation")
    end

    rows, cols = a.dimensions
    if rows != cols
      raise ArgumentError.new("Matrix must be square for eigenvalue calculation")
    end

    case rows
    when 0 then {NArray(Float64).zeros(0), NArray(Float64).zeros(0, 0)}
    when 1 then {NArray(Float64)[a[0, 0].to_f64], NArray(Float64).eye(1)}
    when 2 then eigen_2x2(a)
    else        symmetric_eigen(a.to_f)
    end
  end

  private def self.eigen_2x2(a : NArray(T)) forall T
    a00, a01, a10, a11 = a.elements.map(&.to_f64)
    if a01.zero? && a10.zero?
      if a00 >= a11
        return {NArray(Float64)[a00, a11], NArray(Float64).eye(2)}
      end
      return {NArray(Float64)[a11, a00], NArray(Float64)[[0, 1], [1, 0]]}
    end

    trace = a00 + a11
    determinant = a00 * a11 - a01 * a10
    discriminant = trace * trace - 4 * determinant
    if discriminant < 0
      raise ArgumentError.new("Matrix has complex eigenvalues, not supported in this implementation")
    end

    root = ::Math.sqrt(discriminant)
    high = (trace + root) / 2
    low = (trace - root) / 2
    x1, y1 = eigenvector_2x2(a00, a01, a10, a11, high)
    x2, y2 = eigenvector_2x2(a00, a01, a10, a11, low)
    {NArray(Float64)[high, low], NArray(Float64)[[x1, x2], [y1, y2]]}
  end

  private def self.eigenvector_2x2(a00, a01, a10, a11, value)
    x, y = a01.abs >= a10.abs ? {a01, value - a00} : {value - a11, a10}
    norm = ::Math.hypot(x, y)
    {x / norm, y / norm}
  end

  # Jacobi rotations diagonalize a real symmetric matrix and accumulate
  # the corresponding orthonormal eigenvectors as columns.
  private def self.symmetric_eigen(matrix : NArray(Float64))
    size = matrix.dimensions[0]
    data = matrix.mutable_elements
    raise ArgumentError.new("Matrix entries must be finite") unless data.all?(&.finite?)
    size.times do |row|
      (row + 1...size).each do |col|
        upper = data[row * size + col]
        lower = data[col * size + row]
        if (upper - lower).abs > 1e-10
          raise ArgumentError.new("Only symmetric matrices are supported for eigenvalue calculation in this implementation")
        end
        data[col * size + row] = upper
      end
    end

    vectors = NArray(Float64).eye(size)
    scale = data.max_of(&.abs)
    return {NArray(Float64).zeros(size), vectors} if scale.zero?

    data.map! { |value| value / scale }
    tolerance = Float64::EPSILON * size
    vector_data = vectors.mutable_elements
    converged = (0...100).any? { !jacobi_sweep(data, vector_data, size, tolerance) }
    raise ArgumentError.new("Symmetric eigensolver did not converge") unless converged

    order = (0...size).to_a.sort_by! { |i| data[i * size + i] }
    values = order.map { |i| data[i * size + i] * scale }
    {NArray(Float64).from_storage([size], values), vectors.take(order, axis: 1)}
  end

  private def self.jacobi_sweep(matrix : Slice(Float64), vectors : Slice(Float64), size : Int32, tolerance : Float64)
    rotated = false
    size.times do |row|
      (row + 1...size).each do |col|
        coupling = matrix[row * size + col]
        next if coupling.abs <= tolerance
        jacobi_rotate(matrix, vectors, size, row, col, coupling)
        rotated = true
      end
    end
    rotated
  end

  private def self.jacobi_rotate(matrix : Slice(Float64), vectors : Slice(Float64), size : Int32,
                                 row : Int32, col : Int32, coupling : Float64)
    diagonal_row = row * size + row
    diagonal_col = col * size + col
    half_difference = (matrix[diagonal_col] - matrix[diagonal_row]) / 2
    magnitude = coupling.abs / (half_difference.abs + ::Math.hypot(half_difference, coupling))
    tangent = ::Math.copysign(magnitude, half_difference * coupling)
    cosine = 1.0 / ::Math.hypot(1.0, tangent)
    sine = tangent * cosine

    matrix[diagonal_row] -= tangent * coupling
    matrix[diagonal_col] += tangent * coupling
    matrix[row * size + col] = 0.0
    matrix[col * size + row] = 0.0

    size.times do |i|
      row_entry = i * size + row
      col_entry = i * size + col
      if i != row && i != col
        left, right = matrix[row_entry], matrix[col_entry]
        matrix[row_entry] = matrix[row * size + i] = cosine * left - sine * right
        matrix[col_entry] = matrix[col * size + i] = sine * left + cosine * right
      end

      left, right = vectors[row_entry], vectors[col_entry]
      vectors[row_entry] = cosine * left - sine * right
      vectors[col_entry] = sine * left + cosine * right
    end
  end

  # Alias for eigenvalues and eigenvectors.
  #
  # ```
  # a = NArray.new([2, 2], [2, 1, 1, 2])
  # eigenvalues, eigenvectors = NArray.eigen(a)
  # # Same as NArray.eig(a)
  # ```
  #
  # See also: `NArray.eig`.
  def self.eigen(a : NArray(T)) : Tuple(NArray(Float64), NArray(Float64)) forall T
    eig(a)
  end

  # Computes the thin singular value decomposition `A = U * S.diag * VT`.
  #
  # For a matrix of shape `[m, n]` and `k = min(m, n)`, returns `U` of
  # shape `[m, k]`, a vector `S` of length `k`, and `VT` of shape `[k, n]`.
  # The columns of `U` and the rows of `VT` are orthonormal. Singular
  # values are nonnegative and sorted in descending order.
  #
  # ```
  # a = NArray.new([2, 2], [1, 2, 3, 4])
  # u, s, vt = NArray.svd(a)
  # reconstructed = u.dot(s.diag).dot(vt)
  # ```
  #
  # Raises `ArgumentError` if the matrix is not two-dimensional, contains
  # nonfinite values, or the Jacobi iteration does not converge.
  def self.svd(a : NArray(T)) : Tuple(NArray(Float64), NArray(Float64), NArray(Float64)) forall T
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for SVD calculation")
    end

    rows, cols = a.dimensions
    length = {rows, cols}.min
    if length == 0
      return {NArray(Float64).zeros(rows, 0), NArray(Float64).zeros(0), NArray(Float64).zeros(0, cols)}
    end

    matrix = a.to_f
    raise ArgumentError.new("Matrix entries must be finite") unless matrix.elements.all?(&.finite?)

    if rows == 1 && cols == 1
      value = matrix.elements.first
      return {NArray(Float64).eye(1), NArray(Float64)[value.abs], NArray(Float64).full([1, 1], value < 0 ? -1.0 : 1.0)}
    end

    scale = matrix.elements.max_of(&.abs)
    if scale.zero?
      return {NArray(Float64).eye(rows, length), NArray(Float64).zeros(length), NArray(Float64).eye(length, cols)}
    end

    matrix.mutable_elements.map! { |value| value / scale }
    if rows >= cols
      ut, s, vt = svd_column_jacobi(matrix.transpose, scale)
      {ut.transpose, s, vt}
    else
      # Decompose A^T and exchange the two sets of singular vectors.
      vt, s, ut = svd_column_jacobi(matrix, scale)
      {ut.transpose, s, vt}
    end
  end

  # The working matrix stores columns as contiguous rows. Apply one-sided
  # Jacobi rotations directly to those columns, preserving the accuracy of
  # small singular values without forming a normal matrix.
  private def self.svd_column_jacobi(transposed : NArray(Float64), scale : Float64)
    count, height = transposed.dimensions
    right_transposed = NArray(Float64).eye(count)
    columns = svd_rows(transposed)
    right_columns = svd_rows(right_transposed)
    norms = columns.map { |column| svd_norm(column) }
    tolerance = Float64::EPSILON * ::Math.sqrt(height.to_f64)
    converged = (0...100).any? { !svd_jacobi_sweep(columns, right_columns, norms, tolerance) }
    raise ArgumentError.new("SVD did not converge") unless converged

    columns.each_with_index do |column, i|
      norm = norms[i]
      column.map! { |value| value / norm } unless norm.zero?
    end
    svd_complete_basis(columns, norms) if norms.includes?(0.0)

    order = (0...count).to_a.sort_by! { |i| -norms[i] }
    values = order.map { |i| norms[i] * scale }
    {transposed.take(order, axis: 0), NArray(Float64).from_storage([count], values), right_transposed.take(order, axis: 0)}
  end

  private def self.svd_rows(matrix : NArray(Float64)) : ::Array(Slice(Float64))
    count, width = matrix.dimensions
    data = matrix.mutable_elements.to_unsafe.to_slice(matrix.size)
    ::Array(Slice(Float64)).new(count) { |i| data[i * width, width] }
  end

  private def self.svd_norm(column : Slice(Float64)) : Float64
    scale = column.max_of(&.abs)
    return 0.0 if scale.zero?

    squares = column.sum do |value|
      scaled = value / scale
      scaled * scaled
    end
    scale * ::Math.sqrt(squares)
  end

  private def self.svd_jacobi_sweep(columns, right_columns, norms, tolerance : Float64) : Bool
    rotated = false
    columns.each_with_index do |left, i|
      (i + 1...columns.size).each do |j|
        right = columns[j]
        left_norm, right_norm = norms[i], norms[j]
        next if left_norm.zero? || right_norm.zero?

        correlation = left.each_with_index.sum { |value, k| (value / left_norm) * (right[k] / right_norm) }
        next if correlation.abs <= tolerance

        tangent = svd_jacobi_tangent(left_norm, right_norm, correlation)
        if tangent.zero?
          # A correlated column with an unrepresentable rotation is below
          # the working precision relative to its partner.
          smaller = left_norm < right_norm ? i : j
          columns[smaller].fill(0.0)
          norms[smaller] = 0.0
        else
          cosine = 1.0 / ::Math.hypot(1.0, tangent)
          sine = tangent * cosine
          svd_rotate_columns(left, right, cosine, sine)
          svd_rotate_columns(right_columns[i], right_columns[j], cosine, sine)
          norms[i] = svd_norm(left)
          norms[j] = svd_norm(right)
        end
        rotated = true
      end
    end
    rotated
  end

  private def self.svd_jacobi_tangent(left_norm, right_norm, correlation) : Float64
    ratio = {left_norm, right_norm}.min / {left_norm, right_norm}.max
    coupling = correlation * ratio
    return 0.0 if coupling.zero?

    difference = (1.0 - ratio * ratio) / 2.0
    magnitude = coupling.abs / (difference + ::Math.hypot(difference, coupling))
    ::Math.copysign(magnitude, left_norm > right_norm ? -correlation : correlation)
  end

  private def self.svd_rotate_columns(left, right, cosine, sine)
    left.each_with_index do |first, i|
      second = right[i]
      left[i] = cosine * first - sine * second
      right[i] = sine * first + cosine * second
    end
  end

  # Zero singular values leave their left vectors undetermined. Project
  # canonical basis vectors onto the complement of the current basis.
  private def self.svd_complete_basis(columns, norms)
    height = columns.first.size
    basis = [] of Slice(Float64)
    leverage = ::Array(Float64).new(height, 0.0)
    columns.each_with_index do |column, i|
      next if norms[i].zero?
      basis << column
      column.each_with_index { |value, row| leverage[row] += value * value }
    end

    columns.each_with_index do |column, i|
      next unless norms[i].zero?
      pivot = (0...height).min_by { |row| leverage[row] }
      column.fill(0.0)
      column[pivot] = 1.0
      svd_project_complement(column, basis)
      norm = svd_norm(column)
      column.map! { |value| value / norm }
      basis << column
      column.each_with_index { |value, row| leverage[row] += value * value }
    end
  end

  private def self.svd_project_complement(column, basis)
    # A second projection removes the component left by roundoff.
    2.times do
      basis.each do |vector|
        projection = column.each_with_index.sum { |value, i| value * vector[i] }
        column.each_with_index { |value, i| column[i] = value - projection * vector[i] }
      end
    end
  end
end
