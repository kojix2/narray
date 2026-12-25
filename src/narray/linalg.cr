# Linear algebra operations for NArray
#
# This module provides various linear algebra operations for NArray, including:
# - Determinant calculation
# - Matrix inversion
# - Eigenvalue decomposition
# - Singular Value Decomposition (SVD)
module Narray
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
  # a = Narray.array([1, 1], [5])
  # Narray.det(a) # => 5.0
  #
  # # 2x2 matrix
  # a = Narray.array([2, 2], [1, 2, 3, 4])
  # Narray.det(a) # => -2.0  # 1*4 - 2*3 = -2
  #
  # # 3x3 matrix
  # a = Narray.array([3, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9])
  # Narray.det(a) # => 0.0  # Singular matrix
  #
  # # 4x4 diagonal matrix
  # a = Narray.array([4, 4], [
  #   1, 0, 0, 0,
  #   0, 2, 0, 0,
  #   0, 0, 3, 0,
  #   0, 0, 0, 4,
  # ])
  # Narray.det(a) # => 24.0  # Product of diagonal elements
  # ```
  #
  # Raises `ArgumentError` if the matrix is not 2-dimensional or not square.
  #
  # See also: `Narray.determinant`, `Narray.inv`.
  def self.det(a : Array(T)) : Float64 forall T
    # Check if the matrix is square
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for determinant calculation")
    end

    rows, cols = a.shape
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
  # a = Narray.array([2, 2], [1, 2, 3, 4])
  # Narray.determinant(a) # => -2.0
  # ```
  #
  # See also: `Narray.det`.
  def self.determinant(a : Array(T)) : Float64 forall T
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
  # a = Narray.array([1, 1], [2])
  # inv_a = Narray.inv(a)
  # inv_a[[0, 0]] # => 0.5
  #
  # # 2x2 matrix
  # a = Narray.array([2, 2], [4, 7, 2, 6])
  # inv_a = Narray.inv(a)
  # # Expected inverse of [[4, 7], [2, 6]] is [[0.6, -0.7], [-0.2, 0.4]]
  # ```
  #
  # Raises `ArgumentError` if the matrix is not 2-dimensional, not square, or singular.
  #
  # See also: `Narray.inverse`, `Narray.det`.
  def self.inv(a : Array(T)) : Array(Float64) forall T
    # Check if the matrix is square
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for inverse calculation")
    end

    rows, cols = a.shape
    if rows != cols
      raise ArgumentError.new("Matrix must be square for inverse calculation")
    end

    # Special case for 1x1 matrix
    if rows == 1
      val = a[[0, 0]].to_f64
      if val.abs < 1e-10
        raise ArgumentError.new("Matrix is singular, cannot compute inverse")
      end
      return array([1, 1], [1.0 / val])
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

      return array([2, 2], [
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

    array([n, n], result_data)
  end

  # Alias for inverse.
  #
  # ```
  # a = Narray.array([2, 2], [1, 2, 3, 4])
  # Narray.inverse(a) # Same as Narray.inv(a)
  # ```
  #
  # See also: `Narray.inv`.
  def self.inverse(a : Array(T)) : Array(Float64) forall T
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
  # a = Narray.array([1, 1], [5])
  # eigenvalues, eigenvectors = Narray.eig(a)
  # eigenvalues[[0]]     # => 5.0
  # eigenvectors[[0, 0]] # => 1.0
  #
  # # 2x2 symmetric matrix
  # a = Narray.array([2, 2], [2, 1, 1, 2])
  # eigenvalues, eigenvectors = Narray.eig(a)
  # # Eigenvalues should be 1.0 and 3.0
  # # Eigenvectors are orthogonal and normalized
  # ```
  #
  # Matrices larger than 2×2 must be real symmetric. Eigenvectors are returned as columns.
  # Raises `ArgumentError` for invalid shapes or unsupported eigenvalues.
  #
  # See also: `Narray.eigen`.
  def self.eig(a : Array(T)) : Tuple(Array(Float64), Array(Float64)) forall T
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for eigenvalue calculation")
    end

    rows, cols = a.shape
    if rows != cols
      raise ArgumentError.new("Matrix must be square for eigenvalue calculation")
    end

    case rows
    when 0 then {DFloat.zeros(0), DFloat.zeros(0, 0)}
    when 1 then {DFloat[a[0, 0].to_f64], DFloat.eye(1)}
    when 2 then eigen_2x2(a)
    else        symmetric_eigen(a.to_f)
    end
  end

  private def self.eigen_2x2(a : Array(T)) forall T
    a00, a01, a10, a11 = a.data.map(&.to_f64)
    if a01.zero? && a10.zero?
      if a00 >= a11
        return {DFloat[a00, a11], DFloat.eye(2)}
      end
      return {DFloat[a11, a00], DFloat[[0, 1], [1, 0]]}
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
    {DFloat[high, low], DFloat[[x1, x2], [y1, y2]]}
  end

  private def self.eigenvector_2x2(a00, a01, a10, a11, value)
    x, y = a01.abs >= a10.abs ? {a01, value - a00} : {value - a11, a10}
    norm = ::Math.hypot(x, y)
    {x / norm, y / norm}
  end

  # Jacobi rotations diagonalize a real symmetric matrix and accumulate
  # the corresponding orthonormal eigenvectors as columns.
  private def self.symmetric_eigen(matrix : DFloat)
    size = matrix.shape[0]
    data = matrix.data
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

    vectors = DFloat.eye(size)
    scale = data.max_of(&.abs)
    return {DFloat.zeros(size), vectors} if scale.zero?

    data.map! { |value| value / scale }
    tolerance = Float64::EPSILON * size
    converged = (0...100).any? { !jacobi_sweep(data, vectors.data, size, tolerance) }
    raise ArgumentError.new("Symmetric eigensolver did not converge") unless converged

    order = (0...size).to_a.sort_by! { |i| data[i * size + i] }
    values = order.map { |i| data[i * size + i] * scale }
    {array([size], values), vectors.take(order, axis: 1)}
  end

  private def self.jacobi_sweep(matrix : ::Array(Float64), vectors : ::Array(Float64), size : Int32, tolerance : Float64)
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

  private def self.jacobi_rotate(matrix : ::Array(Float64), vectors : ::Array(Float64), size : Int32,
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
  # a = Narray.array([2, 2], [2, 1, 1, 2])
  # eigenvalues, eigenvectors = Narray.eigen(a)
  # # Same as Narray.eig(a)
  # ```
  #
  # See also: `Narray.eig`.
  def self.eigen(a : Array(T)) : Tuple(Array(Float64), Array(Float64)) forall T
    eig(a)
  end

  # Computes the singular value decomposition (SVD) of a matrix.
  #
  # The SVD decomposes a matrix A into three matrices U, S, and V^T such that:
  # A = U * S * V^T
  #
  # Where:
  # - U is an orthogonal matrix containing the left singular vectors
  # - S is a diagonal matrix containing the singular values
  # - V^T is the transpose of an orthogonal matrix containing the right singular vectors
  #
  # This method returns a tuple containing (U, S, V^T).
  #
  # For a matrix of shape (m, n):
  # - U has shape (m, min(m, n))
  # - S has shape (min(m, n))
  # - V^T has shape (min(m, n), n)
  #
  # ```
  # # 2x2 matrix
  # a = Narray.array([2, 2], [1, 2, 3, 4])
  # u, s, vt = Narray.svd(a)
  #
  # # Verify that U and V^T are orthogonal matrices
  # # (U * U^T and V^T * V should be close to identity matrices)
  #
  # # Verify that A ≈ U * S * V^T
  # # Create diagonal matrix from singular values
  # s_diag = Narray.zeros([2, 2])
  # 2.times do |i|
  #   s_diag[[i, i]] = s[[i]]
  # end
  # reconstructed = Narray.dot(Narray.dot(u, s_diag), vt)
  # # reconstructed should be close to the original matrix a
  # ```
  #
  # Raises `ArgumentError` if the matrix is not 2-dimensional.
  def self.svd(a : Array(T)) : Tuple(Array(Float64), Array(Float64), Array(Float64)) forall T
    # Check if the matrix is 2D
    if a.ndim != 2
      raise ArgumentError.new("Matrix must be 2-dimensional for SVD calculation")
    end

    rows, cols = a.shape

    # For 1x1 matrix, SVD is trivial
    if rows == 1 && cols == 1
      value = a[[0, 0]].to_f64.abs
      u = array([1, 1], [1.0])
      s = array([1], [value])
      vt = array([1, 1], [a[[0, 0]] >= 0 ? 1.0 : -1.0])
      return {u, s, vt}
    end

    # For general matrices, we use the fact that the singular values of A
    # are the square roots of the eigenvalues of A^T * A (or A * A^T)
    # and the right singular vectors are the eigenvectors of A^T * A
    # and the left singular vectors are the eigenvectors of A * A^T

    # Choose the smaller dimension to compute eigendecomposition
    if rows <= cols
      # Compute A * A^T
      aat = dot(a, a.transpose)

      # Compute eigendecomposition of A * A^T
      eigenvalues, eigenvectors = eig(aat)

      # Sort eigenvalues and eigenvectors in descending order
      indices = (0...rows).to_a.sort_by { |i| -eigenvalues[[i]] }

      # Create U matrix from eigenvectors of A * A^T
      u_data = ::Array(Float64).new(rows * rows, 0.0)
      rows.times do |i|
        idx = indices[i]
        rows.times do |j|
          u_data[j * rows + i] = eigenvectors[[j, idx]]
        end
      end
      u = array([rows, rows], u_data)

      # Create S matrix (diagonal matrix of singular values)
      s_data = ::Array(Float64).new(rows, 0.0)
      rows.times do |i|
        s_data[i] = ::Math.sqrt(eigenvalues[[indices[i]]].abs)
      end
      s = array([rows], s_data)

      # Compute V^T using the formula V^T = S^(-1) * U^T * A
      # First, compute U^T * A
      ut_a = dot(u.transpose, a)

      # Then, divide each row by the corresponding singular value
      vt_data = ::Array(Float64).new(rows * cols, 0.0)
      rows.times do |i|
        if s_data[i] > 1e-10
          inv_s = 1.0 / s_data[i]
          cols.times do |j|
            vt_data[i * cols + j] = ut_a[[i, j]] * inv_s
          end
        end
      end
      vt = array([rows, cols], vt_data)

      return {u, s, vt}
    else
      # Compute A^T * A
      ata = dot(a.transpose, a)

      # Compute eigendecomposition of A^T * A
      eigenvalues, eigenvectors = eig(ata)

      # Sort eigenvalues and eigenvectors in descending order
      indices = (0...cols).to_a.sort_by { |i| -eigenvalues[[i]] }

      # Create V matrix from eigenvectors of A^T * A
      # and ensure orthogonality using Gram-Schmidt orthogonalization
      v_data = ::Array(Float64).new(cols * cols, 0.0)

      # First, extract eigenvectors in descending order of eigenvalues
      eigenvectors_ordered = ::Array(::Array(Float64)).new(cols) { ::Array(Float64).new(cols, 0.0) }
      cols.times do |i|
        idx = indices[i]
        cols.times do |j|
          eigenvectors_ordered[i] ||= ::Array(Float64).new(cols, 0.0)
          eigenvectors_ordered[i][j] = eigenvectors[[j, idx]]
        end
      end

      # Apply Gram-Schmidt orthogonalization to ensure orthogonality
      orthogonalized = ::Array(::Array(Float64)).new(cols) { ::Array(Float64).new(cols, 0.0) }

      cols.times do |i|
        # Start with the original vector
        orthogonalized[i] = eigenvectors_ordered[i].dup

        # Subtract projections onto previous orthogonal vectors
        (0...i).each do |j|
          # Calculate dot product
          dot_product = 0.0
          cols.times do |k|
            dot_product += orthogonalized[j][k] * eigenvectors_ordered[i][k]
          end

          # Subtract projection
          cols.times do |k|
            orthogonalized[i][k] -= dot_product * orthogonalized[j][k]
          end
        end

        # Normalize the vector
        norm = 0.0
        cols.times do |j|
          norm += orthogonalized[i][j] * orthogonalized[i][j]
        end
        norm = ::Math.sqrt(norm)

        if norm > 1e-10
          cols.times do |j|
            orthogonalized[i][j] /= norm
          end
        end
      end

      # Fill v_data with orthogonalized eigenvectors
      cols.times do |i|
        cols.times do |j|
          v_data[j * cols + i] = orthogonalized[i][j]
        end
      end

      v = array([cols, cols], v_data)

      # Create S matrix (diagonal matrix of singular values)
      s_data = ::Array(Float64).new(cols, 0.0)
      cols.times do |i|
        s_data[i] = ::Math.sqrt(eigenvalues[[indices[i]]].abs)
      end
      s = array([cols], s_data)

      # Compute U using the formula U = A * V * S^(-1)
      # First, compute A * V
      a_v = dot(a, v)

      # Then, divide each column by the corresponding singular value
      u_data = ::Array(Float64).new(rows * cols, 0.0)
      cols.times do |j|
        if s_data[j] > 1e-10
          inv_s = 1.0 / s_data[j]
          rows.times do |i|
            u_data[i * cols + j] = a_v[[i, j]] * inv_s
          end
        end
      end
      u = array([rows, cols], u_data)

      # Compute V^T
      vt = v.transpose

      return {u, s, vt}
    end
  end
end
