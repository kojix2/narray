require "../spec_helper"

private def verify_thin_svd(matrix : NArray(Float64), u : NArray(Float64), s : NArray(Float64),
                            vt : NArray(Float64), *, reconstruction_tolerance : Float64)
  rows, cols = matrix.shape
  length = {rows, cols}.min
  u.shape.should eq([rows, length])
  s.shape.should eq([length])
  vt.shape.should eq([length, cols])

  identity = NArray(Float64).eye(length)
  (u.transpose.dot(u) - identity).abs.max.should be_close(0.0, 1e-12)
  (vt.dot(vt.transpose) - identity).abs.max.should be_close(0.0, 1e-12)
  reconstructed = u.dot(s.diag).dot(vt)
  (reconstructed - matrix).abs.max.should be_close(0.0, reconstruction_tolerance)
end

require "file_utils"
require "process"

describe NArray do
  it "uses sequential contraction order for tiled floating matrix multiplication in the Crystal fallback" do
    next if NArray.blas_enabled?

    left = NArray(Float32).ones(2, 16, 9)
    row = [16_777_216_f32, 1_f32, -16_777_216_f32, 0_f32, 0_f32, 0_f32, 0_f32, 0_f32, 2_f32]
    right = NArray(Float32).new([16, 9], row * 16).transpose
    product = left.matmul(right)
    product.shape.should eq([2, 16, 16])
    product.data.should eq(Array.new(2 * 16 * 16, 2_f32))
  end

  it "uses the same accumulation order for wide and narrow output tiles in the Crystal fallback" do
    next if NArray.blas_enabled?

    left = NArray(Float32).ones(16, 9)
    row = [16_777_216_f32, 1_f32, -16_777_216_f32, 0_f32, 0_f32, 0_f32, 0_f32, 0_f32, 2_f32]
    [24, 32].each do |columns|
      right = NArray(Float32).new([columns, 9], row * columns).transpose
      product = left.matmul(right)
      product.shape.should eq([16, columns])
      product.data.should eq(Array.new(16 * columns, 2_f32))
    end
  end

  it "preserves distinct rows and columns across floating-point tile boundaries" do
    {% for type in [Float32, Float64] %}
      identity = NArray({{ type }}).eye(16)
      [16, 17, 20, 24].each do |columns|
        right = NArray({{ type }}).new([16, columns]).seq(1)
        identity.matmul(right).should eq(right)
      end
    {% end %}
  end

  it "rounds each product before adding it across floating-point tile boundaries" do
    next if NArray.blas_enabled?

    {% for type in [Float32, Float64] %}
      one = {{ type }}.new(1)
      epsilon = {{ type }}::EPSILON
      # The second product rounds to one. A fused multiply-add leaves a residue.
      left = NArray({{ type }}).new([16, 2], [-one, one + epsilon] * 16)
      [16, 17, 20, 24].each do |columns|
        right = NArray({{ type }}).new([2, columns], Array.new(columns, one) + Array.new(columns, one - epsilon))
        left.matmul(right).data.should eq(Array.new(16 * columns, {{ type }}.zero))
      end
    {% end %}
  end

  describe ".det" do
    it "computes the determinant of a 1x1 matrix" do
      a = NArray.new([1, 1], [5])
      NArray.det(a).should eq(5.0)
    end

    it "computes the determinant of a 2x2 matrix" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      NArray.det(a).should eq(-2.0) # 1*4 - 2*3 = -2
    end

    it "computes the determinant of a 3x3 matrix and matches NumPy results" do
      a = NArray.new([3, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9])
      b = NArray.new([3, 3], [2, -1, 0, -1, 2, -1, 0, -1, 2])

      # Run NumPy code to get the expected determinants
      numpy_code = <<-PYTHON
        import numpy as np

        # Create the same 3x3 matrices
        a = np.array([
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9]
        ])

        b = np.array([
            [2, -1, 0],
            [-1, 2, -1],
            [0, -1, 2]
        ])

        # Compute determinants
        det_a = np.linalg.det(a)
        det_b = np.linalg.det(b)

        # Print the determinants
        print(f"{det_a:.10e} {det_b:.10e}")
        PYTHON

      # Run the NumPy code and parse the results
      numpy_result = PythonHelper.run_python_code(numpy_code).strip
      numpy_dets = numpy_result.split.map(&.to_f)

      # For singular matrix, NumPy returns a very small value close to 0
      # Our implementation returns exactly 0
      NArray.det(a).should be_close(0.0, 1e-10)

      # For the tridiagonal matrix, compare with NumPy result
      NArray.det(b).should be_close(numpy_dets[1], 1e-10)
    end

    it "computes the determinant of a 4x4 matrix" do
      a = NArray.new([4, 4], [
        1, 0, 0, 0,
        0, 2, 0, 0,
        0, 0, 3, 0,
        0, 0, 0, 4,
      ])
      NArray.det(a).should eq(24.0) # Diagonal matrix, determinant is product of diagonal elements
    end

    it "returns 0 for a singular matrix" do
      # Matrix with a row of zeros
      a = NArray.new([3, 3], [
        1, 2, 3,
        0, 0, 0,
        7, 8, 9,
      ])
      NArray.det(a).should eq(0.0)

      # Matrix with linearly dependent rows
      b = NArray.new([3, 3], [
        1, 2, 3,
        2, 4, 6, # This is 2 * first row
        7, 8, 9,
      ])
      NArray.det(b).should eq(0.0)
    end

    it "raises an error for non-square matrices" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])

      expect_raises(ArgumentError, /Matrix must be square/) do
        NArray.det(a)
      end
    end

    it "raises an error for non-2D matrices" do
      a = NArray.new([3], [1, 2, 3])

      expect_raises(ArgumentError, /Matrix must be 2-dimensional/) do
        NArray.det(a)
      end
    end
  end

  describe ".determinant" do
    it "is an alias for .det" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      NArray.determinant(a).should eq(NArray.det(a))
    end
  end

  describe ".inv" do
    it "computes the inverse of a 1x1 matrix" do
      a = NArray.new([1, 1], [2])
      inv_a = NArray.inv(a)

      inv_a.shape.should eq([1, 1])
      inv_a[[0, 0]].should eq(0.5)
    end

    it "computes the inverse of a 2x2 matrix" do
      a = NArray.new([2, 2], [4, 7, 2, 6])
      inv_a = NArray.inv(a)

      inv_a.shape.should eq([2, 2])

      # Expected inverse of [[4, 7], [2, 6]] is [[0.6, -0.7], [-0.2, 0.4]]
      inv_a[[0, 0]].should be_close(0.6, 1e-10)
      inv_a[[0, 1]].should be_close(-0.7, 1e-10)
      inv_a[[1, 0]].should be_close(-0.2, 1e-10)
      inv_a[[1, 1]].should be_close(0.4, 1e-10)
    end

    it "computes the inverse of a 3x3 matrix" do
      a = NArray.new([3, 3], [1, 2, 3, 0, 1, 4, 5, 6, 0])
      inv_a = NArray.inv(a)

      inv_a.shape.should eq([3, 3])

      # Verify by multiplying with original matrix to get identity
      identity = NArray.dot(a, inv_a)

      identity.shape.should eq([3, 3])
      3.times do |i|
        3.times do |j|
          if i == j
            identity[[i, j]].should be_close(1.0, 1e-10)
          else
            identity[[i, j]].should be_close(0.0, 1e-10)
          end
        end
      end
    end

    it "raises an error for a singular matrix" do
      # Singular matrix (determinant = 0)
      a = NArray.new([2, 2], [1, 2, 2, 4])

      expect_raises(ArgumentError, /Matrix is singular/) do
        NArray.inv(a)
      end
    end

    it "raises an error for non-square matrices" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])

      expect_raises(ArgumentError, /Matrix must be square/) do
        NArray.inv(a)
      end
    end

    it "raises an error for non-2D matrices" do
      a = NArray.new([3], [1, 2, 3])

      expect_raises(ArgumentError, /Matrix must be 2-dimensional/) do
        NArray.inv(a)
      end
    end
  end

  describe ".inverse" do
    it "is an alias for .inv" do
      a = NArray.new([2, 2], [1, 2, 3, 4])

      # Check that both methods return the same result
      NArray.inverse(a).data.should eq(NArray.inv(a).data)
    end
  end

  describe ".eig" do
    it "computes the eigenvalues and eigenvectors of a 1x1 matrix" do
      a = NArray.new([1, 1], [5])
      eigenvalues, eigenvectors = NArray.eig(a)

      eigenvalues.shape.should eq([1])
      eigenvalues[[0]].should eq(5.0)

      eigenvectors.shape.should eq([1, 1])
      eigenvectors[[0, 0]].should eq(1.0)
    end

    it "computes the eigenvalues and eigenvectors of a 2x2 matrix" do
      # Symmetric matrix with known eigenvalues and eigenvectors
      a = NArray.new([2, 2], [2, 1, 1, 2])
      eigenvalues, eigenvectors = NArray.eig(a)

      eigenvalues.shape.should eq([2])
      # Eigenvalues should be 3 and 1
      eigenvalues.data.sort.should eq([1.0, 3.0])

      eigenvectors.shape.should eq([2, 2])

      # Verify that Av = λv for each eigenpair
      2.times do |i|
        lambda = eigenvalues[[i]]
        v = NArray.new([2, 1], [eigenvectors[[0, i]], eigenvectors[[1, i]]])

        # Calculate Av
        av = NArray.dot(a, v)

        # Calculate λv
        lv = v * lambda

        # Check that Av ≈ λv
        2.times do |j|
          av[[j, 0]].should be_close(lv[[j, 0]], 1e-10)
        end
      end
    end

    it "computes the eigenvalues and eigenvectors of a 3x3 symmetric matrix and matches NumPy results" do
      # Symmetric matrix
      a = NArray.new([3, 3], [
        2, 1, 0,
        1, 2, 1,
        0, 1, 2,
      ])
      eigenvalues, eigenvectors = NArray.eig(a)

      eigenvalues.shape.should eq([3])
      eigenvectors.shape.should eq([3, 3])

      # Run NumPy code to get the expected eigenvalues
      numpy_code = <<-PYTHON
        import numpy as np

        # Create the same 3x3 symmetric matrix
        a = np.array([
            [2, 1, 0],
            [1, 2, 1],
            [0, 1, 2]
        ])

        # Compute the eigenvalues of the symmetric matrix
        eigenvalues = np.linalg.eigvalsh(a)

        # Sort eigenvalues for consistent comparison
        sorted_eigenvalues = np.sort(eigenvalues)

        # Print the sorted eigenvalues
        print(f"{sorted_eigenvalues[0]:.8f} {sorted_eigenvalues[1]:.8f} {sorted_eigenvalues[2]:.8f}")
        PYTHON

      # Run the NumPy code and parse the results
      numpy_result = PythonHelper.run_python_code(numpy_code).strip
      numpy_eigenvalues = numpy_result.split.map(&.to_f)

      # Sort Crystal eigenvalues for comparison
      sorted_eigenvalues = eigenvalues.data.sort

      # Compare with NumPy results
      sorted_eigenvalues[0].should be_close(numpy_eigenvalues[0], 0.01)
      sorted_eigenvalues[1].should be_close(numpy_eigenvalues[1], 0.01)
      sorted_eigenvalues[2].should be_close(numpy_eigenvalues[2], 0.01)

      # Verify that eigenvectors are orthogonal (dot product close to 0)
      # and normalized (length close to 1)
      3.times do |i|
        v_i = NArray.new([3, 1], [
          eigenvectors[[0, i]],
          eigenvectors[[1, i]],
          eigenvectors[[2, i]],
        ])

        # Check normalization
        norm_squared = v_i.data.sum { |x| x * x }
        norm_squared.should be_close(1.0, 1e-10)

        # Check orthogonality with other eigenvectors
        (i + 1...3).each do |j|
          v_j = NArray.new([3, 1], [
            eigenvectors[[0, j]],
            eigenvectors[[1, j]],
            eigenvectors[[2, j]],
          ])

          # Dot product should be close to 0
          dot_product = v_i.data.zip(v_j.data).sum { |left, right| left * right }
          dot_product.abs.should be_close(0.0, 0.01)
        end
      end

      # Verify that A * v ≈ λ * v for each eigenpair
      # This is a more flexible test that allows for sign differences
      3.times do |i|
        lambda = eigenvalues[[i]]
        v = NArray.new([3, 1], [
          eigenvectors[[0, i]],
          eigenvectors[[1, i]],
          eigenvectors[[2, i]],
        ])

        # Calculate A * v
        av = NArray.dot(a, v)

        # Calculate λ * v
        lv = v * lambda

        # Check the residual of the eigenpair.
        diff_norm = 0.0
        3.times do |j|
          diff = av[[j, 0]] - lv[[j, 0]]
          diff_norm += diff * diff
        end
        Math.sqrt(diff_norm).should be_close(0.0, 1e-10)
      end
    end

    it "keeps diagonal eigenvalues paired with their eigenvectors" do
      a = NArray(Float64)[[1, 0], [0, 5]]
      values, vectors = NArray.eig(a)

      values.data.should eq([5.0, 1.0])
      a.dot(vectors).data.should eq((vectors * values).data)
    end

    it "computes eigenpairs from the input for symmetric matrices with repeated eigenvalues" do
      matrices = [
        {NArray(Float64)[[4, 1, 1], [1, 4, 1], [1, 1, 4]], [3.0, 3.0, 6.0]},
        {NArray(Float64)[[4, 1, 0, 0], [1, 4, 0, 0], [0, 0, 2, -1], [0, 0, -1, 2]], [1.0, 3.0, 3.0, 5.0]},
      ]

      matrices.each do |(matrix, expected)|
        values, vectors = NArray.eig(matrix)
        values.data.each_with_index do |value, i|
          value.should be_close(expected[i], 1e-10)
        end
        (matrix.dot(vectors) - vectors * values).abs.max.should be_close(0.0, 1e-10)
        (vectors.transpose.dot(vectors) - NArray(Float64).eye(expected.size)).abs.max.should be_close(0.0, 1e-10)
      end
    end

    it "raises an error for non-symmetric matrices" do
      a = NArray.new([3, 3], [
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
      ])

      expect_raises(ArgumentError, /Only symmetric matrices/) do
        NArray.eig(a)
      end
    end

    it "raises an error for non-square matrices" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])

      expect_raises(ArgumentError, /Matrix must be square/) do
        NArray.eig(a)
      end
    end

    it "raises an error for non-2D matrices" do
      a = NArray.new([3], [1, 2, 3])

      expect_raises(ArgumentError, /Matrix must be 2-dimensional/) do
        NArray.eig(a)
      end
    end
  end

  describe ".eigen" do
    it "is an alias for .eig" do
      a = NArray.new([2, 2], [2, 1, 1, 2])

      eigenvalues1, eigenvectors1 = NArray.eig(a)
      eigenvalues2, eigenvectors2 = NArray.eigen(a)

      eigenvalues1.data.should eq(eigenvalues2.data)
      eigenvectors1.data.should eq(eigenvectors2.data)
    end
  end

  describe ".svd" do
    it "computes the SVD of a 1x1 matrix" do
      a = NArray.new([1, 1], [5])
      u, s, vt = NArray.svd(a)

      u.shape.should eq([1, 1])
      s.shape.should eq([1])
      vt.shape.should eq([1, 1])

      u[[0, 0]].should eq(1.0)
      s[[0]].should eq(5.0)
      vt[[0, 0]].should eq(1.0)
    end

    it "computes the SVD of a 2x2 matrix" do
      a = NArray.new([2, 2], [1, 2, 3, 4])
      u, s, vt = NArray.svd(a)

      u.shape.should eq([2, 2])
      s.shape.should eq([2])
      vt.shape.should eq([2, 2])

      # Verify that U and V^T are orthogonal matrices
      # U * U^T should be close to identity
      u_ut = NArray.dot(u, u.transpose)
      2.times do |i|
        2.times do |j|
          if i == j
            u_ut[[i, j]].should be_close(1.0, 0.01)
          else
            u_ut[[i, j]].should be_close(0.0, 0.01)
          end
        end
      end

      # V^T * V should be close to identity
      vt_v = NArray.dot(vt.transpose, vt)
      2.times do |i|
        2.times do |j|
          if i == j
            vt_v[[i, j]].should be_close(1.0, 0.01)
          else
            vt_v[[i, j]].should be_close(0.0, 0.01)
          end
        end
      end

      # Verify that A ≈ U * S * V^T
      # Create diagonal matrix from singular values
      s_diag = NArray(Float64).zeros([2, 2])
      2.times do |i|
        s_diag[[i, i]] = s[[i]]
      end

      # Compute U * S
      u_s = NArray.dot(u, s_diag)

      # Compute U * S * V^T
      reconstructed = NArray.dot(u_s, vt)

      # Check that reconstructed matrix is close to original
      2.times do |i|
        2.times do |j|
          reconstructed[[i, j]].should be_close(a[[i, j]].to_f64, 0.01)
        end
      end
    end

    it "computes the SVD of a non-square matrix and matches NumPy results" do
      a = NArray.new([2, 3], [1, 2, 3, 4, 5, 6])
      u, s, vt = NArray.svd(a)

      # For a 2x3 matrix, U should be 2x2, S should be 2, and V^T should be 2x3
      u.shape.should eq([2, 2])
      s.shape.should eq([2])
      vt.shape.should eq([2, 3])

      # Run NumPy code to get the expected singular values
      numpy_code = <<-PYTHON
        import numpy as np

        # Create the same 2x3 matrix
        a = np.array([
            [1, 2, 3],
            [4, 5, 6]
        ])

        # Compute SVD
        u, s, vt = np.linalg.svd(a)

        # Print the singular values
        print(f"{s[0]:.8f} {s[1]:.8f}")

        # Create full matrices for reconstruction
        s_matrix = np.zeros((2, 3))
        s_matrix[0, 0] = s[0]
        s_matrix[1, 1] = s[1]

        # Reconstruct the original matrix
        reconstructed = np.dot(np.dot(u, s_matrix), vt)

        # Calculate reconstruction error
        error = np.linalg.norm(a - reconstructed)
        print(f"{error:.10e}")
        PYTHON

      # Run the NumPy code and parse the results
      numpy_result = PythonHelper.run_python_code(numpy_code).strip.split("\n")
      numpy_s_values = numpy_result[0].split.map(&.to_f)
      numpy_error = numpy_result[1].to_f

      # Compare singular values with NumPy results
      s[[0]].should be_close(numpy_s_values[0], 0.01)
      s[[1]].should be_close(numpy_s_values[1], 0.01)

      # Verify that U is orthogonal
      u_ut = NArray.dot(u, u.transpose)
      2.times do |i|
        2.times do |j|
          if i == j
            u_ut[[i, j]].should be_close(1.0, 0.01)
          else
            u_ut[[i, j]].should be_close(0.0, 0.01)
          end
        end
      end

      # Verify that the reconstructed matrix is close to the original
      # Create diagonal matrix from singular values
      s_diag = NArray(Float64).zeros([2, 2])
      2.times do |i|
        s_diag[[i, i]] = s[[i]]
      end

      # Compute U * S
      u_s = NArray.dot(u, s_diag)

      # Compute U * S * V^T
      reconstructed = NArray.dot(u_s, vt)

      # Calculate reconstruction error
      error = 0.0
      2.times do |i|
        3.times do |j|
          diff = reconstructed[[i, j]] - a[[i, j]].to_f64
          error += diff * diff
        end
      end
      error = Math.sqrt(error)

      # Compare reconstruction error with NumPy
      error.should be_close(numpy_error, 1e-8)
    end

    it "completes the orthonormal factors for rank-deficient tall and wide matrices" do
      rank_one = NArray(Float64)[[1, 1, 0], [2, 2, 0], [-3, -3, 0], [0, 0, 0]]
      rank_two = NArray(Float64)[[1, 2, 3], [0, 1, 1], [2, 0, 2], [3, 2, 5]]

      [{rank_one, 1}, {rank_two, 2}].each do |matrix, rank|
        [matrix, matrix.transpose].each do |input|
          u, s, vt = NArray.svd(input)
          s[rank - 1].should be > 1.0
          s.data[rank..].each(&.should(be_close(0.0, 1e-12)))
          verify_thin_svd(input, u, s, vt, reconstruction_tolerance: 1e-12)
        end
      end
    end

    it "retains small singular values when the whole matrix is small" do
      input = NArray(Float64)[[2e-12, 0.0], [0.0, 1e-12]]
      u, s, vt = NArray.svd(input)

      s[0].should be_close(2e-12, 1e-26)
      s[1].should be_close(1e-12, 1e-26)
      verify_thin_svd(input, u, s, vt, reconstruction_tolerance: 1e-26)
    end

    it "retains a small singular value beside a much larger one" do
      input = NArray(Float64)[[1.0, 1.0], [0.0, 1e-12]]
      u, s, vt = NArray.svd(input)

      s[0].should be_close(Math.sqrt(2.0), 1e-14)
      s[1].should be_close(1e-12 / Math.sqrt(2.0), 1e-25)
      verify_thin_svd(input, u, s, vt, reconstruction_tolerance: 1e-14)
    end

    it "returns orthonormal thin factors for zero matrices" do
      [NArray(Float64).zeros(4, 2), NArray(Float64).zeros(2, 4)].each do |input|
        u, s, vt = NArray.svd(input)

        s.data.should eq([0.0, 0.0])
        verify_thin_svd(input, u, s, vt, reconstruction_tolerance: 0.0)
      end
    end

    it "converts integer data to floating point before decomposition" do
      input = NArray(Int32)[[50_000, 0], [0, 100_000], [0, 0]]
      u, s, vt = NArray.svd(input)

      s.data.should eq([100_000.0, 50_000.0])
      verify_thin_svd(input.to_f, u, s, vt, reconstruction_tolerance: 1e-10)
    end

    it "raises an error for non-2D matrices" do
      a = NArray.new([3], [1, 2, 3])

      expect_raises(ArgumentError, /Matrix must be 2-dimensional/) do
        NArray.svd(a)
      end
    end
  end
end
