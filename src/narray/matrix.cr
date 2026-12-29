class NArray(T)
  # Extracts the diagonal in the two selected axes. The diagonal becomes the last axis of the result.
  #
  # ```
  # a = NArray(Int32)[[1, 2, 3], [4, 5, 6]]
  # a.diagonal(1).to_a # => [2, 6]
  # ```
  def diagonal(offset : Int32 = 0, axis : Tuple(Int32, Int32) | ::Array(Int32) = {-2, -1}) : NArray(T)
    raise ArgumentError.new("Expected two diagonal axes") unless axis.size == 2
    a, b = Layout.axis(axis[0], ndim), Layout.axis(axis[1], ndim)
    raise ArgumentError.new("Diagonal axes must be distinct") if a == b
    row, col, length = Layout.diagonal(@shape[a], @shape[b], offset)
    axes = (0...ndim).reject { |dim| dim == a || dim == b }
    batch = axes.map { |dim| @shape[dim] }
    result_shape = batch + [length]
    count = Layout.size(result_shape)
    result = ::Array(T).new(count)
    if count > 0
      strides = Layout.strides(@shape)
      start = row * strides[a] + col * strides[b]
      step = strides[a] + strides[b]
      Layout.each_offset(batch, axes.map { |dim| strides[dim] }) do |_, index|
        length.times { |i| result << elements[index + start + i * step] }
      end
    end
    NArray(T).from_storage(result_shape, result)
  end

  # Builds a square diagonal matrix from each vector along the last axis.
  #
  # ```
  # NArray(Int32)[2, 3].diag.to_a(Array(Array(Int32))) # => [[2, 0], [0, 3]]
  # ```
  def diag(k : Int32 = 0) : NArray(T)
    length = @shape.last? || raise ArgumentError.new("diag requires an array of rank one or greater")
    width = (length.to_i64 + k.to_i64.abs).to_i32
    result = self.class.zeros(@shape[...-1] + [width, width])
    return result if empty?
    row, col, _ = Layout.diagonal(width, width, k)
    step = width + 1
    start = row * width + col
    (size // length).times do |matrix|
      base = matrix * width * width + start
      length.times { |i| result.elements[base + i * step] = elements[matrix * length + i] }
    end
    result
  end

  # Sums the diagonal of each matrix over two axes. A single matrix gives a zero-dimensional result.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.trace.extract # => 5
  # ```
  def trace(offset : Int32 = 0, axis : Tuple(Int32, Int32) | ::Array(Int32) = {-2, -1}, *, nan : Bool = false)
    diagonal(offset, axis).sum(axis: -1, nan: nan)
  end

  {% for name, comparison in {tril: ">=", triu: "<="} %}
    {% side = name.id == "tril".id ? "below".id : "above".id %}
    {% result = name.id == "tril".id ? "[1, 0, 3, 4]".id : "[1, 2, 0, 4]".id %}
    # Returns a copy with only elements on and {{ side }} diagonal *k* retained.
    #
    # ```crystal
    # a = NArray(Int32)[[1, 2], [3, 4]]
    # a.{{ name.id }}.to_a # => {{ result }}
    # ```
    def {{ name.id }}(k : Int32 = 0) : NArray(T)
      copy.{{ (name.stringify + "!").id }}(k)
    end

    # Zeros elements outside the triangle on and {{ side }} diagonal *k* in the receiver.
    #
    # ```crystal
    # a = NArray(Int32)[[1, 2], [3, 4]]
    # a.{{ (name.stringify + "!").id }}
    # a.to_a # => {{ result }}
    # ```
    def {{ (name.stringify + "!").id }}(k : Int32 = 0) : self
      rows, cols = matrix_dimensions
      zero = self.class.convert(0)
      unless empty?
        target = mutable_elements
        span = rows * cols
        (size // span).times do |matrix|
          rows.times do |row|
            cols.times do |col|
              target[matrix * span + row * cols + col] = zero unless row.to_i64 + k {{ comparison.id }} col
            end
          end
        end
      end
      self
    end
  {% end %}

  {% for name in %w[diag_indices tril_indices triu_indices] %}
    {% region, result = {diag_indices: {"on".id, "[0, 3]".id}, tril_indices: {"on and below".id, "[0, 2, 3]".id}, triu_indices: {"on and above".id, "[0, 1, 3]".id}}[name.id.symbolize] %}
    # Returns flat indices {{ region }} diagonal *k*, based on the last two axes.
    #
    # ```crystal
    # a = NArray(Int32)[[1, 2], [3, 4]]
    # a.{{ name.id }}.to_a # => {{ result }}
    # ```
    def {{ name.id }}(k : Int32 = 0)
      rows, cols = matrix_dimensions
      NArray.{{ name.id }}(rows, cols, k)
    end
  {% end %}

  private def matrix_dimensions
    raise ArgumentError.new("Expected at least two dimensions") if ndim < 2
    {@shape[-2], @shape[-1]}
  end

  # Rows are variables and columns are observations.
  # Returns the covariance matrix. The default `ddof: 1` computes sample covariance.
  #
  # ```
  # a = NArray(Float64)[[1, 2, 3], [2, 4, 6]]
  # a.cov.to_a(Array(Array(Float64))) # => [[1.0, 2.0], [2.0, 4.0]]
  # ```
  def cov(other : NArray? = nil, *, ddof : Int32 = 1, fweights : NArray? = nil, aweights : NArray? = nil)
    raise ArgumentError.new("ddof must be nonnegative") if ddof < 0
    unless 1 <= ndim <= 2 && (other.nil? || 1 <= other.ndim <= 2)
      raise ArgumentError.new("cov expects vectors or matrices of observations")
    end
    observations = {% if T == Complex %}
                     other ? NArray.vstack([cast_to(Complex), other.cast_to(Complex)]) : NArray.vstack([self])
                   {% else %}
                     other ? NArray.vstack([to_f, other.to_f]) : NArray.vstack([to_f])
                   {% end %}

    length = observations.dimensions[1]
    frequency = fweights.try { |values| covariance_weights(values.to_f, length, true) }
    analytic = aweights.try { |values| covariance_weights(values.to_f, length, false) }
    weights = frequency && analytic ? frequency * analytic : frequency || analytic

    if weights
      total = weights.sum
      raise ArgumentError.new("Covariance weights must sum to a positive value") unless total > 0

      centered = observations - (observations * weights).sum(axis: -1, keepdims: true) / total
      normalization = total - ddof * (analytic ? (weights * analytic).sum / total : 1.0)
      centered.dot((centered * weights).transpose.conj) / {normalization, 0.0}.max
    else
      centered = observations - observations.mean(axis: -1, keepdims: true)
      centered.dot(centered.transpose.conj) / {observations.dimensions[1] - ddof, 0}.max
    end
  end

  private def covariance_weights(weights : NArray(Float64), length : Int32, integral : Bool)
    unless weights.dimensions == [length] && weights.elements.all? { |value| value.finite? && value >= 0 && (!integral || value == value.floor) }
      raise ArgumentError.new("Invalid covariance weights")
    end
    weights
  end

  # Returns the flat, row-major indices of diagonal *k* in a matrix of the given size.
  #
  # ```
  # NArray.diag_indices(2, 3, 1).to_a # => [1, 5]
  # ```
  def self.diag_indices(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    Layout.size([rows, cols])
    row, col, length = Layout.diagonal(rows, cols, k)
    values = ::Array(Int32).new(length) { |i| (row + i) * cols + col + i }
    NArray(Int32).from_storage([length], values)
  end

  # Returns the flat indices on and below diagonal *k* in a matrix of the given size.
  #
  # ```
  # NArray.tril_indices(2, 3).to_a # => [0, 3, 4]
  # ```
  def self.tril_indices(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    triangle_indices(rows, cols, k, upper: false)
  end

  # Returns the flat indices on and above diagonal *k* in a matrix of the given size.
  #
  # ```
  # NArray.triu_indices(2, 3).to_a # => [0, 1, 2, 4, 5]
  # ```
  def self.triu_indices(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    triangle_indices(rows, cols, k, upper: true)
  end

  private def self.triangle_indices(rows : Int32, cols : Int32, k : Int32, *, upper : Bool)
    Layout.size([rows, cols])
    values = [] of Int32
    rows.times do |row|
      pivot = row.to_i64 + k
      first = upper ? pivot.clamp(0, cols).to_i : 0
      last = upper ? cols : (pivot + 1).clamp(0, cols).to_i
      (first...last).each { |col| values << row * cols + col }
    end
    NArray(Int32).from_storage([values.size], values)
  end
end
