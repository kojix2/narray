class NArray(T)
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

  def trace(offset : Int32 = 0, axis : Tuple(Int32, Int32) | ::Array(Int32) = {-2, -1}, *, nan : Bool = false)
    diagonal(offset, axis).sum(axis: -1, nan: nan)
  end

  {% for name, comparison in {tril: ">=", triu: "<="} %}
    def {{ name.id }}(k : Int32 = 0) : NArray(T)
      copy.{{ (name.stringify + "!").id }}(k)
    end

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

  def self.diag_indices(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    Layout.size([rows, cols])
    row, col, length = Layout.diagonal(rows, cols, k)
    values = ::Array(Int32).new(length) { |i| (row + i) * cols + col + i }
    NArray(Int32).from_storage([length], values)
  end

  def self.tril_indices(rows : Int32, cols : Int32 = rows, k : Int32 = 0)
    triangle_indices(rows, cols, k, upper: false)
  end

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
