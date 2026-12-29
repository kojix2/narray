class NArray(T)
  private struct ReductionGroup(T, S)
    include Indexable(T)

    getter size : Int32

    def initialize(@data : S, @start : Int32, @size : Int32,
                   @stride : Int32, @offsets : ::Array(Int32)? = nil)
    end

    def unsafe_fetch(index : Int) : T
      offsets = @offsets
      @data[@start + (offsets ? offsets.unsafe_fetch(index) : index * @stride)]
    end

    def flat_index(index : Int32) : Int32
      offsets = @offsets
      @start + (offsets ? offsets[index] : index * @stride)
    end
  end

  # Sums all elements and returns a scalar. Pass `nan: true` to skip NaNs.
  #
  # ```
  # NArray(Int32)[1, 2, 3].sum # => 6
  # ```
  def sum(*, nan : Bool = false)
    source = elements
    {% if (T <= Int::Primitive || T == Float32 || T == Float64) && !T.union? %}
      unless nan
        return sum_contiguous(source.to_unsafe, source.size, typeof(sum_reduction(source, false)))
      end
    {% end %}
    sum_reduction(source, nan)
  end

  # Sums along *axis* and returns an array over the remaining axes.
  # Use `keepdims: true` to retain the reduced axis with size 1.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.sum(axis: 0, keepdims: true).to_a(Array(Array(Int64))) # => [[4_i64, 6_i64]]
  # ```
  def sum(*, axis : Int32, keepdims : Bool = false, nan : Bool = false)
    {% if (T <= Int::Primitive || T == Float32 || T == Float64) && !T.union? %}
      if ndim == 2 && !nan
        return sum_matrix(Layout.axis(axis, ndim), keepdims, typeof(sum_reduction(elements, false)))
      end
    {% end %}
    reduce_axis(axis, keepdims) { |group| sum_reduction(group, nan) }
  end

  private def sum_contiguous(input : Pointer(T), count : Int32, type : U.class) : U forall U
    total = U.zero
    {% if T <= Int::Primitive %}
      count.times { |i| total &+= U.new!(input[i]) }
    {% else %}
      count.times { |i| total += input[i] }
    {% end %}
    total
  end

  private def sum_matrix(axis : Int32, keepdims : Bool, type : U.class) : NArray(U) forall U
    rows, columns = @shape
    source = elements.to_unsafe

    if axis == 1
      shape = keepdims ? [rows, 1] : [rows]
      {% if T == Float32 || T == Float64 %}
        if rows >= 4 && columns >= 64
          storage = NArray(U).build_buffer(rows) do |output|
            sum_float_rows(source, output, rows, columns)
          end
          return NArray(U).from_storage(shape, storage)
        end
      {% end %}
      NArray(U).build(shape, rows) do |row|
        sum_contiguous(source + row * columns, columns, U)
      end
    else
      shape = keepdims ? [1, columns] : [columns]
      storage = NArray(U).build_buffer(columns) do |output|
        # Update every accumulator across a contiguous input row. Each
        # column still accumulates values in its original row order.
        columns.times { |column| output[column] = U.zero }
        rows.times do |row|
          input = source + row * columns
          {% if T <= Int::Primitive %}
            columns.times { |column| output[column] &+= U.new!(input[column]) }
          {% else %}
            columns.times { |column| output[column] += input[column] }
          {% end %}
        end
      end
      NArray(U).from_storage(shape, storage)
    end
  end

  # Accumulate neighboring rows independently while preserving the order of
  # the additions in each row.
  private def sum_float_rows(input : Pointer(T), output : Pointer(U), rows : Int32, columns : Int32) : Nil forall U
    row = 0
    while row <= rows - 4
      {% for i in 0..3 %}
        input_{{ i }} = input + (row + {{ i }}) * columns
        sum_{{ i }} = U.zero
      {% end %}
      columns.times do |column|
        {% for i in 0..3 %}
          sum_{{ i }} += input_{{ i }}[column]
        {% end %}
      end
      {% for i in 0..3 %}
        output[row + {{ i }}] = sum_{{ i }}
      {% end %}
      row += 4
    end
    while row < rows
      output[row] = sum_contiguous(input + row * columns, columns, U)
      row += 1
    end
  end

  # Multiplies all elements. An empty array has product one.
  #
  # ```
  # NArray(Int32)[2, 3, 4].prod # => 24
  # ```
  def prod(*, nan : Bool = false)
    prod_values(elements, nan)
  end

  # Returns the arithmetic mean across all elements as a scalar.
  # Pass `nan: true` to skip NaNs.
  #
  # ```
  # NArray(Float64)[1, 3, 5].mean # => 3.0
  # ```
  def mean(*, nan : Bool = false)
    values = elements
    {% if [Int8, UInt8, Int16, UInt16, Int32, UInt32].includes?(T) %}
      # If every partial sum fits in the 53-bit Float64 significand,
      # integer accumulation has exactly the same rounding behavior.
      magnitude_bits = sizeof(T) * 8 - {{ T <= Int::Signed ? 1 : 0 }}
      if values.size.to_i64 <= (1_i64 << (53 - magnitude_bits))
        total = sum_contiguous(values.to_unsafe, values.size, Int64)
        return total.to_f64 / values.size
      end
    {% end %}
    mean_values(values, nan)
  end

  # Uses Kahan compensation when summing floating-point values, which can reduce rounding error.
  #
  # ```
  # a = NArray(Float64)[1.0e16, 1.0, 1.0, -1.0e16]
  # a.kahan_sum # => 2.0
  # ```
  def kahan_sum(*, nan : Bool = false)
    kahan_sum_values(elements, nan)
  end

  # Returns variance with a denominator of the number of observations minus *ddof*.
  #
  # ```
  # NArray(Float64)[1, 3].var # => 2.0
  # ```
  def var(*, ddof : Int32 = 1, nan : Bool = false) : Float64
    variance(elements, ddof, nan)
  end

  # Returns the square root of the variance. The default *ddof* of one gives the sample standard deviation.
  #
  # ```
  # NArray(Float64)[0, 2, 4].stddev # => 2.0
  # ```
  def stddev(*, ddof : Int32 = 1, nan : Bool = false) : Float64
    ::Math.sqrt(var(ddof: ddof, nan: nan))
  end

  # Population standard deviation.
  #
  # ```
  # NArray(Float64)[1, 3].std # => 1.0
  # ```
  def std(*, nan : Bool = false) : Float64
    stddev(ddof: 0, nan: nan)
  end

  # Returns the square root of the mean squared magnitude of the elements.
  #
  # ```
  # NArray(Float64)[-3, 3].rms # => 3.0
  # ```
  def rms(*, nan : Bool = false) : Float64
    rms_values(elements, nan)
  end

  {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
    @[TargetFeature("+avx2")]
    private def primitive_minmax_avx2(values : Slice(T)) : Tuple(T, T)
      primitive_minmax(values)
    end

    @[TargetFeature("+avx2")]
    private def primitive_min_avx2(values : Slice(T)) : T
      \{% if T <= Int::Primitive %}
        input = values.to_unsafe
        best = input[0]
        values.size.times do |i|
          value = input[i]
          best = value if value < best
        end
        best
      \{% else %}
        primitive_extremum(values) { |value, best| value < best }
      \{% end %}
    end

    @[TargetFeature("+avx2")]
    private def primitive_max_avx2(values : Slice(T)) : T
      \{% if T <= Int::Primitive %}
        input = values.to_unsafe
        best = input[0]
        values.size.times do |i|
          value = input[i]
          best = value if value > best
        end
        best
      \{% else %}
        primitive_extremum(values) { |value, best| value > best }
      \{% end %}
    end
  {% end %}

  # Returns the smallest element.
  #
  # ```
  # NArray(Int32)[7, -1, 3].min # => -1
  # ```
  def min(*, nan : Bool = false) : T
    source = elements
    {% if (T <= Int::Primitive || T == Float32 || T == Float64) && !T.union? %}
      {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 &&
              [Int32, Int64, UInt32, UInt64, Float32, Float64].includes?(T) %}
        return primitive_min_avx2(source) if !nan && source.size >= 128 && CpuFeatures::AVX2
      {% end %}
      return primitive_extremum(source) { |value, best| value < best } unless nan
    {% end %}
    source[extremum_index(source, false, nan)]
  end

  # Returns the largest element.
  #
  # ```
  # NArray(Int32)[7, -1, 3].max # => 7
  # ```
  def max(*, nan : Bool = false) : T
    source = elements
    {% if (T <= Int::Primitive || T == Float32 || T == Float64) && !T.union? %}
      {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 &&
              [Int32, Int64, UInt32, UInt64, Float32, Float64].includes?(T) %}
        return primitive_max_avx2(source) if !nan && source.size >= 128 && CpuFeatures::AVX2
      {% end %}
      return primitive_extremum(source) { |value, best| value > best } unless nan
    {% end %}
    source[extremum_index(source, true, nan)]
  end

  # Returns the smallest and largest elements as a tuple.
  #
  # ```
  # NArray(Int32)[7, -1, 3].minmax # => {-1, 7}
  # ```
  def minmax(*, nan : Bool = false) : Tuple(T, T)
    {% if T == Int32 || T == UInt32 || T == Float32 || T == Float64 %}
      unless nan
        source = elements
        {% if flag?(:linux) && flag?(:x86_64) && compare_versions(Crystal::VERSION, "1.20.0") >= 0 %}
          return primitive_minmax_avx2(source) if source.size >= 128 && CpuFeatures::AVX2
        {% end %}
        return primitive_minmax(source)
      end
    {% end %}
    {min(nan: nan), max(nan: nan)}
  end

  # Returns the difference between the largest and smallest elements.
  #
  # ```
  # NArray(Int32)[7, -1, 3].ptp # => 8
  # ```
  def ptp(*, nan : Bool = false) : T
    low, high = minmax(nan: nan)
    high - low
  end

  # Returns the flat index of the first smallest element.
  #
  # ```
  # NArray(Int32)[7, -1, -1].argmin # => 1
  # ```
  def argmin(*, nan : Bool = false) : Int32
    extremum_index(elements, false, nan)
  end

  # Returns the flat index of the first largest element.
  #
  # ```
  # NArray(Int32)[1, 7, 7].argmax # => 1
  # ```
  def argmax(*, nan : Bool = false) : Int32
    extremum_index(elements, true, nan)
  end

  # Returns the flat index of the smallest element, like `#argmin`.
  #
  # ```
  # NArray(Int32)[7, -1, 3].min_index # => 1
  # ```
  def min_index(*, nan : Bool = false) : Int32
    argmin(nan: nan)
  end

  # Returns the flat index of the largest element, like `#argmax`.
  #
  # ```
  # NArray(Int32)[2, 7, 3].max_index # => 1
  # ```
  def max_index(*, nan : Bool = false) : Int32
    argmax(nan: nan)
  end

  # Returns percentile *q* on a scale from 0 to 100, with linear interpolation between adjacent values.
  #
  # ```
  # NArray(Float64)[0, 10, 20].percentile(25) # => 5.0
  # ```
  def percentile(q : Number, *, nan : Bool = false) : Float64
    percentile_values(elements, percentile_fraction(q), nan)
  end

  # Returns the median in the element type, averaging the middle pair for an even count.
  # NaNs are skipped by default. Pass `nan: true` to propagate them.
  #
  # ```
  # NArray(Float64)[7, 1, 3, 5].median # => 4.0
  # a = NArray(Float64)[1.0, Float64::NAN, 3.0]
  # a.median                 # => 2.0
  # a.median(nan: true).nan? # => true
  # ```
  def median(*, nan : Bool = false) : T
    median_values(elements, nan)
  end

  {% for method, expression in {
                                 sum:       "sum_reduction(group, nan)",
                                 prod:      "prod_values(group, nan)",
                                 mean:      "mean_values(group, nan)",
                                 kahan_sum: "kahan_sum_values(group, nan)",
                                 rms:       "rms_values(group, nan)",
                                 min:       "group[extremum_index(group, false, nan)]",
                                 max:       "group[extremum_index(group, true, nan)]",
                                 ptp:       "group[extremum_index(group, true, nan)] - group[extremum_index(group, false, nan)]",
                                 argmin:    "extremum_index(group, false, nan)",
                                 argmax:    "extremum_index(group, true, nan)",
                                 min_index: "group.flat_index(extremum_index(group, false, nan))",
                                 max_index: "group.flat_index(extremum_index(group, true, nan))",
                                 median:    "median_values(group, nan)",
                               } %}
    {% description, result = {
         sum:       {"Sums the values".id, "[4.0, 6.0]".id},
         prod:      {"Multiplies the values".id, "[3.0, 8.0]".id},
         mean:      {"Computes the arithmetic mean".id, "[2.0, 3.0]".id},
         kahan_sum: {"Sums the values with Kahan compensation".id, "[4.0, 6.0]".id},
         rms:       {"Computes the root mean square".id, "[Math.sqrt(5), Math.sqrt(10)]".id},
         min:       {"Finds the smallest value".id, "[1.0, 2.0]".id},
         max:       {"Finds the largest value".id, "[3.0, 4.0]".id},
         ptp:       {"Subtracts the smallest value from the largest".id, "[2.0, 2.0]".id},
         argmin:    {"Finds the group-relative index of the first smallest value".id, "[1, 1]".id},
         argmax:    {"Finds the group-relative index of the first largest value".id, "[0, 0]".id},
         min_index: {"Finds the flat array index of the first smallest value".id, "[1, 3]".id},
         max_index: {"Finds the flat array index of the first largest value".id, "[0, 2]".id},
         median:    {"Computes the median".id, "[2.0, 3.0]".id},
       }[method] %}
    # {{ description }} for each group along *axis*.
    {% if method == :median %}
      # NaNs are skipped by default. Pass `nan: true` to propagate them within a group.
    {% end %}
    #
    # ```crystal
    # a = NArray(Float64)[[3, 1], [4, 2]]
    # a.{{ method.id }}(axis: 1).to_a # => {{ result }}
    # ```
    def {{ method.id }}(*, axis, keepdims : Bool = false, nan : Bool = false)
      reduce_axis(axis, keepdims) { |group| {{ expression.id }} }
    end
  {% end %}

  # Returns the minima and maxima along *axis* as a pair of arrays.
  #
  # ```
  # a = NArray(Int32)[[1, 3], [6, 2]]
  # low, high = a.minmax(axis: 1)
  # low.to_a  # => [1, 2]
  # high.to_a # => [3, 6]
  # ```
  def minmax(*, axis, keepdims : Bool = false, nan : Bool = false)
    {min(axis: axis, keepdims: keepdims, nan: nan), max(axis: axis, keepdims: keepdims, nan: nan)}
  end

  # Computes variance for each group along *axis*.
  #
  # ```
  # a = NArray(Float64)[[1, 3], [2, 6]]
  # a.var(axis: 1).to_a # => [2.0, 8.0]
  # ```
  def var(*, axis, keepdims : Bool = false, ddof : Int32 = 1, nan : Bool = false)
    reduce_axis(axis, keepdims) { |group| variance(group, ddof, nan) }
  end

  # Computes the standard deviation along *axis*, for a sample by default.
  #
  # ```
  # a = NArray(Float64)[[1, 3], [2, 6]]
  # a.stddev(axis: 1, ddof: 0).to_a # => [1.0, 2.0]
  # ```
  def stddev(*, axis, keepdims : Bool = false, ddof : Int32 = 1, nan : Bool = false)
    reduce_axis(axis, keepdims) { |group| ::Math.sqrt(variance(group, ddof, nan)) }
  end

  # Computes the population standard deviation along *axis*.
  #
  # ```
  # a = NArray(Float64)[[1, 3], [2, 6]]
  # a.std(axis: 1).to_a # => [1.0, 2.0]
  # ```
  def std(*, axis, keepdims : Bool = false, nan : Bool = false)
    stddev(axis: axis, keepdims: keepdims, ddof: 0, nan: nan)
  end

  # Computes percentile *q* independently for each group along *axis*.
  #
  # ```
  # a = NArray(Float64)[[0, 10], [20, 40]]
  # a.percentile(50, axis: 1).to_a # => [5.0, 30.0]
  # ```
  def percentile(q : Number, *, axis, keepdims : Bool = false, nan : Bool = false)
    fraction = percentile_fraction(q)
    reduce_axis(axis, keepdims) { |group| percentile_values(group, fraction, nan) }
  end

  # Computes running sums. Without an axis, the accumulation follows row-major order through the whole array.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.cumsum(axis: 1).to_a # => [1, 3, 3, 7]
  # a.cumsum.to_a          # => [1, 3, 6, 10]
  # ```
  def cumsum(*, axis : Int32? = nil, nan : Bool = false)
    {% if T <= Int::Primitive && T.union? %}
      type = promoted_integer_type({{ T.union_types }})
      map { |value| type.new!(value) }.cumsum(axis: axis, nan: nan)
    {% else %}
      cumulative(axis, T.zero, nan) { |acc, value| element_add(acc, value) }
    {% end %}
  end

  # Computes running products, restarting at each group along *axis* when supplied.
  #
  # ```
  # a = NArray(Int32)[[1, 2], [3, 4]]
  # a.cumprod(axis: 0).to_a # => [1, 2, 3, 8]
  # ```
  def cumprod(*, axis : Int32? = nil, nan : Bool = false)
    {% if T <= Int::Primitive && T.union? %}
      type = promoted_integer_type({{ T.union_types }})
      map { |value| type.new!(value) }.cumprod(axis: axis, nan: nan)
    {% else %}
      cumulative(axis, T.new(1), nan) { |acc, value| element_multiply(acc, value) }
    {% end %}
  end

  # Sorts values in ascending order. With an axis, each group is sorted separately.
  #
  # ```
  # a = NArray(Int32)[[4, 1], [2, 3]]
  # a.sort(axis: 1).to_a # => [1, 4, 2, 3]
  # a.sort.to_a          # => [1, 2, 3, 4]
  # ```
  def sort(*, axis : Int32? = nil) : NArray(T)
    {% if (T <= Int::Primitive && !T.union? && T != Int128 && T != UInt128) || T == Float32 || T == Float64 %}
      if axis.nil? || Layout.axis(axis, ndim) == ndim - 1
        return sort_contiguous_runs(axis ? @shape.last : size)
      end
    {% end %}
    return NArray(T).from_storage(@shape.dup, data.sort! { |a, b| compare_values(a, b) }) unless axis
    each_axis_group(axis, T) { |group| group.to_a.sort { |a, b| compare_values(a, b) } }
  end

  # Returns the flat source indices of the sorted values, including when sorting along an axis.
  #
  # ```
  # a = NArray(Int32)[[4, 1], [3, 2]]
  # a.sort_index(axis: 1).to_a # => [1, 0, 3, 2]
  # ```
  def sort_index(*, axis : Int32? = nil) : NArray(Int32)
    unless axis
      indices = (0...size).to_a
      indices.sort! { |a, b| compare_values(elements[a], elements[b]) }
      return NArray(Int32).from_storage(@shape.dup, indices)
    end
    each_axis_group(axis, Int32) do |group|
      sorted_indices(group).map { |i| group.flat_index(i) }
    end
  end

  # Returns the group-relative indices that sort values along *axis*. Ties retain their original order.
  #
  # ```
  # a = NArray(Int32)[[4, 1], [3, 2]]
  # a.argsort.to_a # => [1, 0, 1, 0]
  # ```
  def argsort(*, axis : Int32 = -1) : NArray(Int32)
    each_axis_group(axis, Int32) { |group| sorted_indices(group) }
  end

  private def sorted_indices(group)
    (0...group.size).to_a.sort! do |a, b|
      comparison = compare_values(group[a], group[b])
      comparison == 0 ? a <=> b : comparison
    end
  end

  private def compare_values(a : T, b : T) : Int32
    return nan_value?(b) ? 0 : 1 if nan_value?(a)
    return -1 if nan_value?(b)
    (a <=> b) || raise ArgumentError.new("Values are not comparable")
  end

  private def nan_value?(value : T) : Bool
    {% if T <= Float %}
      value.nan?
    {% elsif T == Complex %}
      value.real.nan? || value.imag.nan?
    {% else %}
      false
    {% end %}
  end

  private def sum_reduction(values, nan : Bool)
    {% if T <= Int::Primitive %}
      reduce_fixed_integers(values, 0) { |sum, value| sum &+ value }
    {% else %}
      sum_values(values, nan)
    {% end %}
  end

  protected def sum_values(values, nan : Bool)
    {% if T == Bool %}
      values.count(true)
    {% else %}
      return values.sum unless nan
      values.reduce(T.zero) { |sum, value| nan_value?(value) ? sum : sum + value }
    {% end %}
  end

  private def prod_values(values, nan : Bool)
    {% if T <= Int::Primitive %}
      reduce_fixed_integers(values, 1) { |prod, value| prod &* value }
    {% else %}
      values.reduce(T.new(1)) { |prod, value| nan && nan_value?(value) ? prod : prod * value }
    {% end %}
  end

  # Numo accumulates in 64 bits. Keep the full width of a Crystal 128-bit input.
  private def reduce_fixed_integers(values, initial : Int32, &)
    type = {% if T <= Int::Unsigned %}
             promoted_integer_type({{ T.union_types + [UInt64] }})
           {% else %}
             promoted_integer_type({{ T.union_types + [Int64] }})
           {% end %}
    values.reduce(type.new(initial)) { |acc, value| yield acc, type.new!(value) }
  end

  private def mean_values(values, nan : Bool)
    count = 0
    initial = {% if T == Complex %} Complex.zero {% else %} 0.0 {% end %}
    sum = values.reduce(initial) do |acc, value|
      next acc if nan && nan_value?(value)
      count += 1
      {% if T == Bool %}
        acc + (value ? 1 : 0)
      {% elsif T == Complex %}
        acc + value
      {% else %}
        acc + value.to_f64
      {% end %}
    end
    sum / count
  end

  private def kahan_sum_values(values, nan : Bool)
    {% if T <= Int || T == Bool %}
      sum_values(values, nan)
    {% else %}
      sum = T.zero
      correction = T.zero
      values.each do |value|
        next if nan && nan_value?(value)
        adjusted = value - correction
        total = sum + adjusted
        correction = (total - sum) - adjusted
        sum = total
      end
      sum
    {% end %}
  end

  private def squared_magnitude(value)
    {% if T == Complex %}
      value.abs2
    {% elsif T == Bool %}
      value.is_a?(Bool) ? (value ? 1.0 : 0.0) : value * value
    {% else %}
      x = value.to_f64
      x * x
    {% end %}
  end

  private def variance(values, ddof : Int32, nan : Bool) : Float64
    raise ArgumentError.new("ddof must be nonnegative") if ddof < 0
    average = mean_values(values, nan)
    count = 0
    squares = values.reduce(0.0) do |sum, value|
      next sum if nan && nan_value?(value)
      count += 1
      {% if T == Bool %}
        sum + squared_magnitude((value ? 1.0 : 0.0) - average)
      {% else %}
        sum + squared_magnitude(value - average)
      {% end %}
    end
    count <= ddof ? Float64::NAN : squares / (count - ddof)
  end

  private def rms_values(values, nan : Bool)
    count = 0
    squares = values.reduce(0.0) do |sum, value|
      next sum if nan && nan_value?(value)
      count += 1
      sum + squared_magnitude(value)
    end
    ::Math.sqrt(squares / count)
  end

  # Process two NEON vectors per iteration. Both accumulators start with
  # the first non-NaN value. Adding zero quiets signaling NaNs so FMINNM
  # and FMAXNM ignore them too. The caller restores the first zero's sign.
  @[AlwaysInline]
  private def minmax_neon(first : Pointer(T), limit : Pointer(T), lows : Pointer(T), highs : Pointer(T))
    {% if flag?(:darwin) && flag?(:aarch64) %}
      {% suffix = T == Float32 ? "4s" : "2d" %}
      asm("ldp q0, q1, [$0]
           ldp q2, q3, [$1]
           mov x9, $2
           movi.16b v6, #0
           1:
           ldp q4, q5, [x9], #32
           fadd.{{ suffix.id }} v4, v4, v6
           fadd.{{ suffix.id }} v5, v5, v6
           fminnm.{{ suffix.id }} v0, v0, v4
           fminnm.{{ suffix.id }} v1, v1, v5
           fmaxnm.{{ suffix.id }} v2, v2, v4
           fmaxnm.{{ suffix.id }} v3, v3, v5
           cmp x9, $3
           b.lo 1b
           stp q0, q1, [$0]
           stp q2, q3, [$1]"
          : : "r"(lows), "r"(highs), "r"(first), "r"(limit)
          : "x9", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "memory", "cc" : "volatile")
    {% end %}
  end

  @[AlwaysInline]
  private def primitive_minmax(values : Slice(T)) : Tuple(T, T)
    count = values.size
    raise Enumerable::EmptyError.new if count == 0
    input = values.to_unsafe
    low = high = input[0]
    {% if T <= Float %}
      i = 1
      while low.nan?
        return {input[0], input[0]} if i == count
        low = high = input[i]
        i += 1
      end

      {% neon = flag?(:darwin) && flag?(:aarch64) %}
      {% width = neon && T == Float64 ? 4 : 8 %}
      lows = StaticArray(T, {{ width }}).new(low)
      highs = StaticArray(T, {{ width }}).new(high)
      {% if neon %}
        blocks = (count - i) // {{ width }}
        if blocks > 0
          first = input + i
          i += blocks * {{ width }}
          minmax_neon(first, input + i, lows.to_unsafe, highs.to_unsafe)
        end
      {% else %}
        while i <= count - {{ width }}
          {% for lane in 0...width %}
            value = input[i + {{ lane }}]
            lows[{{ lane }}] = value if value < lows[{{ lane }}]
            highs[{{ lane }}] = value if value > highs[{{ lane }}]
          {% end %}
          i += {{ width }}
        end
      {% end %}
      lows.each { |value| low = value if value < low }
      highs.each { |value| high = value if value > high }
      while i < count
        value = input[i]
        low = value if value < low
        high = value if value > high
        i += 1
      end

      # Lane order can reverse tied zeros. Restore the first sign if needed.
      if low.zero? || high.zero?
        count.times do |index|
          value = input[index]
          next unless value.zero?
          low = value if low.zero?
          high = value if high.zero?
          break
        end
      end
    {% else %}
      count.times do |index|
        value = input[index]
        low = value if value < low
        high = value if value > high
      end
    {% end %}
    {low, high}
  end

  private def primitive_extremum(values : Slice(T), & : T, T -> Bool) : T
    count = values.size
    raise Enumerable::EmptyError.new if count == 0
    input = values.to_unsafe
    first = input[0]
    i = 1

    {% if T <= Float %}
      while first.nan?
        return input[0] if i == count
        first = input[i]
        i += 1
      end
    {% end %}

    best = first
    {% if T <= Float || T == Int64 || T == UInt64 %}
      # Independent accumulators keep comparisons from waiting on one another.
      {% width = T == Float32 ? 8 : 4 %}
      lanes = StaticArray(T, {{ width }}).new(first)
      while i <= count - {{ width }}
        {% for lane in 0...width %}
          value = input[i + {{ lane }}]
          lanes[{{ lane }}] = value if yield value, lanes[{{ lane }}]
        {% end %}
        i += {{ width }}
      end
      lanes.each { |value| best = value if yield value, best }
    {% end %}
    while i < count
      value = input[i]
      best = value if yield value, best
      i += 1
    end

    {% if T <= Float %}
      # The index-based reduction kept the sign of the first tied zero.
      if best.zero?
        count.times do |index|
          value = input[index]
          return value if value.zero?
        end
      end
    {% end %}
    best
  end

  private def extremum_index(values, maximum : Bool, nan : Bool) : Int32
    raise Enumerable::EmptyError.new if values.empty?
    best = 0
    values.each_with_index do |value, i|
      if nan_value?(value)
        return i if nan
        next
      end
      previous = values[best]
      best = i if nan_value?(previous) || (maximum ? value > previous : value < previous)
    end
    best
  end

  private def percentile_fraction(q : Number) : Float64
    raise ArgumentError.new("Percentile must be between 0 and 100") unless 0 <= q <= 100
    q.to_f64 / 100
  end

  private def percentile_values(values, fraction : Float64, nan : Bool) : Float64
    sorted = [] of Float64
    values.each do |value|
      x = value.to_f64
      if x.nan?
        return x unless nan
      else
        sorted << x
      end
    end
    return Float64::NAN if sorted.empty?
    sorted.sort!
    position = (sorted.size - 1) * fraction
    lower = position.floor.to_i
    upper = position.ceil.to_i
    a, b = sorted[lower], sorted[upper]
    weight = position - lower
    a == b ? a : a * (1.0 - weight) + b * weight
  end

  private def median_values(values, nan : Bool) : T
    sorted = values.reject do |value|
      is_nan = nan_value?(value)
      return value if is_nan && nan
      is_nan
    end.sort!
    if sorted.empty?
      {% if T <= Float %}
        return T::NAN
      {% else %}
        raise Enumerable::EmptyError.new
      {% end %}
    end
    mid = sorted.size // 2
    return sorted[mid] if sorted.size.odd?
    low, high = sorted[mid - 1], sorted[mid]
    {% if T <= Int %}
      # Compute the midpoint without overflowing the element type.
      floor = (low & high) + ((low ^ high) >> 1)
      floor < 0 && (low ^ high).odd? ? floor + T.new(1) : floor
    {% else %}
      low == high ? low : low / T.new(2) + high / T.new(2)
    {% end %}
  end

  protected def reduce_axis(axis, keepdims : Bool, &)
    reduce_axis_values(elements, axis, keepdims) { |group| yield group }
  end

  private def reduce_axis_values(source : S, axis, keepdims : Bool, & : ReductionGroup(T, S) -> U) : NArray(U) forall S, U
    axes = axis.is_a?(Int32) ? [axis] : axis.to_a
    axes = axes.map { |dim| Layout.axis(dim, ndim) }.uniq!.sort!
    outer_axes = (0...ndim).reject { |dim| axes.includes?(dim) }
    outer_shape = outer_axes.map { |dim| @shape[dim] }
    outer_size = Layout.size(outer_shape)
    dimensions = keepdims ? @shape.map_with_index { |length, i| axes.includes?(i) ? 1 : length } : outer_shape
    output = ::Array(U).new(outer_size)

    if outer_size > 0
      strides = empty? ? ::Array(Int32).new(ndim, 0) : Layout.strides(@shape)
      inner_shape = axes.map { |dim| @shape[dim] }
      inner_size = Layout.size(inner_shape)
      inner_stride = axes.size == 1 ? strides[axes.first] : 1
      offsets = nil
      if axes.size > 1 && axes != (axes.first...ndim).to_a && inner_size > 0
        offsets = ::Array(Int32).new(inner_size)
        Layout.each_offset(inner_shape, axes.map { |dim| strides[dim] }) { |_, offset| offsets << offset }
      end
      Layout.each_offset(outer_shape, outer_axes.map { |dim| strides[dim] }) do |_, start|
        output << yield ReductionGroup(T, S).new(source, start, inner_size, inner_stride, offsets)
      end
    end
    NArray(U).from_storage(dimensions, output)
  end

  private def each_axis_group(axis : Int32, type : U.class, &) forall U
    each_axis_group_values(elements, axis, type) { |group| yield group }
  end

  private def each_axis_group_values(source : S, axis : Int32, type : U.class, & : ReductionGroup(T, S) -> ::Array(U)) : NArray(U) forall S, U
    axis = Layout.axis(axis, ndim)
    length = @shape[axis]
    return NArray(U).from_storage(@shape.dup, [] of U) if empty?
    stride = @shape[(axis + 1)..].product
    width = length * stride
    initial = {% if U == T %} elements.first {% else %} U.zero {% end %}
    output = ::Array(U).new(size, initial)
    (size // width).times do |block|
      stride.times do |i|
        start = block * width + i
        group = yield ReductionGroup(T, S).new(source, start, length, stride)
        group.each_with_index { |value, j| output[start + j * stride] = value }
      end
    end
    NArray(U).from_storage(@shape.dup, output)
  end

  private def cumulative(axis : Int32?, initial : T, nan : Bool, &) : NArray(T)
    {% if (T <= Int::Primitive || T == Float32 || T == Float64) && !T.union? %}
      return cumulative_primitive(axis, initial) { |acc, value| yield acc, value } unless nan
    {% end %}
    if axis.nil?
      result = cumulative_values(elements, initial, nan) { |acc, value| yield acc, value }
      return NArray(T).from_storage(@shape.dup, result)
    end
    each_axis_group(axis, T) do |group|
      cumulative_values(group, initial, nan) { |acc, value| yield acc, value }
    end
  end

  private def cumulative_primitive(axis : Int32?, initial : T, &) : NArray(T)
    count = size
    if axis
      axis = Layout.axis(axis, ndim)
      length = @shape[axis]
      stride = @shape[(axis + 1)..].product
    else
      length = count
      stride = 1
    end

    source = elements.to_unsafe
    output = NArray(T).build_buffer(count) do |target|
      if stride == 1
        (count // length).times do |row|
          input = source + row * length
          result = target + row * length
          total = initial
          length.times do |i|
            total = yield total, input[i]
            result[i] = total
          end
        end
      else
        block_size = length * stride
        (count // block_size).times do |block|
          input = source + block * block_size
          result = target + block * block_size
          stride.times { |i| result[i] = yield initial, input[i] }
          (length - 1).times do |step|
            from = input + (step + 1) * stride
            previous = result + step * stride
            current = previous + stride
            stride.times { |i| current[i] = yield previous[i], from[i] }
          end
        end
      end
    end
    NArray(T).from_storage(@shape.dup, output)
  end

  private def cumulative_values(values, initial : T, nan : Bool, &)
    acc = initial
    started = false
    values.map do |value|
      if nan && nan_value?(value)
        started ? acc : value
      else
        started = true
        acc = yield acc, value
      end
    end
  end
end
