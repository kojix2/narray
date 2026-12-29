class NArray(T)
  # Returns the flat positions at which the boolean mask is true.
  #
  # ```
  # NArray(Bool)[false, true, false, true].where.to_a # => [1, 3]
  # ```
  def where : NArray(Int32)
    indices = [] of Int32
    elements.each_with_index { |value, index| indices << index if value == true }
    NArray(Int32).from_storage([indices.size], indices)
  end

  # Returns the flat positions of the true and false entries, in that order.
  #
  # ```
  # yes, no = NArray(Bool)[false, true, false, true].where2
  # yes.to_a # => [1, 3]
  # no.to_a  # => [0, 2]
  # ```
  def where2 : Tuple(NArray(Int32), NArray(Int32))
    matched = [] of Int32
    unmatched = [] of Int32
    elements.each_with_index do |value, index|
      (value == true ? matched : unmatched) << index
    end
    {NArray(Int32).from_storage([matched.size], matched), NArray(Int32).from_storage([unmatched.size], unmatched)}
  end

  # Counts true values in a boolean array or all elements in other array types.
  #
  # ```
  # NArray(Bool)[true, false, true].count # => 2
  # NArray(Int32)[1, 0, 2].count          # => 3
  # ```
  def count : Int32
    {% if T == Bool %}
      count_true
    {% else %}
      size
    {% end %}
  end

  # Counts occurrences of the given boolean value.
  #
  # ```
  # mask = NArray(Bool)[true, false, true, false]
  # mask.count(false) # => 2
  # ```
  def count(value : Bool) : Int32
    {% if T == Bool %}
      if projection = @buffer.projection
        # Follow the logical selection without materializing the view.
        return projection.size.times.count { |index| projection.unsafe_fetch(index) == value }
      end
      elements.count(value)
    {% else %}
      super
    {% end %}
  end

  # Counts true entries in the array.
  #
  # ```
  # NArray(Bool)[true, true, false].count_true # => 2
  # ```
  def count_true : Int32
    elements.count(true)
  end

  # Counts false entries in the array.
  #
  # ```
  # NArray(Bool)[true, true, false].count_false # => 1
  # ```
  def count_false : Int32
    elements.count(false)
  end

  # Counts true entries, like `#count_true`.
  #
  # ```
  # NArray(Bool)[true, false, true].count_1 # => 2
  # ```
  def count_1 : Int32
    count_true
  end

  # Counts false entries, like `#count_false`.
  #
  # ```
  # NArray(Bool)[true, false, true].count_0 # => 1
  # ```
  def count_0 : Int32
    count_false
  end

  {% for method, expression in {
                                 count:       "group.count(true)",
                                 count_true:  "group.count(true)",
                                 count_false: "group.count(false)",
                                 count_1:     "group.count(true)",
                                 count_0:     "group.count(false)",
                                 all?:        "!group.empty? && group.all? { |value| value == true }",
                                 any?:        "group.any? { |value| value == true }",
                                 none?:       "group.none? { |value| value == true }",
                               } %}
    {% description, result = {
         count:       {"Counts true values".id, "[2, 1]".id},
         count_true:  {"Counts true values".id, "[2, 1]".id},
         count_false: {"Counts false values".id, "[0, 1]".id},
         count_1:     {"Counts true values".id, "[2, 1]".id},
         count_0:     {"Counts false values".id, "[0, 1]".id},
         all?:        {"Tests whether every value in each nonempty group is true".id, "[true, false]".id},
         any?:        {"Tests whether each group includes a true value".id, "[true, true]".id},
         none?:       {"Tests whether each group contains no true values".id, "[false, false]".id},
       }[method] %}
    # {{ description }} along the selected *axis*.
    #
    # ```crystal
    # mask = NArray(Bool)[[true, true], [false, true]]
    # mask.{{ method.id }}(axis: 1).to_a # => {{ result }}
    # ```
    def {{ method.id }}(*, axis, keepdims : Bool = false)
      reduce_axis(axis, keepdims) { |group| {{ expression.id }} }
    end
  {% end %}

  def all?
    {% if T == Bool %}
      !empty? && elements.all?
    {% else %}
      elements.all?
    {% end %}
  end

  # Selects elements from *values* using this boolean array as a mask. Both arrays must have the same shape.
  #
  # ```
  # mask = NArray(Bool)[true, false, true]
  # mask.mask(NArray(Int32)[10, 20, 30]).to_a # => [10, 30]
  # ```
  def mask(values : NArray(U)) : NArray(U) forall U
    {% if T == Bool %}
      values.mask(self)
    {% else %}
      raise ArgumentError.new("Expected a boolean mask")
    {% end %}
  end

  # Counts occurrences of nonnegative integer indices. `minlength:` sets a minimum number of bins.
  #
  # ```
  # NArray(Int32)[0, 2, 2].bincount(minlength: 4).to_a # => [1_u32, 0_u32, 2_u32, 0_u32]
  # ```
  def bincount(*, minlength : Int32 = 0) : NArray(UInt32)
    bins = bincount_bins(minlength)
    dimensions, stride = bincount_dimensions(bins)
    output = NArray(UInt32).zeros(dimensions)
    elements.each_with_index { |value, i| output.elements[i // stride * bins + value.to_i] += 1_u32 }
    output
  end

  # Sums the weights at each nonnegative integer index. Weights broadcast to the receiver's shape.
  #
  # ```
  # indices = NArray(Int32)[0, 2, 2]
  # weights = NArray(Float64)[0.5, 1.0, 1.5]
  # indices.bincount(weights).to_a # => [0.5, 0.0, 2.5]
  # ```
  def bincount(weights : NArray(U), *, minlength : Int32 = 0) : NArray(Float64) forall U
    weights = weights.broadcast_to(@shape)
    bins = bincount_bins(minlength)
    dimensions, stride = bincount_dimensions(bins)
    output = NArray(Float64).zeros(dimensions)
    elements.each_with_index { |value, i| output.elements[i // stride * bins + value.to_i] += weights.elements[i].to_f64 }
    output
  end

  private def bincount_bins(minlength : Int32) : Int32
    raise ArgumentError.new("minlength must be nonnegative") if minlength < 0
    return minlength if empty?
    if elements.any? { |value| value < 0 || value >= Int32::MAX || value != value.to_i }
      raise ArgumentError.new("Bin indices must be nonnegative integers smaller than Int32::MAX")
    end
    {minlength, elements.max.to_i + 1}.max
  end

  private def bincount_dimensions(bins : Int32)
    {@shape[...-1] + [bins], @shape.last? || 1}
  end

  # Structural equality for callers that need a single boolean.
  #
  # ```
  # a = NArray(Int32)[1, 2]
  # a.same_values?(NArray(Float64)[1, 2]) # => true
  # a.same_values?(NArray(Int32)[2, 1])   # => false
  # ```
  def same_values?(other : NArray(U)) : Bool forall U
    return false unless @shape == other.dimensions

    {% if (T == Bool) != (U == Bool) %}
      left, right = elements, other.elements
      left.each_with_index { |value, index| return false unless value == right[index] }
      true
    {% else %}
      elements == other.elements
    {% end %}
  end
end
