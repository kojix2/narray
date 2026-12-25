module Narray
  class Array(T)
    def where : Array(Int32)
      indices = [] of Int32
      @data.each_with_index { |value, index| indices << index if value == true }
      Array(Int32).from_storage([indices.size], indices)
    end

    def where2 : Tuple(Array(Int32), Array(Int32))
      matched = [] of Int32
      unmatched = [] of Int32
      @data.each_with_index do |value, index|
        (value == true ? matched : unmatched) << index
      end
      {Array(Int32).from_storage([matched.size], matched), Array(Int32).from_storage([unmatched.size], unmatched)}
    end

    def count : Int32
      {% if T == Bool %}
        count_true
      {% else %}
        size
      {% end %}
    end

    def count_true : Int32
      @data.count(true)
    end

    def count_false : Int32
      @data.count(false)
    end

    def count_1 : Int32
      count_true
    end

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
      def {{ method.id }}(*, axis, keepdims : Bool = false)
        reduce_axis(axis, keepdims) { |group| {{ expression.id }} }
      end
    {% end %}

    def all?
      {% if T == Bool %}
        !empty? && @data.all?
      {% else %}
        @data.all?
      {% end %}
    end

    def mask(values : Array(U)) : Array(U) forall U
      {% if T == Bool %}
        values.mask(self)
      {% else %}
        raise ArgumentError.new("Expected a boolean mask")
      {% end %}
    end

    def bincount(*, minlength : Int32 = 0) : Array(UInt32)
      bins = bincount_bins(minlength)
      dimensions, stride = bincount_dimensions(bins)
      output = Array(UInt32).zeros(dimensions)
      @data.each_with_index { |value, i| output.elements[i // stride * bins + value.to_i] += 1_u32 }
      output
    end

    def bincount(weights : Array(U), *, minlength : Int32 = 0) : Array(Float64) forall U
      weights = weights.broadcast_to(@shape)
      bins = bincount_bins(minlength)
      dimensions, stride = bincount_dimensions(bins)
      output = DFloat.zeros(dimensions)
      @data.each_with_index { |value, i| output.elements[i // stride * bins + value.to_i] += weights.elements[i].to_f64 }
      output
    end

    private def bincount_bins(minlength : Int32) : Int32
      raise ArgumentError.new("minlength must be nonnegative") if minlength < 0
      return minlength if empty?
      if @data.any? { |value| value < 0 || value >= Int32::MAX || value != value.to_i }
        raise ArgumentError.new("Bin indices must be nonnegative integers smaller than Int32::MAX")
      end
      {minlength, @data.max.to_i + 1}.max
    end

    private def bincount_dimensions(bins : Int32)
      {@shape[...-1] + [bins], @shape.last? || 1}
    end

    # Structural equality for callers that need a single boolean.
    def same_values?(other : Array) : Bool
      @shape == other.dimensions && @data == other.elements
    end
  end
end
