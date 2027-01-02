// Reduction rows are packed contiguously by Crystal. This keeps both the
// common last-axis path and the partial reductions coalesced.
enum ReduceMode : uint { Sum, Product, Minimum, Maximum, ArgMin, ArgMax, Mean, Rms, CountTrue, Kahan };
constant uint reduce_width = 128;
constant uint reduce_tile = 1024;

struct ReductionState {
    ulong bits;
    uint index;
    uint count;
};

template <typename T>
ulong pack_reduction(T value) { return ulong(value); }
template <>
ulong pack_reduction(float value) { return as_type<uint>(value); }
template <>
ulong pack_reduction(long value) { return as_type<ulong>(value); }

template <typename T>
T unpack_reduction(ulong bits) { return T(bits); }
template <>
float unpack_reduction(ulong bits) { return as_type<float>(uint(bits)); }
template <>
long unpack_reduction(ulong bits) { return as_type<long>(bits); }

bool value_is_nan(float value) { return isnan(value); }
bool value_is_nan(long) { return false; }
bool value_is_nan(ulong) { return false; }

bool is_extremum(uint mode) { return mode >= Minimum && mode <= ArgMax; }

float rms_scale(ReductionState value) { return as_type<float>(uint(value.bits >> 32)); }

ReductionState rms_state(float scale, float squares, uint count) {
    ulong bits = (ulong(as_type<uint>(scale)) << 32) | as_type<uint>(squares);
    return {bits, 0, count};
}

ReductionState merge_rms(ReductionState a, ReductionState b) {
    float left = rms_scale(a), right = rms_scale(b);
    uint count = a.count + b.count;
    if (isnan(left) || isnan(right)) return rms_state(NAN, NAN, count);
    float scale = max(left, right);
    if (isinf(scale)) return rms_state(scale, 1.0f, count);
    if (scale == 0.0f) return rms_state(0.0f, 0.0f, count);
    float x = left / scale, y = right / scale;
    float squares = unpack_reduction<float>(a.bits) * x * x + unpack_reduction<float>(b.bits) * y * y;
    return rms_state(scale, squares, count);
}

float merge_mean(float a, float b, uint a_count, uint b_count) {
    if (!a_count) return b;
    if (!b_count || a == b) return a;
    float count = float(a_count + b_count);
    float share = float(b_count) / count;
    if (isfinite(a) && isfinite(b) && signbit(a) == signbit(b)) return a + (b - a) * share;
    return a * (float(a_count) / count) + b * share;
}

template <typename T>
ReductionState reduction_identity(uint mode) {
    return {pack_reduction(T(mode == Product)), 0, 0};
}

template <typename T>
ReductionState reduce_pair(ReductionState a, ReductionState b, uint mode, bool nan) {
    if (is_extremum(mode)) {
        if (!a.count) return b;
        if (!b.count) return a;
        T first = unpack_reduction<T>(a.bits);
        T second = unpack_reduction<T>(b.bits);
        bool left_nan = value_is_nan(first);
        bool right_nan = value_is_nan(second);
        if (left_nan != right_nan) return right_nan == nan ? b : a;
        bool maximum = mode == Maximum || mode == ArgMax;
        if (maximum ? second > first : second < first) return b;
        if (maximum ? second < first : second > first) return a;
        return b.index < a.index ? b : a;
    }
    if (mode == Rms) return merge_rms(a, b);
    if (mode == Mean) {
        float value = merge_mean(unpack_reduction<float>(a.bits), unpack_reduction<float>(b.bits),
                                 a.count, b.count);
        return {pack_reduction(value), 0, a.count + b.count};
    }
    T first = unpack_reduction<T>(a.bits);
    T second = unpack_reduction<T>(b.bits);
    T result = mode == Product ? multiply_wrapped(first, second) : add_wrapped(first, second);
    return {pack_reduction(result), 0, a.count + b.count};
}

template <typename T>
ReductionState reduce_values(device const uchar *input, constant uint *args, uint row,
                             uint first, uint end, uint lane) {
    uint mode = args[0], type = args[1], length = args[3];
    bool nan = args[5];
    ReductionState accum = reduction_identity<T>(mode);
    float correction = 0.0f;
    for (uint i = first + lane; i < end; i += reduce_width) {
        T value = load_number<T>(input, row * length + i, type);
        if (is_extremum(mode)) {
            accum = reduce_pair<T>(accum, {pack_reduction(value), i, 1}, mode, nan);
        } else if (!nan || !value_is_nan(value)) {
            if (mode == CountTrue) value = T(value != T(0));
            if (mode == Rms) {
                accum = merge_rms(accum, rms_state(fabs(float(value)), 1.0f, 1));
            } else if (mode == Kahan) {
                float total = float(unpack_reduction<T>(accum.bits));
                float adjusted = float(value) - correction;
                float next = total + adjusted;
                correction = (next - total) - adjusted;
                accum.bits = pack_reduction(T(next));
            } else {
                accum = reduce_pair<T>(accum, {pack_reduction(value), 0, 1}, mode, nan);
            }
        }
    }
    return accum;
}

template <typename T>
ReductionState reduce_threadgroup(ReductionState state, threadgroup ReductionState *local,
                                  uint lane, uint mode, bool nan) {
    local[lane] = state;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = reduce_width / 2; step > 0; step /= 2) {
        if (lane < step) local[lane] = reduce_pair<T>(local[lane], local[lane + step], mode, nan);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return local[0];
}

template <typename T>
void write_reduction(device uchar *out, uint row, ReductionState state, constant uint *args) {
    uint mode = args[0], type = args[2];
    T value = unpack_reduction<T>(state.bits);
    if (mode == ArgMin || mode == ArgMax) {
        store_value<int>(out, row, int(state.index));
        return;
    }
    if (mode == Mean || mode == Rms) {
        float result = state.count ? float(value) : NAN;
        if (mode == Rms && state.count) result = rms_scale(state) * sqrt(result / float(state.count));
        store_value<float>(out, row, result);
        return;
    }
    store_number(out, row, type, value);
}

template <typename T>
void run_reduction(device const uchar *input, device uchar *out, constant uint *args,
                   uint group, uint lane, threadgroup ReductionState *local) {
    uint length = args[3], parts = args[4];
    uint row = group / parts;
    uint first = (group % parts) * reduce_tile;
    uint end = parts == 1 ? length : min(length, first + reduce_tile);
    ReductionState state = reduce_values<T>(input, args, row, first, end, lane);
    state = reduce_threadgroup<T>(state, local, lane, args[0], bool(args[5]));
    if (lane == 0) {
        if (parts == 1) write_reduction<T>(out, row, state, args);
        else store_value<ReductionState>(out, group, state);
    }
}

template <typename T>
void finish_reduction(device const uchar *input, device uchar *out, constant uint *args,
                      uint row, uint lane, threadgroup ReductionState *local) {
    uint mode = args[0], parts = args[4];
    bool nan = args[5];
    ReductionState state = reduction_identity<T>(mode);
    for (uint i = lane; i < parts; i += reduce_width) {
        state = reduce_pair<T>(state, load_value<ReductionState>(input, row * parts + i), mode, nan);
    }
    state = reduce_threadgroup<T>(state, local, lane, mode, nan);
    if (lane == 0) write_reduction<T>(out, row, state, args);
}

#define REDUCTION_PARAMETERS \
    device const uchar *input [[buffer(0)]], device uchar *out [[buffer(3)]], \
    constant uint *args [[buffer(4)]], uint group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]]

#define REDUCTION_KERNEL(NAME, IMPLEMENTATION) \
    kernel void na_##NAME(REDUCTION_PARAMETERS) { \
        threadgroup ReductionState local[reduce_width]; \
        switch (args[6]) { \
            case F32: IMPLEMENTATION<float>(input, out, args, group, lane, local); break; \
            case I64: IMPLEMENTATION<long>(input, out, args, group, lane, local); break; \
            default: IMPLEMENTATION<ulong>(input, out, args, group, lane, local); break; \
        } \
    }

REDUCTION_KERNEL(reduce, run_reduction)
REDUCTION_KERNEL(reduce_finish, finish_reduction)

kernel void na_flat_extremum_index(UNARY_PARAMETERS) {
    uint outer_rank = args[0];
    uint inner_rank = args[1];
    constant uint *shapes = args + 2;
    constant uint *strides = shapes + outer_rank + inner_rank;
    uint offset = 0;
    uint outer = i;
    uint inner = uint(load_value<int>(input, i));
    for (uint axis = outer_rank; axis > 0; --axis) {
        uint dim = axis - 1;
        offset += (outer % shapes[dim]) * strides[dim];
        outer /= shapes[dim];
    }
    for (uint axis = inner_rank; axis > 0; --axis) {
        uint dim = outer_rank + axis - 1;
        offset += (inner % shapes[dim]) * strides[dim];
        inner /= shapes[dim];
    }
    store_value<int>(out, i, int(offset));
}
