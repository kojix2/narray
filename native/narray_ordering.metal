constant uint scan_width = 128;

template <typename T>
T scan_apply(T a, T b, bool product) {
    return product ? multiply_wrapped(a, b) : add_wrapped(a, b);
}

template <typename T>
void scan_block(device const uchar *input, device uchar *out, constant uint *args,
                uint group, uint lane, threadgroup ulong *local) {
    uint type = args[0], length = args[1], blocks = args[2];
    bool product = args[3], nan = args[4];
    uint row = group / blocks;
    uint position = (group % blocks) * scan_width + lane;
    T value = T(product);
    if (position < length) {
        value = load_number<T>(input, row * length + position, type);
        if (nan && value_is_nan(value)) value = T(product);
    }
    local[lane] = pack_reduction(value);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1; step < scan_width; step *= 2) {
        T previous = lane >= step ? unpack_reduction<T>(local[lane - step]) : T(product);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane >= step) value = scan_apply(previous, value, product);
        local[lane] = pack_reduction(value);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (position < length) store_number(out, row * length + position, type, value);
}

kernel void na_scan_blocks(REDUCTION_PARAMETERS) {
    threadgroup ulong local[scan_width];
    uint type = args[0];
    if (type == F32) scan_block<float>(input, out, args, group, lane, local);
    else if (signed_type(type)) scan_block<long>(input, out, args, group, lane, local);
    else scan_block<ulong>(input, out, args, group, lane, local);
}

kernel void na_scan_totals(UNARY_PARAMETERS) {
    uint length = args[1], blocks = args[2];
    uint row = i / blocks;
    uint end = min(length, ((i % blocks) + 1) * scan_width) - 1;
    copy_element(input, row * length + end, out, i, args[0]);
}

template <typename T>
void scan_finish(device const uchar *left, device const uchar *right, device uchar *out,
                 uint i, uint carry, uint type, bool product) {
    T value = load_number<T>(left, i, type);
    store_number(out, i, type, scan_apply(load_number<T>(right, carry, type), value, product));
}

kernel void na_scan_carry(BINARY_PARAMETERS) {
    uint type = args[0], length = args[1], blocks = args[2];
    uint block = (i % length) / scan_width;
    if (!block) {
        copy_element(left, i, out, i, type);
        return;
    }
    uint carry = (i / length) * blocks + block - 1;
    if (type == F32) scan_finish<float>(left, right, out, i, carry, type, bool(args[3]));
    else if (signed_type(type)) scan_finish<long>(left, right, out, i, carry, type, bool(args[3]));
    else scan_finish<ulong>(left, right, out, i, carry, type, bool(args[3]));
}

kernel void na_order_indices(UNARY_PARAMETERS) {
    store_value<int>(out, i, int(i % args[0]));
}

template <typename T>
bool comes_before(device const uchar *values, uint row, uint a, uint b, uint type) {
    T first = load_number<T>(values, row + a, type);
    T second = load_number<T>(values, row + b, type);
    bool first_nan = value_is_nan(first), second_nan = value_is_nan(second);
    if (first_nan != second_nan) return second_nan;
    if (first < second) return true;
    if (first > second) return false;
    return a < b;
}

bool ordered_before(device const uchar *values, uint row, uint a, uint b, uint type) {
    if (type == F32) return comes_before<float>(values, row, a, b, type);
    if (signed_type(type)) return comes_before<long>(values, row, a, b, type);
    return comes_before<ulong>(values, row, a, b, type);
}

// One merge pass ranks each item against the other sorted run. Original
// positions break ties, so each output position has exactly one writer.
kernel void na_merge_indices(BINARY_PARAMETERS) {
    uint type = args[0], length = args[1], width = args[2];
    uint row = (i / length) * length;
    uint position = i % length;
    uint run = (position / (2 * width)) * (2 * width);
    uint middle = min(run + width, length);
    uint end = min(middle + width, length);
    bool first = position < middle;
    uint same_start = first ? run : middle;
    uint other_start = first ? middle : run;
    uint low = other_start, high = first ? end : middle;
    uint original = uint(load_value<int>(right, i));
    while (low < high) {
        uint probe = low + (high - low) / 2;
        uint candidate = uint(load_value<int>(right, row + probe));
        if (ordered_before(left, row, candidate, original, type)) low = probe + 1;
        else high = probe;
    }
    uint destination = row + run + (position - same_start) + (low - other_start);
    store_value<int>(out, destination, int(original));
}

kernel void na_order_values(BINARY_PARAMETERS) {
    uint length = args[1];
    uint source = (i / length) * length + uint(load_value<int>(right, i));
    copy_element(left, source, out, i, args[0]);
}

template <typename T>
T integer_midpoint(T low, T high) {
    T floor = (low & high) + ((low ^ high) >> 1);
    return floor < T(0) && ((low ^ high) & T(1)) ? floor + T(1) : floor;
}

kernel void na_quantile(UNARY_PARAMETERS) {
    uint type = args[0], length = args[1];
    bool skip_nan = args[2], median = args[3];
    uint row = i * length;
    if (type == F32 && length && isnan(load_value<float>(input, row + length - 1))) {
        if (skip_nan) {
            uint low = 0, high = length;
            while (low < high) {
                uint probe = low + (high - low) / 2;
                if (isnan(load_value<float>(input, row + probe))) high = probe;
                else low = probe + 1;
            }
            length = low;
        } else {
            length = 0;
        }
    }
    if (!length) {
        store_value<float>(out, i, NAN);
        return;
    }

    if (median) {
        uint low = row + (length - 1) / 2, high = row + length / 2;
        if (type == F32) {
            float a = load_value<float>(input, low), b = load_value<float>(input, high);
            store_value<float>(out, i, a == b ? a : a * 0.5f + b * 0.5f);
        } else if (signed_type(type)) {
            store_number(out, i, type, integer_midpoint(load_number<long>(input, low, type),
                                                       load_number<long>(input, high, type)));
        } else {
            store_number(out, i, type, integer_midpoint(load_number<ulong>(input, low, type),
                                                       load_number<ulong>(input, high, type)));
        }
    } else {
        float position = float(length - 1) * as_type<float>(args[4]);
        uint low = min(uint(position), length - 1), high = min(low + 1, length - 1);
        float weight = position - float(low);
        float a = load_number<float>(input, row + low, type), b = load_number<float>(input, row + high, type);
        store_value<float>(out, i, a == b || weight == 0.0f ? a : a * (1.0f - weight) + b * weight);
    }
}

kernel void na_order_absolute_index(UNARY_PARAMETERS) {
    uint length = args[0], axis_stride = args[1];
    uint side = i % axis_stride;
    uint row = i / (length * axis_stride);
    uint axis_index = uint(load_value<int>(input, i));
    store_value<int>(out, i, int((row * length + axis_index) * axis_stride + side));
}
