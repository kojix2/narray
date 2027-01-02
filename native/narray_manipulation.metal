kernel void na_take(device const uchar *values [[buffer(0)]], device const int *indices [[buffer(1)]],
                    device uchar *out [[buffer(3)]], constant uint *args [[buffer(4)]],
                    device atomic_uint *status [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint type = args[0], length = args[1], selected = args[2], stride = args[3];
    uint axis_output = i / stride;
    int index = indices[axis_output % selected];
    if (index < 0) index += int(length);
    if (index < 0 || uint(index) >= length) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        store_number(out, i, type, 0);
        return;
    }
    uint outer = axis_output / selected;
    uint source = (outer * length + uint(index)) * stride + (i % stride);
    copy_element(values, source, out, i, type);
}

kernel void na_concatenate(BINARY_PARAMETERS) {
    uint a_cells = args[1], b_cells = args[2];
    uint span = a_cells + b_cells;
    uint plane = i / span, position = i % span;
    if (position < a_cells) copy_element(left, plane * a_cells + position, out, i, args[0]);
    else copy_element(right, plane * b_cells + position - a_cells, out, i, args[0]);
}

kernel void na_tile(UNARY_PARAMETERS) {
    uint rank = args[1];
    constant uint *source = args + 2;
    constant uint *target = source + rank;
    uint stride = 1, offset = 0, index = i;
    for (uint axis = rank; axis > 0; --axis) {
        uint dim = axis - 1;
        uint coordinate = index % target[dim];
        index /= target[dim];
        offset += (coordinate % source[dim]) * stride;
        stride *= source[dim];
    }
    copy_element(input, offset, out, i, args[0]);
}

kernel void na_repeat(UNARY_PARAMETERS) {
    uint repetitions = args[1], stride = args[2];
    uint axis_index = i / stride;
    uint source = (axis_index / repetitions) * stride + i % stride;
    copy_element(input, source, out, i, args[0]);
}

kernel void na_compact(BINARY_PARAMETERS) {
    uint type = args[0], length = args[1];
    uint count = uint(load_value<int>(right, length - 1));
    if (i >= count) {
        store_number(out, i, type, 0);
        return;
    }
    uint low = 0, high = length;
    while (low < high) {
        uint middle = low + (high - low) / 2;
        if (uint(load_value<int>(right, middle)) > i) high = middle;
        else low = middle + 1;
    }
    copy_element(left, low, out, i, type);
}

kernel void na_histogram(device const uchar *values [[buffer(0)]],
                         device atomic_uint *bins [[buffer(3)]], constant uint *args [[buffer(4)]],
                         device atomic_uint *status [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    // Negative signed inputs, converted to unsigned, are outside any valid bin count.
    ulong index = load_number<ulong>(values, i, args[0]);
    if (index < args[1]) atomic_fetch_add_explicit(&bins[index], 1u, memory_order_relaxed);
    else atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
}

kernel void na_weighted_histogram(device const uchar *values [[buffer(0)]],
                                  device const float *weights [[buffer(1)]],
                                  device atomic_uint *bins [[buffer(3)]], constant uint *args [[buffer(4)]],
                                  device atomic_uint *status [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    ulong index = load_number<ulong>(values, i, args[0]);
    if (index >= args[1]) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    device atomic_uint *bin = &bins[index];
    uint prior = atomic_load_explicit(bin, memory_order_relaxed);
    uint updated;
    do {
        updated = as_type<uint>(as_type<float>(prior) + weights[i]);
    } while (!atomic_compare_exchange_weak_explicit(bin, &prior, updated, memory_order_relaxed, memory_order_relaxed));
}

kernel void na_sequence(UNARY_PARAMETERS) {
    uint type = args[0];
    if (type == F32) {
        float first = as_type<float>(args[1]), step = as_type<float>(args[3]);
        store_value<float>(out, i, i == 0 ? first : fma(float(i), step, first));
    } else {
        ulong first = (ulong(args[2]) << 32) | args[1];
        ulong step = (ulong(args[4]) << 32) | args[3];
        store_number(out, i, type, first + ulong(i) * step);
    }
}

kernel void na_linspace(UNARY_PARAMETERS) {
    uint last = args[0] - 1;
    float start = as_type<float>(args[1]), end = as_type<float>(args[2]);
    float value;
    if (i == 0) value = start;
    else if (i == last) value = end;
    else if (start == end) value = start;
    else {
        float weight = float(i) / float(last);
        value = start * (1.0f - weight) + end * weight;
    }
    store_value<float>(out, i, value);
}

uint random_bits(uint key) {
    key ^= key >> 16;
    key *= 0x7feb352du;
    key ^= key >> 15;
    key *= 0x846ca68bu;
    return key ^ (key >> 16);
}

kernel void na_random(UNARY_PARAMETERS) {
    uint key = i + args[0];
    uint bits = random_bits(key ^ random_bits(args[1]));
    float location = as_type<float>(args[2]), scale = as_type<float>(args[3]);
    float value;
    if (args[4]) {
        float u = (float(bits >> 9) + 0.5f) * (1.0f / 8388608.0f);
        float v = float(random_bits(bits ^ 0x9e3779b9u) >> 8) * (1.0f / 16777216.0f);
        value = fma(sqrt(-2.0f * log(u)) * cos(2.0f * M_PI_F * v), scale, location);
    } else {
        float u = float(bits >> 8) * (1.0f / 16777216.0f);
        value = location * (1.0f - u) + scale * u;
        if (location < scale && value >= scale) value = nextafter(scale, location);
    }
    store_value<float>(out, i, value);
}

kernel void na_eye(UNARY_PARAMETERS) {
    uint columns = args[1];
    int diagonal = int(i % columns) - int(i / columns);
    store_number(out, i, args[0], diagonal == as_type<int>(args[2]) ? 1 : 0);
}

kernel void na_diagonal_matrix(UNARY_PARAMETERS) {
    uint type = args[0], width = args[1], length = args[2];
    int k = as_type<int>(args[3]);
    uint plane = width * width;
    int row = int((i % plane) / width), column = int(i % width);
    int offset = k < 0 ? column : row;
    if (column - row == k && uint(offset) < length) {
        copy_element(input, (i / plane) * length + uint(offset), out, i, type);
    } else {
        store_number(out, i, type, 0);
    }
}

kernel void na_triangle(UNARY_PARAMETERS) {
    uint rows = args[1], columns = args[2];
    int k = as_type<int>(args[3]);
    int diagonal = int(i % columns) - int((i / columns) % rows);
    if (args[4] ? diagonal >= k : diagonal <= k) copy_element(input, i, out, i, args[0]);
    else store_number(out, i, args[0], 0);
}

constant uint integer_tile = 16;

kernel void na_matmul_integer(device const uchar *left [[buffer(0)]], device const uchar *right [[buffer(1)]],
                              device uchar *out [[buffer(3)]], constant uint *args [[buffer(4)]],
                              uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup ulong a[integer_tile * integer_tile];
    threadgroup ulong b[integer_tile * integer_tile];
    uint type = args[0], rows = args[1], length = args[2], columns = args[3];
    uint row_tiles = (rows + integer_tile - 1) / integer_tile;
    uint col_tiles = (columns + integer_tile - 1) / integer_tile;
    uint batches = args[4];
    uint batch = group / (row_tiles * col_tiles);
    uint plane = group % (row_tiles * col_tiles);
    uint y = lane / integer_tile, x = lane % integer_tile;
    uint row = (plane / col_tiles) * integer_tile + y;
    uint col = (plane % col_tiles) * integer_tile + x;
    uint a_base = args[5] ? args[6 + batch] : batch * rows * length;
    uint b_base = args[5] ? args[6 + batches + batch] : batch * length * columns;
    ulong total = 0;
    for (uint edge = 0; edge < length; edge += integer_tile) {
        a[lane] = row < rows && edge + x < length ? load_number<ulong>(left, a_base + row * length + edge + x, type) : 0;
        b[lane] = col < columns && edge + y < length ? load_number<ulong>(right, b_base + (edge + y) * columns + col, type) : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < integer_tile; k++) total += a[y * integer_tile + k] * b[k * integer_tile + x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < rows && col < columns) store_number(out, (batch * rows + row) * columns + col, type, total);
}
