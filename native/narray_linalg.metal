// MPS writes the factors, the row swaps, and its status into a packed buffer.
constant int lu_singular = -2;

kernel void na_check_weights(device const float *values [[buffer(0)]],
                             device const uchar *valid [[buffer(1)]],
                             device float *out [[buffer(3)]], device atomic_uint *status [[buffer(5)]],
                             uint i [[thread_position_in_grid]]) {
    if (i == 0 && !valid[0]) atomic_fetch_or_explicit(status, 64u, memory_order_relaxed);
    out[i] = values[i];
}

kernel void na_determinant(device const float *factors [[buffer(0)]],
                           device const uchar *finite [[buffer(1)]],
                           device float *out [[buffer(3)]], constant uint *args [[buffer(4)]],
                           device atomic_uint *status [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint n = args[0];
    device const uint *pivots = reinterpret_cast<device const uint *>(factors + n * n);
    int factor_status = as_type<int>(pivots[n]);
    if (!finite[0] || (factor_status != 0 && factor_status != lu_singular)) {
        atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        out[i] = NAN;
    } else if (factor_status == lu_singular) {
        out[i] = 0.0f;
    } else {
        float mantissa = 1.0f;
        int power = 0;
        for (uint k = 0; k < n; k++) {
            int exponent;
            float part = frexp(factors[k * n + k], exponent);
            power += exponent;
            mantissa = frexp(mantissa * part, exponent);
            power += exponent;
            if (pivots[k] != k) mantissa = -mantissa;
        }
        out[i] = ldexp(mantissa, power);
    }
}

// Each lane solves one column. Check the MPS factorization result before
// using its pivots, so a singular system cannot consume incomplete factors.
kernel void na_solve(device const float *factors [[buffer(0)]], device const float *rhs [[buffer(1)]],
                     device const uchar *finite [[buffer(2)]], device float *out [[buffer(3)]],
                     constant uint *args [[buffer(4)]], device atomic_uint *status [[buffer(5)]],
                     uint column [[thread_position_in_grid]]) {
    uint n = args[0], columns = args[1];
    device const uint *pivots = reinterpret_cast<device const uint *>(factors + n * n);
    bool valid = finite[0] && pivots[n] == 0;
    if (!valid) {
        atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        for (uint row = 0; row < n; row++) out[row * columns + column] = NAN;
        return;
    }

    for (uint row = 0; row < n; row++) out[row * columns + column] = rhs[row * columns + column];
    for (uint row = 0; row < n; row++) {
        uint pivot = pivots[row];
        if (pivot >= n) {
            atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
            return;
        }
        float value = out[row * columns + column];
        out[row * columns + column] = out[pivot * columns + column];
        out[pivot * columns + column] = value;
    }
    for (uint row = 0; row < n; row++) {
        float value = out[row * columns + column];
        for (uint k = 0; k < row; k++) value = fma(-factors[row * n + k], out[k * columns + column], value);
        out[row * columns + column] = value;
    }
    for (uint i = n; i > 0; i--) {
        uint row = i - 1;
        float value = out[row * columns + column];
        for (uint k = i; k < n; k++) value = fma(-factors[row * n + k], out[k * columns + column], value);
        out[row * columns + column] = value / factors[row * n + row];
    }
}

constant uint factor_width = 128;

#define FACTOR_PARAMETERS \
    device const float *input [[buffer(0)]], device float *out [[buffer(3)]], \
    constant uint *args [[buffer(4)]], device atomic_uint *status [[buffer(5)]], \
    uint lane [[thread_index_in_threadgroup]]

float matrix_scale(device const float *input, uint elements, uint lane, threadgroup float *shared) {
    float scale = 0.0f;
    for (uint i = lane; i < elements; i += factor_width) {
        float value = input[i];
        if (!isfinite(value)) {
            scale = INFINITY;
            break;
        }
        scale = max(scale, fabs(value));
    }
    shared[lane] = scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = factor_width / 2; step; step /= 2) {
        if (lane < step) shared[lane] = max(shared[lane], shared[lane + step]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    scale = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scale;
}

void sym_eig_two(device const float *input, device float *out, float scale, device atomic_uint *status) {
    float a = input[0] / scale, b = input[1] / scale;
    float c = input[2] / scale, d = input[3] / scale;
    float half_difference = (a - d) * 0.5f;
    float radicand = fma(b, c, half_difference * half_difference);
    if (radicand < 0.0f) {
        atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        return;
    }
    float midpoint = (a + d) * 0.5f, root = sqrt(radicand);
    for (uint i = 0; i < 2; i++) {
        float eigenvalue = i == 0 ? midpoint + root : midpoint - root;
        float2 u = float2(b, eigenvalue - a), v = float2(eigenvalue - d, c);
        float u2 = dot(u, u), v2 = dot(v, v);
        float2 vector = u2 >= v2 ? u : v;
        float magnitude = sqrt(max(u2, v2));
        vector = magnitude == 0.0f ? float2(i == 0, i == 1) : vector / magnitude;
        out[i] = eigenvalue * scale;
        out[2 + i] = vector.x;
        out[4 + i] = vector.y;
    }
}

float jacobi_tangent(float left, float right, float off_diagonal) {
    float z = (right - left) / (2.0f * off_diagonal);
    return copysign(1.0f / (fabs(z) + scaled_hypot(1.0f, z)), z);
}

void rotate_pair(device float &a, device float &b, float c, float s) {
    float first = a, second = b;
    a = fma(-s, second, c * first);
    b = fma(s, first, c * second);
}

kernel void na_eigen(FACTOR_PARAMETERS) {
    uint n = args[0], cells = n * n;
    device float *vectors = out + n;
    device float *matrix = vectors + cells;
    threadgroup float shared[factor_width];
    threadgroup float4 rotation;
    threadgroup atomic_uint nonsymmetric;
    threadgroup bool changed;

    float scale = matrix_scale(input, cells, lane, shared);
    if (!isfinite(scale)) {
        if (lane == 0) atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        return;
    }
    if (scale == 0.0f) scale = 1.0f;
    if (lane == 0) atomic_store_explicit(&nonsymmetric, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < cells; i += factor_width) {
        uint row = i / n, col = i % n;
        float a = input[i] / scale, b = input[col * n + row] / scale;
        if (fabs(a - b) > 2e-6f) atomic_store_explicit(&nonsymmetric, 1u, memory_order_relaxed);
        matrix[i] = (a + b) * 0.5f;
        vectors[i] = float(row == col);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&nonsymmetric, memory_order_relaxed)) {
        if (lane == 0) {
            if (n == 2) sym_eig_two(input, out, scale, status);
            else atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        }
        return;
    }

    for (uint sweep = 0; sweep < 64; sweep++) {
        if (lane == 0) changed = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = 0; p < n; p++) {
            for (uint q = p + 1; q < n; q++) {
                if (lane == 0) {
                    float off = matrix[p * n + q];
                    rotation.w = float(fabs(off) > 2e-7f);
                    if (rotation.w) {
                        float t = jacobi_tangent(matrix[p * n + p], matrix[q * n + q], off);
                        float cosine = rsqrt(1.0f + t * t);
                        rotation = float4(cosine, cosine * t, t, 1.0f);
                        matrix[p * n + p] -= t * off;
                        matrix[q * n + q] += t * off;
                        matrix[p * n + q] = matrix[q * n + p] = 0.0f;
                        changed = true;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rotation.w) {
                    for (uint k = lane; k < n; k += factor_width) {
                        if (k != p && k != q) {
                            rotate_pair(matrix[k * n + p], matrix[k * n + q], rotation.x, rotation.y);
                            matrix[p * n + k] = matrix[k * n + p];
                            matrix[q * n + k] = matrix[k * n + q];
                        }
                        rotate_pair(vectors[k * n + p], vectors[k * n + q], rotation.x, rotation.y);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }
        bool converged = !changed;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (converged) break;
        if (lane == 0 && sweep == 63) atomic_fetch_or_explicit(status, 16u, memory_order_relaxed);
    }
    for (uint i = lane; i < n; i += factor_width) out[i] = scale * matrix[i * n + i];
}

float3 pair_statistics(device const float *a, device const float *b, uint height, uint lane,
                       threadgroup float3 *shared) {
    float3 sum = 0.0f;
    for (uint i = lane; i < height; i += factor_width) {
        float left = a[i], right = b[i];
        sum = fma(float3(left, right, left), float3(left, right, right), sum);
    }
    shared[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = factor_width / 2; step; step /= 2) {
        if (lane < step) shared[lane] += shared[lane + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

// Rank-deficient factors still need unit columns. Choose a coordinate that
// has the largest residual relative to the basis already present.
uint complement_coordinate(device const float *columns, device const float *norms,
                           uint height, uint count, uint missing) {
    float best = INFINITY;
    uint index = 0;
    for (uint i = 0; i < height; i++) {
        float projection = 0.0f;
        for (uint j = 0; j < count; j++) {
            if (norms[j] != 0.0f || j < missing) {
                float component = columns[j * height + i];
                projection = fma(component, component, projection);
            }
        }
        if (projection < best) {
            best = projection;
            index = i;
        }
    }
    return index;
}

void complete_left_basis(device float *columns, device const float *norms,
                         uint height, uint count, uint lane, threadgroup float3 *shared,
                         threadgroup uint &pivot, device atomic_uint *status) {
    for (uint missing = 0; missing < count; missing++) {
        if (norms[missing] != 0.0f) continue;
        device float *column = columns + missing * height;
        if (lane == 0) pivot = complement_coordinate(columns, norms, height, count, missing);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < height; i += factor_width) column[i] = float(i == pivot);
        threadgroup_barrier(mem_flags::mem_device);
        for (uint round = 0; round < 2; round++) {
            for (uint j = 0; j < count; j++) {
                if (norms[j] == 0.0f && j >= missing) continue;
                device const float *basis = columns + j * height;
                float dot = pair_statistics(column, basis, height, lane, shared).z;
                for (uint i = lane; i < height; i += factor_width) column[i] = fma(-dot, basis[i], column[i]);
                threadgroup_barrier(mem_flags::mem_device);
            }
        }
        float norm = sqrt(pair_statistics(column, column, height, lane, shared).x);
        if (norm <= 1e-6f) {
            if (lane == 0) atomic_fetch_or_explicit(status, 16u, memory_order_relaxed);
            return;
        }
        for (uint i = lane; i < height; i += factor_width) column[i] /= norm;
        threadgroup_barrier(mem_flags::mem_device);
    }
}

kernel void na_svd(FACTOR_PARAMETERS) {
    uint count = args[0], height = args[1];
    uint cells = count * height;
    device float *columns = out + count;
    device float *vectors = columns + cells;
    threadgroup float scale_scratch[factor_width];
    threadgroup float3 shared[factor_width];
    threadgroup uint pivot;
    threadgroup bool changed;

    float scale = matrix_scale(input, cells, lane, scale_scratch);
    if (!isfinite(scale)) {
        if (lane == 0) atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        return;
    }
    if (scale == 0.0f) scale = 1.0f;
    for (uint i = lane; i < cells; i += factor_width) columns[i] = input[i] / scale;
    for (uint i = lane; i < count * count; i += factor_width) vectors[i] = float(i / count == i % count);
    threadgroup_barrier(mem_flags::mem_device);

    for (uint sweep = 0; sweep < 100; sweep++) {
        if (lane == 0) changed = false;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = 0; p < count; p++) {
            for (uint q = p + 1; q < count; q++) {
                device float *a = columns + p * height, *b = columns + q * height;
                float3 sums = pair_statistics(a, b, height, lane, shared);
                float norm_a = sqrt(sums.x), norm_b = sqrt(sums.y);
                float tolerance = 8e-7f * norm_a * norm_b;
                if (fabs(sums.z) <= tolerance || min(norm_a, norm_b) <= 5e-8f * max(norm_a, norm_b)) continue;
                float t = jacobi_tangent(sums.x, sums.y, sums.z);
                float cosine = rsqrt(1.0f + t * t), sine = cosine * t;
                if (lane == 0) changed = true;
                for (uint i = lane; i < height; i += factor_width) rotate_pair(a[i], b[i], cosine, sine);
                for (uint i = lane; i < count; i += factor_width) {
                    rotate_pair(vectors[p * count + i], vectors[q * count + i], cosine, sine);
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool converged = !changed;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (converged) break;
        if (lane == 0 && sweep == 99) atomic_fetch_or_explicit(status, 16u, memory_order_relaxed);
    }

    float maximum = 0.0f;
    for (uint j = 0; j < count; j++) {
        device float *column = columns + j * height;
        float norm = sqrt(pair_statistics(column, column, height, lane, shared).x);
        maximum = max(maximum, norm);
        if (lane == 0) out[j] = norm;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint j = 0; j < count; j++) {
        float norm = out[j];
        bool nonzero = norm > 8e-7f * maximum;
        if (nonzero) {
            for (uint i = lane; i < height; i += factor_width) columns[j * height + i] /= norm;
        }
        // All lanes need the unscaled norm before lane zero replaces it.
        threadgroup_barrier(mem_flags::mem_device);
        if (lane == 0) out[j] = nonzero ? norm * scale : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);
    complete_left_basis(columns, out, height, count, lane, shared, pivot, status);
}
