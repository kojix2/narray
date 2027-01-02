uint integer_width(uint type) {
    if (type == I64 || type == U64) return 64;
    if (type == I32 || type == U32) return 32;
    if (type == I16 || type == U16) return 16;
    return 8;
}

ulong unsigned_magnitude(long value) {
    return value < 0 ? 0ul - as_type<ulong>(value) : as_type<ulong>(value);
}

ulong max_magnitude(uint type, bool negative) {
    uint width = integer_width(type);
    if (signed_type(type)) return (1ul << (width - 1)) - ulong(!negative);
    return width == 64 ? ~0ul : (1ul << width) - 1ul;
}

// The native 32-bit path covers small values. Restoring division on ulong
// avoids depending on a 64-bit division instruction for the wide case.
struct WideDivision { ulong quotient; ulong remainder; };

WideDivision unsigned_divmod(ulong dividend, ulong divisor) {
    if (dividend <= 0xfffffffful && divisor <= 0xfffffffful) {
        return {uint(dividend) / uint(divisor), uint(dividend) % uint(divisor)};
    }
    ulong bit = 1ul, shifted = divisor;
    while (shifted <= (dividend >> 1)) {
        shifted <<= 1;
        bit <<= 1;
    }
    ulong quotient = 0ul;
    while (bit) {
        if (dividend >= shifted) {
            dividend -= shifted;
            quotient |= bit;
        }
        shifted >>= 1;
        bit >>= 1;
    }
    return {quotient, dividend};
}

#define CHECKED_BINARY_PARAMETERS \
    device const uchar *left [[buffer(0)]], device const uchar *right [[buffer(1)]], \
    device uchar *out [[buffer(3)]], constant uint *args [[buffer(4)]], \
    device atomic_uint *status [[buffer(5)]], uint i [[thread_position_in_grid]]

void integer_quotient(device const uchar *left, device const uchar *right, device uchar *out,
                      constant uint *args, device atomic_uint *status, uint i, bool remainder) {
    uint type = args[0];
    uint3 index = broadcast_offsets(i, args + 1, 2);
    bool left_negative = false, right_negative = false;
    ulong dividend, divisor;
    if (signed_type(type)) {
        long a = load_number<long>(left, index.x, type), b = load_number<long>(right, index.y, type);
        left_negative = a < 0;
        right_negative = b < 0;
        dividend = unsigned_magnitude(a);
        divisor = unsigned_magnitude(b);
    } else {
        dividend = load_number<ulong>(left, index.x, type);
        divisor = load_number<ulong>(right, index.y, type);
    }
    if (!divisor) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        store_number(out, i, type, 0);
        return;
    }
    bool negative = remainder ? left_negative : left_negative != right_negative;
    WideDivision division = unsigned_divmod(dividend, divisor);
    ulong value = remainder ? division.remainder : division.quotient;
    if (value > max_magnitude(type, negative)) {
        atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
        store_number(out, i, type, 0);
        return;
    }
    store_number(out, i, type, negative ? 0ul - value : value);
}

kernel void na_integer_divide(CHECKED_BINARY_PARAMETERS) {
    integer_quotient(left, right, out, args, status, i, false);
}

kernel void na_integer_remainder(CHECKED_BINARY_PARAMETERS) {
    integer_quotient(left, right, out, args, status, i, true);
}

kernel void na_integer_power(CHECKED_BINARY_PARAMETERS) {
    uint type = args[0];
    uint3 index = broadcast_offsets(i, args + 1, 2);
    bool base_negative = false;
    ulong base, exponent;
    if (signed_type(type)) {
        long signed_base = load_number<long>(left, index.x, type);
        long signed_exp = load_number<long>(right, index.y, type);
        if (signed_exp < 0) {
            atomic_fetch_or_explicit(status, 32u, memory_order_relaxed);
            store_number(out, i, type, 0);
            return;
        }
        base_negative = signed_base < 0;
        base = unsigned_magnitude(signed_base);
        exponent = ulong(signed_exp);
    } else {
        base = load_number<ulong>(left, index.x, type);
        exponent = load_number<ulong>(right, index.y, type);
    }
    bool negative = base_negative && (exponent & 1ul);
    ulong limit = max_magnitude(type, negative);
    ulong value = 1ul;
    while (exponent) {
        if (exponent & 1ul) {
            if (base && value > unsigned_divmod(limit, base).quotient) {
                atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
                store_number(out, i, type, 0);
                return;
            }
            value *= base;
        }
        exponent >>= 1;
        if (exponent) {
            if (base && base > unsigned_divmod(limit, base).quotient) {
                atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
                store_number(out, i, type, 0);
                return;
            }
            base *= base;
        }
    }
    store_number(out, i, type, negative ? 0ul - value : value);
}

kernel void na_cast_integer(device const uchar *input [[buffer(0)]], device uchar *out [[buffer(3)]],
                            constant uint *args [[buffer(4)]], device atomic_uint *status [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    uint source = args[0], target = args[1];
    if (source == F32) {
        float value = trunc(load_value<float>(input, i));
        bool target_signed = signed_type(target);
        float upper = ldexp(1.0f, int(integer_width(target)) - int(target_signed));
        if (isfinite(value) && value >= (target_signed ? -upper : 0.0f) && value < upper) {
            store_number(out, i, target, value);
            return;
        }
    } else {
        long signed_value = signed_type(source) ? load_number<long>(input, i, source) : 0l;
        bool negative = signed_value < 0;
        ulong value = signed_type(source) ? unsigned_magnitude(signed_value) : load_number<ulong>(input, i, source);
        if ((!negative || signed_type(target)) && value <= max_magnitude(target, negative)) {
            store_number(out, i, target, negative ? 0ul - value : value);
            return;
        }
    }
    atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
    store_number(out, i, target, 0);
}

kernel void na_integer_abs(device const uchar *input [[buffer(0)]], device uchar *out [[buffer(3)]],
                           constant uint *args [[buffer(4)]], device atomic_uint *status [[buffer(5)]],
                           uint i [[thread_position_in_grid]]) {
    uint type = args[0];
    ulong value = unsigned_magnitude(load_number<long>(input, i, type));
    if (value > max_magnitude(type, false)) atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
    store_number(out, i, type, value);
}
