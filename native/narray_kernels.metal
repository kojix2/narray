#include <metal_stdlib>
using namespace metal;

// These tags match Metal.dtype in Crystal. Boolean elements are single bytes.
enum DataType : uint { F32, I32, U32, Bool8, I64, U64, I8, U8, I16, U16 };

template <typename T>
T load_value(device const uchar *values, uint index) {
    return reinterpret_cast<device const T *>(values)[index];
}

template <typename T>
void store_value(device uchar *values, uint index, T value) {
    reinterpret_cast<device T *>(values)[index] = value;
}

template <typename T>
T load_number(device const uchar *values, uint index, uint type) {
    switch (type) {
        case F32: return T(load_value<float>(values, index));
        case I32: return T(load_value<int>(values, index));
        case U32: return T(load_value<uint>(values, index));
        case I64: return T(load_value<long>(values, index));
        case U64: return T(load_value<ulong>(values, index));
        case I8: return T(load_value<char>(values, index));
        case I16: return T(load_value<short>(values, index));
        case U16: return T(load_value<ushort>(values, index));
        default: return T(values[index]);
    }
}

template <typename T>
void store_number(device uchar *out, uint i, uint type, T value) {
    switch (type) {
        case F32: store_value<float>(out, i, float(value)); break;
        case I32: store_value<int>(out, i, int(value)); break;
        case U32: store_value<uint>(out, i, uint(value)); break;
        case I64: store_value<long>(out, i, long(value)); break;
        case U64: store_value<ulong>(out, i, ulong(value)); break;
        case I8: store_value<char>(out, i, char(value)); break;
        case I16: store_value<short>(out, i, short(value)); break;
        case U16: store_value<ushort>(out, i, ushort(value)); break;
        case Bool8: out[i] = value != T(0); break;
        default: out[i] = uchar(value); break;
    }
}

bool signed_type(uint type) { return type == I32 || type == I64 || type == I8 || type == I16; }

void copy_element(device const uchar *source, uint input, device uchar *target, uint output, uint type) {
    if (type == Bool8 || type == I8 || type == U8) target[output] = source[input];
    else if (type == I16 || type == U16) store_value<ushort>(target, output, load_value<ushort>(source, input));
    else if (type == I64 || type == U64) store_value<ulong>(target, output, load_value<ulong>(source, input));
    else store_value<uint>(target, output, load_value<uint>(source, input));
}

// A rank of zero means the broadcast operands share a dense layout. Scalar
// broadcasting uses an ordinary zero stride in the ranked path.
uint3 broadcast_offsets(uint index, constant uint *layout, uint operands) {
    uint rank = layout[0];
    if (!rank) return uint3(index);

    constant uint *shape = layout + 1;
    constant uint *strides = shape + rank;
    uint3 offsets = 0;
    for (uint axis = rank; axis > 0; --axis) {
        uint dim = axis - 1;
        uint coordinate = index % shape[dim];
        index /= shape[dim];
        for (uint operand = 0; operand < operands; ++operand) {
            offsets[operand] += coordinate * strides[operand * rank + dim];
        }
    }
    return offsets;
}

int add_wrapped(int a, int b) { return as_type<int>(as_type<uint>(a) + as_type<uint>(b)); }
uint add_wrapped(uint a, uint b) { return a + b; }
long add_wrapped(long a, long b) { return as_type<long>(as_type<ulong>(a) + as_type<ulong>(b)); }
ulong add_wrapped(ulong a, ulong b) { return a + b; }
float add_wrapped(float a, float b) { return a + b; }

int subtract_wrapped(int a, int b) { return as_type<int>(as_type<uint>(a) - as_type<uint>(b)); }
uint subtract_wrapped(uint a, uint b) { return a - b; }
long subtract_wrapped(long a, long b) { return as_type<long>(as_type<ulong>(a) - as_type<ulong>(b)); }
ulong subtract_wrapped(ulong a, ulong b) { return a - b; }
float subtract_wrapped(float a, float b) { return a - b; }

int multiply_wrapped(int a, int b) { return as_type<int>(as_type<uint>(a) * as_type<uint>(b)); }
uint multiply_wrapped(uint a, uint b) { return a * b; }
long multiply_wrapped(long a, long b) { return as_type<long>(as_type<ulong>(a) * as_type<ulong>(b)); }
ulong multiply_wrapped(ulong a, ulong b) { return a * b; }
float multiply_wrapped(float a, float b) { return a * b; }

bool truth(float value) { return value != 0.0f; }
bool truth(int value) { return value != 0; }
bool truth(uint value) { return value != 0u; }
bool truth(long value) { return value != 0; }
bool truth(ulong value) { return value != 0; }

#define BINARY_PARAMETERS \
    device const uchar *left [[buffer(0)]], device const uchar *right [[buffer(1)]], \
    device uchar *out [[buffer(3)]], constant uint *args [[buffer(4)]], \
    uint i [[thread_position_in_grid]]

#define CORRESPONDING_INPUTS(TYPE) \
    TYPE a = load_number<TYPE>(left, index.x, type); \
    TYPE b = load_number<TYPE>(right, index.y, type)

#define BINARY_NUMBER(NAME, EXPRESSION) \
    kernel void na_##NAME(BINARY_PARAMETERS) { \
        uint type = args[0]; \
        uint3 index = broadcast_offsets(i, args + 1, 2); \
        if (type == F32) { CORRESPONDING_INPUTS(float); store_value<float>(out, i, EXPRESSION); } \
        else if (signed_type(type)) { CORRESPONDING_INPUTS(long); store_number(out, i, type, EXPRESSION); } \
        else { CORRESPONDING_INPUTS(ulong); store_number(out, i, type, EXPRESSION); } \
    }

BINARY_NUMBER(add, add_wrapped(a, b))
BINARY_NUMBER(subtract, subtract_wrapped(a, b))
BINARY_NUMBER(multiply, multiply_wrapped(a, b))
BINARY_NUMBER(minimum, a < b ? a : b)
BINARY_NUMBER(maximum, a > b ? a : b)

#define BINARY_FLOAT(NAME, EXPRESSION) \
    kernel void na_##NAME(BINARY_PARAMETERS) { \
        uint type = args[0]; \
        uint3 index = broadcast_offsets(i, args + 1, 2); \
        CORRESPONDING_INPUTS(float); \
        store_value<float>(out, i, EXPRESSION); \
    }

float modulo(float a, float b) {
    float remainder = fmod(a, b);
    if (remainder == 0.0f) return copysign(0.0f, b);
    return signbit(b) != signbit(remainder) ? remainder + b : remainder;
}

float scaled_hypot(float a, float b) {
    if (isinf(a) || isinf(b)) return INFINITY;
    if (isnan(a) || isnan(b)) return NAN;
    float scale = max(fabs(a), fabs(b));
    if (scale == 0.0f) return 0.0f;
    float ratio = min(fabs(a), fabs(b)) / scale;
    return scale * sqrt(1.0f + ratio * ratio);
}

float exp_minus_one(float x) {
    if (fabs(x) >= 0.0625f || isnan(x)) return exp(x) - 1.0f;
    return x * (1.0f + x * (0.5f + x * (1.0f / 6.0f + x *
        (1.0f / 24.0f + x * (1.0f / 120.0f + x / 720.0f)))));
}

float log_one_plus(float x) {
    float y = 1.0f + x;
    if (y == 1.0f) return x;
    if (x <= -1.0f || !isfinite(x)) return log(y);
    return log(y) * (x / (y - 1.0f));
}

float real_power(float base, float exponent) {
    if (exponent == 0.0f || base == 1.0f) return 1.0f;
    if (isnan(base) || isnan(exponent)) return NAN;
    if (!signbit(base)) return pow(base, exponent);
    bool integer = isfinite(exponent) && trunc(exponent) == exponent;
    if (!integer && isfinite(exponent) && isfinite(base) && base != 0.0f) return NAN;
    float result = pow(fabs(base), exponent);
    return integer && fmod(fabs(exponent), 2.0f) == 1.0f ? -result : result;
}

BINARY_FLOAT(divide, a / b)
BINARY_FLOAT(modulo, modulo(a, b))
BINARY_FLOAT(power, real_power(a, b))
BINARY_FLOAT(atan2, atan2(a, b))
BINARY_FLOAT(hypot, scaled_hypot(a, b))
BINARY_FLOAT(copysign, copysign(a, b))

#define BINARY_PREDICATE(NAME, EXPRESSION) \
    kernel void na_##NAME(BINARY_PARAMETERS) { \
        uint type = args[0]; \
        uint3 index = broadcast_offsets(i, args + 1, 2); \
        if (type == F32) { CORRESPONDING_INPUTS(float); out[i] = bool(EXPRESSION); } \
        else if (signed_type(type)) { CORRESPONDING_INPUTS(long); out[i] = bool(EXPRESSION); } \
        else { CORRESPONDING_INPUTS(ulong); out[i] = bool(EXPRESSION); } \
    }

BINARY_PREDICATE(eq, a == b)
BINARY_PREDICATE(ne, a != b)
BINARY_PREDICATE(lt, a < b)
BINARY_PREDICATE(le, a <= b)
BINARY_PREDICATE(gt, a > b)
BINARY_PREDICATE(ge, a >= b)
BINARY_PREDICATE(logical_and, truth(a) && truth(b))
BINARY_PREDICATE(logical_or, truth(a) || truth(b))
BINARY_PREDICATE(logical_xor, truth(a) != truth(b))

#define BINARY_INTEGRAL(NAME, OPERATOR) \
    kernel void na_##NAME(BINARY_PARAMETERS) { \
        uint type = args[0]; \
        uint3 index = broadcast_offsets(i, args + 1, 2); \
        if (signed_type(type)) { CORRESPONDING_INPUTS(long); store_number(out, i, type, a OPERATOR b); } \
        else { CORRESPONDING_INPUTS(ulong); store_number(out, i, type, a OPERATOR b); } \
    }

BINARY_INTEGRAL(bit_and, &)
BINARY_INTEGRAL(bit_or, |)
BINARY_INTEGRAL(bit_xor, ^)

#define UNARY_PARAMETERS \
    device const uchar *input [[buffer(0)]], device uchar *out [[buffer(3)]], \
    constant uint *args [[buffer(4)]], uint i [[thread_position_in_grid]]

#define UNARY_FLOAT(NAME, EXPRESSION) \
    kernel void na_##NAME(UNARY_PARAMETERS) { \
        float x = load_number<float>(input, i, args[0]); \
        store_value<float>(out, i, EXPRESSION); \
    }

UNARY_FLOAT(sqrt, sqrt(x))
UNARY_FLOAT(cbrt, copysign(pow(fabs(x), 1.0f / 3.0f), x))
UNARY_FLOAT(exp, exp(x))
UNARY_FLOAT(exp2, exp2(x))
UNARY_FLOAT(expm1, exp_minus_one(x))
UNARY_FLOAT(log, log(x))
UNARY_FLOAT(log2, log2(x))
UNARY_FLOAT(log10, log10(x))
UNARY_FLOAT(log1p, log_one_plus(x))
UNARY_FLOAT(sin, sin(x))
UNARY_FLOAT(cos, cos(x))
UNARY_FLOAT(tan, tan(x))
UNARY_FLOAT(asin, asin(x))
UNARY_FLOAT(acos, acos(x))
UNARY_FLOAT(atan, atan(x))
UNARY_FLOAT(sinh, sinh(x))
UNARY_FLOAT(cosh, cosh(x))
UNARY_FLOAT(tanh, tanh(x))
UNARY_FLOAT(asinh, asinh(x))
UNARY_FLOAT(acosh, acosh(x))
UNARY_FLOAT(atanh, atanh(x))
UNARY_FLOAT(floor, floor(x))
UNARY_FLOAT(ceil, ceil(x))
UNARY_FLOAT(trunc, trunc(x))
UNARY_FLOAT(round, round(x))
UNARY_FLOAT(rint, rint(x))
UNARY_FLOAT(reciprocal, 1.0f / x)
UNARY_FLOAT(rad2deg, x * (180.0f / M_PI_F))
UNARY_FLOAT(deg2rad, x * (M_PI_F / 180.0f))

#define UNARY_NUMBER(NAME, EXPRESSION) \
    kernel void na_##NAME(UNARY_PARAMETERS) { \
        if (args[0] == F32) { float x = load_value<float>(input, i); store_value<float>(out, i, EXPRESSION); } \
        else if (signed_type(args[0])) { long x = load_number<long>(input, i, args[0]); store_number(out, i, args[0], EXPRESSION); } \
        else { ulong x = load_number<ulong>(input, i, args[0]); store_number(out, i, args[0], EXPRESSION); } \
    }

int magnitude(int x) { return x >= 0 ? x : subtract_wrapped(0, x); }
uint magnitude(uint x) { return x; }
long magnitude(long x) { return x >= 0 ? x : subtract_wrapped(long(0), x); }
ulong magnitude(ulong x) { return x; }
float magnitude(float x) { return fabs(x); }

int sign_value(int x) { return (x > 0) - (x < 0); }
uint sign_value(uint x) { return x != 0; }
long sign_value(long x) { return (x > 0) - (x < 0); }
ulong sign_value(ulong x) { return x != 0; }
float sign_value(float x) { return isnan(x) ? x : float((x > 0.0f) - (x < 0.0f)); }

UNARY_NUMBER(square, multiply_wrapped(x, x))
UNARY_NUMBER(abs, magnitude(x))
UNARY_NUMBER(sign, sign_value(x))
UNARY_NUMBER(negate, subtract_wrapped(decltype(x)(0), x))

#define UNARY_PREDICATE(NAME, EXPRESSION) \
    kernel void na_##NAME(UNARY_PARAMETERS) { \
        float x = load_number<float>(input, i, args[0]); \
        out[i] = bool(EXPRESSION); \
    }

UNARY_PREDICATE(isnan, isnan(x))
UNARY_PREDICATE(isfinite, isfinite(x))
UNARY_PREDICATE(isinf, isinf(x))
UNARY_PREDICATE(logical_not, !truth(x))

kernel void na_signbit(UNARY_PARAMETERS) {
    uint type = args[0];
    if (type == F32) out[i] = signbit(load_value<float>(input, i));
    else out[i] = signed_type(type) && load_number<long>(input, i, type) < 0;
}

kernel void na_bit_not(UNARY_PARAMETERS) {
    uint type = args[0];
    if (type == Bool8) out[i] = !input[i];
    else if (signed_type(type)) store_number(out, i, type, ~load_number<long>(input, i, type));
    else store_number(out, i, type, ~load_number<ulong>(input, i, type));
}

kernel void na_cast(UNARY_PARAMETERS) {
    uint source = args[0];
    uint target = args[1];
    if (source == F32 || target == F32) store_number(out, i, target, load_number<float>(input, i, source));
    else if (signed_type(source)) store_number(out, i, target, load_number<long>(input, i, source));
    else store_number(out, i, target, load_number<ulong>(input, i, source));
}

kernel void na_where(device const uchar *mask [[buffer(0)]], device const uchar *yes [[buffer(1)]],
                     device const uchar *no [[buffer(2)]], device uchar *out [[buffer(3)]],
                     constant uint *args [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint3 index = broadcast_offsets(i, args + 1, 3);
    if (mask[index.x]) copy_element(yes, index.y, out, i, args[0]);
    else copy_element(no, index.z, out, i, args[0]);
}

kernel void na_remap(UNARY_PARAMETERS) {
    uint index = args[1];
    uint rank = args[2];
    constant uint *shape = args + 3;
    constant uint *strides = shape + rank;
    uint coordinate_index = i;
    for (uint axis = rank; axis > 0; --axis) {
        uint dim = axis - 1;
        uint coordinate = coordinate_index % shape[dim];
        coordinate_index /= shape[dim];
        index += coordinate * strides[dim];
    }
    copy_element(input, index, out, i, args[0]);
}
