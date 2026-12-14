// Elementwise kernels: one work-item per output element.
// Every kernel guards with `if (i < n)`: the global size is rounded up to a
// multiple of the work-group size, so a few extra work-items exist.

// z = a*x + b*y. Covers +, -, scalar * and in-place updates (z may be x).
__kernel void axpby(__global float* z, float a, __global const float* x,
                    float b, __global const float* y, int n) {
    int i = get_global_id(0);
    if (i < n) z[i] = a * x[i] + b * y[i];
}

__kernel void fill(__global float* x, float v, int n) {
    int i = get_global_id(0);
    if (i < n) x[i] = v;
}

// ---------------------------------------------------------------- broadcasting
// Shapes are padded on the left to 4 dims: (d0, d1, d2, d3). The output is
// contiguous; an input is described by one stride per dim, and a stride of 0
// means "this dim is broadcast" (the same element is read again and again).
// Example: a bias of shape (N,) added to (B, T, N) has strides (0, 0, 0, 1).
int offset4(int i, int d1, int d2, int d3, int s0, int s1, int s2, int s3) {
    int i3 = i % d3;  i /= d3;
    int i2 = i % d2;  i /= d2;
    int i1 = i % d1;
    int i0 = i / d1;
    return i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3;
}

#define OP_ADD  0
#define OP_SUB  1
#define OP_MUL  2
#define OP_DIV  3
#define OP_COPY 4      // z = a, read through a's strides: transpose / broadcast_to

__kernel void binary(int op, __global float* z,
                     __global const float* a, __global const float* b, int n,
                     int d1, int d2, int d3,
                     int a0, int a1, int a2, int a3,
                     int b0, int b1, int b2, int b3) {
    int i = get_global_id(0);
    if (i >= n) return;
    float x = a[offset4(i, d1, d2, d3, a0, a1, a2, a3)];
    if (op == OP_COPY) { z[i] = x; return; }
    float y = b[offset4(i, d1, d2, d3, b0, b1, b2, b3)];
    z[i] = op == OP_ADD ? x + y
         : op == OP_SUB ? x - y
         : op == OP_MUL ? x * y
         :                x / y;
}

// ---------------------------------------------------------------- unary
// z = f(x, p), p is a scalar parameter (the constant in x + c, the exponent, ...)
#define U_SCALE 0      // p * x            (neg is p = -1)
#define U_ADDC  1      // x + p
#define U_POW   2      // x ^ p
#define U_GELU  3
#define U_SILU  4
#define U_EXP   5
#define U_LOG   6
#define U_SQRT  7
#define U_RELU  8
#define U_RSUBC 9      // p - x
#define U_RDIVC 10     // p / x

// x^p that also works for negative x when p is a whole number (pow() would give NaN)
float pow_any(float x, float p) {
    return (p == rint(p)) ? pown(x, (int)p) : pow(x, p);
}

#define GELU_C 0.7978845608028654f      // sqrt(2 / pi)

__kernel void unary(int op, __global float* z, __global const float* x,
                    int n, float p) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = x[i];
    float r;
    switch (op) {
        case U_SCALE: r = p * v; break;
        case U_ADDC:  r = v + p; break;
        case U_POW:   r = pow_any(v, p); break;
        case U_GELU:  r = 0.5f * v * (1.0f + tanh(GELU_C * (v + 0.044715f * v * v * v))); break;
        case U_SILU: { float c = clamp(v, -20.0f, 20.0f);
                       r = v / (1.0f + exp(-c)); break; }
        case U_EXP:   r = exp(v); break;
        case U_LOG:   r = log(v); break;
        case U_SQRT:  r = sqrt(v); break;
        case U_RELU:  r = v > 0.0f ? v : 0.0f; break;
        case U_RSUBC: r = p - v; break;
        default:      r = p / v; break;          // U_RDIVC
    }
    z[i] = r;
}

// dx = g * f'(x). For EXP and SQRT, `x` is the forward OUTPUT (e or s),
// which is what the derivative needs.
__kernel void unary_bwd(int op, __global float* dx, __global const float* x,
                        __global const float* g, int n, float p) {
    int i = get_global_id(0);
    if (i >= n) return;
    float v = x[i], d;
    switch (op) {
        case U_POW:   d = p * pow_any(v, p - 1.0f); break;
        case U_GELU: { float t = tanh(GELU_C * (v + 0.044715f * v * v * v));
                       d = 0.5f * (1.0f + t)
                         + 0.5f * v * (1.0f - t * t) * GELU_C * (1.0f + 0.134145f * v * v);
                       break; }
        case U_SILU: { float c = clamp(v, -20.0f, 20.0f);
                       float s = 1.0f / (1.0f + exp(-c));
                       d = s + v * s * (1.0f - s); break; }
        case U_EXP:   d = v; break;
        case U_LOG:   d = 1.0f / v; break;
        case U_SQRT:  d = 0.5f / v; break;
        case U_RELU:  d = v > 0.0f ? 1.0f : 0.0f; break;
        default:      d = -p / (v * v); break;   // U_RDIVC
    }
    dx[i] = g[i] * d;
}

// ---------------------------------------------------------------- masked_fill
// z = mask ? value : x. The mask is a float buffer (1 = fill) read through
// broadcast strides, so one (T, T) causal mask serves every (B, H, T, T) score.
__kernel void masked_fill(__global float* z, __global const float* x,
                          __global const float* mask, int n, float value,
                          int d1, int d2, int d3, int m0, int m1, int m2, int m3) {
    int i = get_global_id(0);
    if (i >= n) return;
    z[i] = mask[offset4(i, d1, d2, d3, m0, m1, m2, m3)] != 0.0f ? value : x[i];
}
