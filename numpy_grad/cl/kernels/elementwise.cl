// z = a*x + b*y, one work-item per element. Covers +, -, scalar * and
// in-place updates (z may be the same buffer as x).
__kernel void axpby(__global float* z, float a, __global const float* x,
                    float b, __global const float* y, int n) {
    int i = get_global_id(0);
    if (i < n) z[i] = a * x[i] + b * y[i];
}

__kernel void fill(__global float* x, float v, int n) {
    int i = get_global_id(0);
    if (i < n) x[i] = v;
}
