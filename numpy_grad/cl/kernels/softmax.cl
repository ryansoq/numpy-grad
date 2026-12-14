// Row softmax over the last axis. X and Y are (rows, L), row-major.
// One work-group of WG work-items handles one row:
//   1. every work-item scans a strided slice of the row for its max,
//      then a tree reduction in local memory gives the row max m;
//   2. same for sum(exp(x - m));
//   3. every work-item writes its slice of exp(x - m) / sum.

#define WG 64

// Tree reduction: WG values in red[] -> red[0]. Called by all WG work-items.
// is_max = 1 reduces with max, 0 reduces with +.
float reduce_wg(__local float* red, float v, int is_max) {
    int lid = get_local_id(0);
    red[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = WG / 2; s > 0; s >>= 1) {     // 32, 16, 8, 4, 2, 1
        if (lid < s)
            red[lid] = is_max ? fmax(red[lid], red[lid + s]) : red[lid] + red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float out = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);              // red[] may be reused right after
    return out;
}

__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void softmax_fwd(__global const float* X, __global float* Y, int L) {
    int lid = get_local_id(0);
    __global const float* x = X + get_group_id(0) * L;
    __global float* y = Y + get_group_id(0) * L;
    __local float red[WG];

    float m = -INFINITY;
    for (int i = lid; i < L; i += WG) m = fmax(m, x[i]);
    m = reduce_wg(red, m, 1);

    float sum = 0.0f;
    for (int i = lid; i < L; i += WG) sum += exp(x[i] - m);
    sum = reduce_wg(red, sum, 0);

    float inv = 1.0f / sum;
    for (int i = lid; i < L; i += WG) y[i] = exp(x[i] - m) * inv;
}

// Backward: dx = s * (g - sum(g * s)), one row per work-group.
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void softmax_bwd(__global const float* S, __global const float* G,
                 __global float* DX, int L) {
    int lid = get_local_id(0);
    int off = get_group_id(0) * L;
    __local float red[WG];

    float dot = 0.0f;
    for (int i = lid; i < L; i += WG) dot += G[off + i] * S[off + i];
    dot = reduce_wg(red, dot, 0);

    for (int i = lid; i < L; i += WG) DX[off + i] = S[off + i] * (G[off + i] - dot);
}
