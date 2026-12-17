// Fused cross-entropy, one work-group per row of logits (length V):
//   lse  = log(sum(exp(x))) computed stably as max + log(sum(exp(x - max)))
//   loss_row = lse - x[target]
// The mean over rows is done afterwards by sum_to + a scale.
// Backward: dx = (softmax(x) - onehot(target)) * g / N, recomputing
// softmax from the saved lse instead of storing an (N, V) array.

#define CWG 64

float ce_reduce(__local float* red, float v, int is_max) {
    int lid = get_local_id(0);
    red[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = CWG / 2; s > 0; s >>= 1) {
        if (lid < s)
            red[lid] = is_max ? fmax(red[lid], red[lid + s]) : red[lid] + red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float out = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return out;
}

__kernel __attribute__((reqd_work_group_size(CWG, 1, 1)))
void cross_entropy_fwd(__global const float* X, __global const int* T,
                       __global float* LOSS, __global float* LSE, int V) {
    int lid = get_local_id(0), row = get_group_id(0);
    __global const float* x = X + row * V;
    __local float red[CWG];

    float m = -INFINITY;
    for (int i = lid; i < V; i += CWG) m = fmax(m, x[i]);
    m = ce_reduce(red, m, 1);
    float s = 0.0f;
    for (int i = lid; i < V; i += CWG) s += exp(x[i] - m);
    s = ce_reduce(red, s, 0);

    if (lid == 0) {
        float lse = m + log(s);
        LSE[row] = lse;
        LOSS[row] = lse - x[T[row]];
    }
}

// G stays on the device. g_stride 0: G is the scalar gradient of the mean
// loss (inv_n = 1/N). g_stride 1: reduction="none", G holds one gradient per
// row (inv_n = 1).
__kernel void cross_entropy_bwd(__global const float* X, __global const int* T,
                                __global const float* LSE, __global const float* G,
                                __global float* DX, int V, int total, int g_stride,
                                float inv_n) {
    int i = get_global_id(0);
    if (i >= total) return;
    int row = i / V, j = i % V;
    float p = exp(X[i] - LSE[row]);
    DX[i] = (p - (j == T[row] ? 1.0f : 0.0f)) * G[row * g_stride] * inv_n;
}
