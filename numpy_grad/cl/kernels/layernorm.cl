// Fused LayerNorm over the last dim (length D), one work-group per row.
// Same math as ops.layer_norm:
//   forward:  xhat = (x - mean) * rstd,  y = xhat * gamma + beta
//   backward: dxhat = g * gamma
//             dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))
// The forward saves mean and rstd per row (2 floats), and the backward
// recomputes xhat from them instead of storing a whole (rows, D) array.

#define LWG 64

float ln_reduce(__local float* red, float v) {       // sum over the work-group
    int lid = get_local_id(0);
    red[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = LWG / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float out = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return out;
}

__kernel __attribute__((reqd_work_group_size(LWG, 1, 1)))
void layernorm_fwd(__global const float* X, __global const float* gamma,
                   __global const float* beta, __global float* Y,
                   __global float* MEAN, __global float* RSTD,
                   int D, float eps, int has_beta) {
    int lid = get_local_id(0), row = get_group_id(0);
    __global const float* x = X + row * D;
    __global float* y = Y + row * D;
    __local float red[LWG];

    float s = 0.0f;
    for (int i = lid; i < D; i += LWG) s += x[i];
    float mean = ln_reduce(red, s) / D;

    float v = 0.0f;
    for (int i = lid; i < D; i += LWG) { float c = x[i] - mean; v += c * c; }
    float rstd = rsqrt(ln_reduce(red, v) / D + eps);

    for (int i = lid; i < D; i += LWG) {
        float r = (x[i] - mean) * rstd * gamma[i];
        y[i] = has_beta ? r + beta[i] : r;
    }
    if (lid == 0) { MEAN[row] = mean; RSTD[row] = rstd; }
}

// Writes dx, and GX = g * xhat (summed over rows afterwards: that is dgamma).
__kernel __attribute__((reqd_work_group_size(LWG, 1, 1)))
void layernorm_bwd(__global const float* X, __global const float* gamma,
                   __global const float* G, __global const float* MEAN,
                   __global const float* RSTD, __global float* DX,
                   __global float* GX, int D) {
    int lid = get_local_id(0), row = get_group_id(0), off = row * D;
    float mean = MEAN[row], rstd = RSTD[row];
    __local float red[LWG];

    float s1 = 0.0f, s2 = 0.0f;
    for (int i = lid; i < D; i += LWG) {
        float xhat = (X[off + i] - mean) * rstd;
        float dxhat = G[off + i] * gamma[i];
        s1 += dxhat;
        s2 += dxhat * xhat;
    }
    float m1 = ln_reduce(red, s1) / D;          // mean(dxhat)
    float m2 = ln_reduce(red, s2) / D;          // mean(dxhat * xhat)

    for (int i = lid; i < D; i += LWG) {
        float xhat = (X[off + i] - mean) * rstd;
        float dxhat = G[off + i] * gamma[i];
        DX[off + i] = rstd * (dxhat - m1 - xhat * m2);
        GX[off + i] = G[off + i] * xhat;
    }
}
