// AdamW, one work-item per parameter element, same order as nn.AdamW.step:
//   p -= lr * wd * p                      (decoupled weight decay)
//   m  = b1 * m + (1 - b1) * g
//   v  = b2 * v + (1 - b2) * g^2
//   p -= lr * (m / bc1) / (sqrt(v / bc2) + eps)     bc = 1 - beta^t
__kernel void adamw(__global float* p, __global const float* g,
                    __global float* m, __global float* v, int n,
                    float lr, float b1, float b2, float eps, float wd,
                    float bc1, float bc2) {
    int i = get_global_id(0);
    if (i >= n) return;
    float w = p[i] - lr * wd * p[i];
    float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] = w - lr * (mi / bc1) / (sqrt(vi / bc2) + eps);
}

// Gradient clipping without leaving the device, in three launches:
//   1. sumsq:      one work-group per gradient writes sum(g^2) into NORMS[k]
//   2. clip_coef:  one work-item adds the NORMS, writes SCALE[0] and TOTAL[0]
//   3. scale_by:   every gradient is multiplied by SCALE[0] (read on the device)
// No number comes back to the host, so there is no sync in the middle of the step.
#define SWG 256

__kernel __attribute__((reqd_work_group_size(SWG, 1, 1)))
void sumsq(__global const float* g, __global float* NORMS, int k, int n) {
    int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = lid; i < n; i += SWG) s += g[i] * g[i];
    __local float red[SWG];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = SWG / 2; st > 0; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) NORMS[k] = red[0];
}

__kernel void clip_coef(__global const float* NORMS, __global float* SCALE,
                        __global float* TOTAL, int count, float max_norm) {
    if (get_global_id(0) != 0) return;
    float s = 0.0f;
    for (int k = 0; k < count; ++k) s += NORMS[k];
    float total = sqrt(s);
    SCALE[0] = total > max_norm ? max_norm / (total + 1e-8f) : 1.0f;
    TOTAL[0] = total;
}

__kernel void scale_by(__global float* g, __global const float* SCALE, int n) {
    int i = get_global_id(0);
    if (i < n) g[i] *= SCALE[0];
}
