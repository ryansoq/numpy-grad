// sum_to: sum x (shape X0..X3) down to out (shape O0..O3), where each Oi is
// either Xi (kept) or 1 (summed over). This one kernel does sum(axis=...),
// mean (sum then scale), and "un-broadcasting" a gradient back to a bias shape.
//
// One work-group of RWG work-items per OUTPUT element. The work-items split
// the summed-over elements between them (strided, like softmax.cl), then a
// tree reduction in local memory adds up the RWG partial sums.

#define RWG 64

__kernel __attribute__((reqd_work_group_size(RWG, 1, 1)))
void sum_to(__global float* out, __global const float* x,
            int X0, int X1, int X2, int X3, int O0, int O1, int O2, int O3) {
    int lid = get_local_id(0);
    int o = get_group_id(0);                   // which output element

    // coordinates of this output element (0 in every summed dim)
    int o3 = o % O3, o2 = (o / O3) % O2, o1 = (o / (O3 * O2)) % O1, o0 = o / (O3 * O2 * O1);
    // sizes of the summed dims (1 in every kept dim)
    int R0 = O0 == 1 ? X0 : 1, R1 = O1 == 1 ? X1 : 1;
    int R2 = O2 == 1 ? X2 : 1, R3 = O3 == 1 ? X3 : 1;
    int R = R0 * R1 * R2 * R3;                 // how many inputs add into this output

    float acc = 0.0f;
    for (int r = lid; r < R; r += RWG) {
        int r3 = r % R3, r2 = (r / R3) % R2, r1 = (r / (R3 * R2)) % R1, r0 = r / (R3 * R2 * R1);
        acc += x[(((o0 + r0) * X1 + (o1 + r1)) * X2 + (o2 + r2)) * X3 + (o3 + r3)];
    }

    __local float red[RWG];
    red[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = RWG / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out[o] = red[0];
}
