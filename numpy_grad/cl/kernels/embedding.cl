// Embedding: out[n, :] = table[idx[n], :]. One work-item per output element.
__kernel void embedding_fwd(__global float* out, __global const float* table,
                            __global const int* idx, int D, int total) {
    int i = get_global_id(0);
    if (i >= total) return;
    int n = i / D, d = i % D;
    out[i] = table[idx[n] * D + d];
}

// Backward is a scatter-add: dtable[idx[n], :] += g[n, :]. The same token can
// appear many times in a batch, so several work-items may add into the SAME
// address at once. Plain `+=` would lose updates (read, add, write races).
// OpenCL 1.2 has no atomic float add, so we build one from atomic_cmpxchg:
// read the old value, compute old + v, and write it only if the memory still
// holds the old value; otherwise someone else got there first, so retry.
void atomic_add_float(volatile __global float* p, float v) {
    union { unsigned int u; float f; } old, sum;
    do {
        old.f = *p;
        sum.f = old.f + v;
    } while (atomic_cmpxchg((volatile __global unsigned int*)p, old.u, sum.u) != old.u);
}

__kernel void embedding_bwd(__global float* dtable, __global const float* g,
                            __global const int* idx, int D, int total) {
    int i = get_global_id(0);
    if (i >= total) return;
    int n = i / D, d = i % D;
    atomic_add_float(&dtable[idx[n] * D + d], g[i]);
}
