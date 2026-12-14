// C = op(A) @ op(B), float32, row-major, batched over get_global_id(2).
//
// op(A) is (M, K) and op(B) is (K, N). transA / transB say that the stored
// matrix is the transposed one: A stored as (K, M), B stored as (N, K).
// Backward needs exactly that (dA = G @ B^T, dB = A^T @ G), and reading with
// swapped indices is cheaper than writing a transposed copy first.
//
// One work-item computes one C[r][c]. Work-items come in 16x16 work-groups;
// each group computes one 16x16 tile of C. The group walks along K in steps
// of 16: it copies a 16x16 tile of A and a 16x16 tile of B into fast local
// memory, waits, then every work-item does 16 multiply-adds from local memory.
// Each value read from global memory is reused 16 times.

#define TS 16

__kernel void matmul(__global const float* A, __global const float* B,
                     __global float* C, int M, int N, int K,
                     int transA, int transB) {
    int batch = get_global_id(2);              // which matrix in the batch
    A += batch * M * K;
    B += batch * K * N;
    C += batch * M * N;

    int lr = get_local_id(1);                  // my row inside the tile, 0..15
    int lc = get_local_id(0);                  // my column inside the tile
    int r = get_group_id(1) * TS + lr;         // my row of C
    int c = get_group_id(0) * TS + lc;         // my column of C

    __local float As[TS][TS];                  // shared by the 256 work-items
    __local float Bs[TS][TS + 1];              // +1 column avoids bank conflicts

    float acc = 0.0f;
    for (int t = 0; t < K; t += TS) {
        // each work-item loads ONE element of each tile (0 outside the matrix)
        int ka = t + lc, kb = t + lr;
        As[lr][lc] = (r < M && ka < K) ? (transA ? A[ka * M + r] : A[r * K + ka]) : 0.0f;
        Bs[lr][lc] = (kb < K && c < N) ? (transB ? B[c * K + kb] : B[kb * N + c]) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);          // wait until the whole tile is loaded

        for (int k = 0; k < TS; ++k)
            acc += As[lr][k] * Bs[k][lc];
        barrier(CLK_LOCAL_MEM_FENCE);          // wait before overwriting the tile
    }
    if (r < M && c < N)
        C[r * N + c] = acc;
}
