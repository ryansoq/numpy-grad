"""OpenCL vs NumPy micro-benchmark at nami-lm sizes (experiment only).

Usage:  python benchmarks/opencl_bench.py [--batches 8,32,128] [--reps 50] [--no-cpu]

Times (median, microseconds):
  cpu       NumPy float32 on the host
  pipe      GPU, 20 launches queued then one finish(), per launch (data on device,
            no per-op sync: what a device-resident training step would see)
  dev       GPU kernel(s) only, inputs/outputs already on device (enqueue + finish)
  copy      upload inputs + kernel + download output, every call
Correctness is checked against NumPy for every op.
"""
import argparse
import os
import statistics
import time

import numpy as np
import pyopencl as cl

PIPE = 20  # launches queued back-to-back per finish() for the "pipe" column

KSRC = r"""
// ---- simple 16x16 local-memory tiled matmul, batched over dim z ----
#define TS 16
__kernel void mm_tiled(__global const float* A, __global const float* B, __global float* C,
                       int M, int N, int K, int sA, int sB, int sC) {
    int b = get_global_id(2);
    A += b * sA; B += b * sB; C += b * sC;
    int lr = get_local_id(1), lc = get_local_id(0);
    int r = get_group_id(1) * TS + lr, c = get_group_id(0) * TS + lc;
    __local float As[TS][TS], Bs[TS][TS + 1];
    float acc = 0.0f;
    for (int t = 0; t < K; t += TS) {
        As[lr][lc] = (r < M && t + lc < K) ? A[r * K + t + lc] : 0.0f;
        Bs[lr][lc] = (t + lr < K && c < N) ? B[(t + lr) * N + c] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TS; ++k) acc += As[lr][k] * Bs[k][lc];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (r < M && c < N) C[r * N + c] = acc;
}

// ---- register-blocked: 64x64 C tile per 16x16 work-group, 4x4 per thread ----
#define BM 64
#define BN 64
#define BK 16
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void mm_reg(__global const float* A, __global const float* B, __global float* C,
            int M, int N, int K, int sA, int sB, int sC) {
    int b = get_global_id(2);
    A += b * sA; B += b * sB; C += b * sC;
    int tx = get_local_id(0), ty = get_local_id(1);
    int tid = ty * 16 + tx;
    int row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;
    __local float As[BK][BM + 1];   // transposed A tile
    __local float Bs[BK][BN + 1];
    float acc[4][4] = {{0}};
    for (int t = 0; t < K; t += BK) {
        // 64x16 A tile = 1024 floats, 256 threads -> 4 each
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int ar = idx / BK, ak = idx % BK;
            int gr = row0 + ar, gk = t + ak;
            As[ak][ar] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
            int bk = idx / BN, bc = idx % BN;
            int gk2 = t + bk, gc = col0 + bc;
            Bs[bk][bc] = (gk2 < K && gc < N) ? B[gk2 * N + gc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < BK; ++k) {
            float a[4], bb[4];
            for (int i = 0; i < 4; ++i) a[i] = As[k][ty + 16 * i];
            for (int j = 0; j < 4; ++j) bb[j] = Bs[k][tx + 16 * j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * bb[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; ++i) {
        int r = row0 + ty + 16 * i;
        if (r >= M) continue;
        for (int j = 0; j < 4; ++j) {
            int c = col0 + tx + 16 * j;
            if (c < N) C[r * N + c] = acc[i][j];
        }
    }
}

// ---- row softmax, one work-group (64 threads) per row of length L ----
__kernel void softmax_rows(__global const float* X, __global float* Y, int L) {
    int row = get_group_id(0), lid = get_local_id(0), ls = get_local_size(0);
    __global const float* x = X + row * L;
    __global float* y = Y + row * L;
    __local float red[256];
    float m = -INFINITY;
    for (int i = lid; i < L; i += ls) m = fmax(m, x[i]);
    red[lid] = m; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ls / 2; s > 0; s >>= 1) { if (lid < s) red[lid] = fmax(red[lid], red[lid + s]); barrier(CLK_LOCAL_MEM_FENCE); }
    m = red[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int i = lid; i < L; i += ls) sum += exp(x[i] - m);
    red[lid] = sum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ls / 2; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float inv = 1.0f / red[0];
    for (int i = lid; i < L; i += ls) y[i] = exp(x[i] - m) * inv;
}

__kernel void noop(__global float* x) { }
"""


def median_us(fn, reps, warm=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e6


def cpu_softmax(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


class Gpu:
    def __init__(self):
        plat = [p for p in cl.get_platforms() if p.get_devices(cl.device_type.GPU)][0]
        self.dev = plat.get_devices(cl.device_type.GPU)[0]
        self.ctx = cl.Context([self.dev])
        self.q = cl.CommandQueue(self.ctx)
        self.prg = cl.Program(self.ctx, KSRC).build()
        self.k_tiled = cl.Kernel(self.prg, "mm_tiled")
        self.k_reg = cl.Kernel(self.prg, "mm_reg")
        self.k_soft = cl.Kernel(self.prg, "softmax_rows")
        self.k_noop = cl.Kernel(self.prg, "noop")
        # Declaring scalar types up front matters a lot: passing np.int32 objects
        # untyped costs ~100 us per launch in pyopencl; typed Python ints ~2 us.
        for k in (self.k_tiled, self.k_reg):
            k.set_scalar_arg_dtypes([None, None, None] + [np.int32] * 6)
        self.k_soft.set_scalar_arg_dtypes([None, None, np.int32])
        self.mf = cl.mem_flags

    def buf(self, a):
        return cl.Buffer(self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=a)

    def empty(self, nbytes):
        return cl.Buffer(self.ctx, self.mf.READ_WRITE, nbytes)

    def mm_launch(self, kind, dA, dB, dC, Bt, M, N, K):
        args = (dA, dB, dC, M, N, K, M * K, K * N, M * N)
        if kind == "tiled":
            gs = ((N + 15) // 16 * 16, (M + 15) // 16 * 16, Bt)
            self.k_tiled(self.q, gs, (16, 16, 1), *args)
        else:
            gs = ((N + 63) // 64 * 16, (M + 63) // 64 * 16, Bt)
            self.k_reg(self.q, gs, (16, 16, 1), *args)

    def softmax_launch(self, dX, dY, rows, L):
        ls = 64
        self.k_soft(self.q, (rows * ls,), (ls,), dX, dY, L)


def bench_matmul(g, name, Bt, M, K, N, reps, do_cpu):
    rng = np.random.default_rng(0)
    shapeA = (Bt, M, K) if Bt > 1 else (M, K)
    shapeB = (Bt, K, N) if Bt > 1 else (K, N)
    A = rng.standard_normal(shapeA, dtype=np.float32)
    B = rng.standard_normal(shapeB, dtype=np.float32) * 0.1
    C = np.empty(shapeA[:-1] + (N,), np.float32)
    ref = A @ B
    dA, dB, dC = g.buf(A), g.buf(B), g.empty(C.nbytes)
    res = {"op": name, "flop": 2.0 * Bt * M * N * K}
    best = None
    for kind in ("tiled", "reg"):
        g.mm_launch(kind, dA, dB, dC, Bt, M, N, K)
        cl.enqueue_copy(g.q, C, dC)
        g.q.finish()
        err = np.abs(C - ref).max() / (np.abs(ref).max() + 1e-12)
        assert err < 1e-4, (name, kind, err)

        def dev(kind=kind):
            g.mm_launch(kind, dA, dB, dC, Bt, M, N, K)
            g.q.finish()
        t = median_us(dev, reps)
        res["dev_" + kind] = t
        if best is None or t < res["dev"]:
            best, res["dev"] = kind, t
    res["kernel"] = best

    def pipe():
        for _ in range(PIPE):
            g.mm_launch(best, dA, dB, dC, Bt, M, N, K)
        g.q.finish()
    res["pipe"] = median_us(pipe, max(5, reps // 5)) / PIPE

    def copy():
        cl.enqueue_copy(g.q, dA, A)
        cl.enqueue_copy(g.q, dB, B)
        g.mm_launch(best, dA, dB, dC, Bt, M, N, K)
        cl.enqueue_copy(g.q, C, dC)  # blocking read
    res["copy"] = median_us(copy, reps)
    if do_cpu:
        out = np.empty_like(C)
        res["cpu"] = median_us(lambda: np.matmul(A, B, out=out), reps)
    return res


def bench_softmax(g, name, rows_shape, reps, do_cpu):
    rng = np.random.default_rng(1)
    X = rng.standard_normal(rows_shape, dtype=np.float32) * 3
    Y = np.empty_like(X)
    L = rows_shape[-1]
    rows = X.size // L
    dX, dY = g.buf(X), g.empty(Y.nbytes)
    g.softmax_launch(dX, dY, rows, L)
    cl.enqueue_copy(g.q, Y, dY)
    assert np.abs(Y - cpu_softmax(X)).max() < 1e-5
    res = {"op": name, "flop": 0, "kernel": "softmax"}

    def dev():
        g.softmax_launch(dX, dY, rows, L)
        g.q.finish()
    res["dev"] = median_us(dev, reps)

    def pipe():
        for _ in range(PIPE):
            g.softmax_launch(dX, dY, rows, L)
        g.q.finish()
    res["pipe"] = median_us(pipe, max(5, reps // 5)) / PIPE

    def copy():
        cl.enqueue_copy(g.q, dX, X)
        g.softmax_launch(dX, dY, rows, L)
        cl.enqueue_copy(g.q, Y, dY)
    res["copy"] = median_us(copy, reps)
    if do_cpu:
        res["cpu"] = median_us(lambda: cpu_softmax(X), reps)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="8,32,128")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--no-cpu", action="store_true")
    a = ap.parse_args()
    g = Gpu()
    d = g.dev
    print(f"# device: {d.name} | {d.platform.name} | CU {d.max_compute_units} | "
          f"max WG {d.max_work_group_size} | {d.global_mem_size >> 20} MiB | {d.max_clock_frequency} MHz")
    print(f"# numpy {np.__version__}, threads env OMP={os.environ.get('OMP_NUM_THREADS')} "
          f"OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')}")

    dn = g.empty(4)
    def noop():
        g.k_noop(g.q, (1,), None, dn)
        g.q.finish()
    print(f"# empty kernel launch+finish: {median_us(noop, 200):.1f} us")
    tiny = np.zeros(1, np.float32)
    print(f"# 4-byte read round trip: {median_us(lambda: cl.enqueue_copy(g.q, tiny, dn), 200):.1f} us")
    def ten_noops():
        for _ in range(10):
            g.k_noop(g.q, (1,), None, dn)
        g.q.finish()
    print(f"# 10 queued launches + 1 finish: {median_us(ten_noops, 100):.1f} us")

    D, F, H, V, T = 96, 256, 6, 4125, 64
    hd = D // H
    print()
    print("| batch | op | cpu us | gpu pipe us | gpu dev+sync us (tiled/reg) | gpu copy us | pipe speedup | dev speedup | copy speedup | pipe GFLOP/s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for Bsz in [int(x) for x in a.batches.split(",")]:
        R = Bsz * T
        rows = []
        rows.append(bench_matmul(g, f"qkv/out proj ({R},{D})x({D},{D})", 1, R, D, D, a.reps, not a.no_cpu))
        rows.append(bench_matmul(g, f"ffn up ({R},{D})x({D},{F})", 1, R, D, F, a.reps, not a.no_cpu))
        rows.append(bench_matmul(g, f"ffn down ({R},{F})x({F},{D})", 1, R, F, D, a.reps, not a.no_cpu))
        rows.append(bench_matmul(g, f"dW ffn ({F},{R})x({R},{D})", 1, F, R, D, a.reps, not a.no_cpu))
        rows.append(bench_matmul(g, f"head ({R},{D})x({D},{V})", 1, R, D, V, a.reps, not a.no_cpu))
        rows.append(bench_matmul(g, f"attn QK^T ({Bsz*H},{T},{hd})x({Bsz*H},{hd},{T})", Bsz * H, T, hd, T, a.reps, not a.no_cpu))
        rows.append(bench_matmul(g, f"attn PV ({Bsz*H},{T},{T})x({Bsz*H},{T},{hd})", Bsz * H, T, T, hd, a.reps, not a.no_cpu))
        rows.append(bench_softmax(g, f"softmax ({Bsz*H},{T},{T})", (Bsz * H, T, T), a.reps, not a.no_cpu))
        for r in rows:
            cpu = r.get("cpu")
            dev_s = f"{r['dev']:.0f}" if "dev_tiled" not in r else f"{r['dev_tiled']:.0f}/{r['dev_reg']:.0f}"
            sp = f"{cpu / r['dev']:.2f}x" if cpu else "-"
            spc = f"{cpu / r['copy']:.2f}x" if cpu else "-"
            spp = f"{cpu / r['pipe']:.2f}x" if cpu else "-"
            gf = f"{r['flop'] / r['pipe'] / 1e3:.0f}" if r["flop"] else "-"
            cs = f"{cpu:.0f}" if cpu else "-"
            print(f"| {Bsz} | {r['op']} | {cs} | {r['pipe']:.0f} | {dev_s} | {r['copy']:.0f} | {spp} | {sp} | {spc} | {gf} |", flush=True)


if __name__ == "__main__":
    main()
