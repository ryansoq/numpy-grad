# OpenCL on the RX 6600 XT: is a GPU backend worth it for nami-lm?

This was an experiment only. numpy-grad itself was not changed. To reproduce it, run
`python benchmarks/opencl_bench.py --batches 8,32,128 --reps 50` (needs `pip install numpy pyopencl`).

## Setup

| | |
|---|---|
| GPU | AMD Radeon RX 6600 XT, OpenCL device `gfx1032`, platform "AMD Accelerated Parallel Processing", OpenCL 2.0 AMD-APP (3652.0) |
| GPU limits | 16 compute units, max work-group 256, 8176 MiB, 64 KiB local memory, 2428 MHz |
| CPU | i7-4770K, NumPy 2.5.5 with OpenBLAS 0.3.34, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4` |
| Software | Python 3.14, pyopencl 2026.1.5 (Windows wheel from pip, works out of the box) |
| Model sizes | d_model 96, d_ff 256, 6 heads (head dim 16), seq 64, vocab 4125, float32 |
| Date | 2026-12-14. No `train.py` was running during the CPU timings. An Android emulator (`ld9boxheadless`) was using about 2 of the 8 hardware threads the whole time, so the CPU numbers are somewhat pessimistic and noisy. |

The kernels are plain OpenCL C in `opencl_bench.py`:
- `mm_tiled`: a 16x16 local-memory tiled matmul.
- `mm_reg`: a 64x64 tile per work-group with a 4x4 register block per thread.
- `softmax_rows`: one work-group per row, with tree reductions.

There is no clBLAS or CLBlast. Each matmul uses whichever of the two kernels was faster for that shape. Every result is checked against NumPy.

### What the columns mean
- **cpu**: NumPy on the host (`np.matmul(out=)`, and the softmax exactly as `ops.softmax` computes it).
- **gpu pipe**: data stays on the device, 20 launches are queued, then one `finish()`; the time shown is per launch. This is what a device-resident training step would see, because ops are queued and the host syncs only once per step.
- **gpu dev+sync**: data on the device, but `finish()` is called after every op. Each sync costs about 90 µs.
- **gpu copy**: upload the inputs, run the kernel and download the output on every call. This is what you get by swapping one op to the GPU while the tensors stay in NumPy.

Times are medians in µs over 50 runs. Speedup is cpu time divided by gpu time.

### Fixed overheads (measured)
| | µs |
|---|---|
| Empty kernel launch + `finish()` | 90 |
| 4-byte device-to-host read | 90 |
| 10 queued empty launches + 1 `finish()` | 114 (about 2–3 µs per extra launch) |
| Host-to-device or device-to-host bandwidth, pageable memory | about 2.5–3 GB/s (e.g. the 8.4 MB head output reads back in about 3 ms) |

**pyopencl pitfall.** If a kernel's scalar arguments are passed as untyped `np.int32(...)`, each launch costs about **105 µs** of Python time. After `kernel.set_scalar_arg_dtypes(...)`, plain Python ints cost about **2 µs**. The first draft of this benchmark showed the GPU losing everywhere because of this. Any backend must declare the scalar types.

## Results

| batch | op | cpu µs | gpu pipe µs | gpu dev+sync µs (tiled/reg) | gpu copy µs | pipe speedup | dev+sync speedup | copy speedup |
|---|---|---|---|---|---|---|---|---|
| 8 | qkv/out proj (512,96)x(96,96) | 86 | 17 | 97/110 | 544 | 5.1x | 0.89x | 0.16x |
| 8 | ffn up (512,96)x(96,256) | 178 | 23 | 111/95 | 724 | 7.8x | 1.9x | 0.25x |
| 8 | ffn down (512,256)x(256,96) | 178 | 35 | 106/113 | 683 | 5.1x | 1.7x | 0.26x |
| 8 | dW ffn (256,512)x(512,96) | 200 | 36 | 113/148 | 693 | 5.6x | 1.8x | 0.29x |
| 8 | head (512,96)x(96,4125) | 2849 | 113 | 440/196 | 3650 | 25x | 15x | 0.78x |
| 8 | attn QKᵀ (48,64,16)x(48,16,64) | 138 | 16 | 99/93 | 766 | 8.5x | 1.5x | 0.18x |
| 8 | attn PV (48,64,64)x(48,64,16) | 134 | 14 | 93/108 | 731 | 9.7x | 1.4x | 0.18x |
| 8 | softmax (48,64,64) | 1430 | 18 | 89 | 790 | 78x | 16x | 1.8x |
| 32 | qkv/out proj (2048,96)x(96,96) | 249 | 24 | 125/112 | 956 | 10x | 2.2x | 0.26x |
| 32 | ffn up (2048,96)x(96,256) | 559 | 37 | 172/127 | 1302 | 15x | 4.4x | 0.43x |
| 32 | ffn down (2048,256)x(256,96) | 601 | 52 | 172/128 | 1200 | 12x | 4.7x | 0.50x |
| 32 | dW ffn (256,2048)x(2048,96) | 730 | 103 | 180/302 | 1344 | 7.1x | 4.1x | 0.54x |
| 32 | head (2048,96)x(96,4125) | 11934 | 395 | 1443/526 | 10089 | 30x | 23x | 1.2x |
| 32 | attn QKᵀ (192,64,16)x(192,16,64) | 652 | 35 | 107/107 | 1579 | 19x | 6.1x | 0.41x |
| 32 | attn PV (192,64,64)x(192,64,16) | 727 | 32 | 107/121 | 1573 | 22x | 6.8x | 0.46x |
| 32 | softmax (192,64,64) | 5827 | 43 | 108 | 1725 | 134x | 54x | 3.4x |
| 128 | qkv/out proj (8192,96)x(96,96) | 1040 | 65 | 228/142 | 2040 | 16x | 7.3x | 0.51x |
| 128 | ffn up (8192,96)x(96,256) | 2518 | 108 | 427/187 | 3736 | 23x | 13x | 0.67x |
| 128 | ffn down (8192,256)x(256,96) | 2508 | 140 | 420/215 | 3890 | 18x | 12x | 0.64x |
| 128 | dW ffn (256,8192)x(8192,96) | 3038 | 393 | 469/1009 | 4097 | 7.7x | 6.5x | 0.74x |
| 128 | head (8192,96)x(96,4125) | 45864 | 1594 | 5243/1655 | 31695 | 29x | 28x | 1.4x |
| 128 | attn QKᵀ (768,64,16)x(768,16,64) | 3006 | 56 | 190/136 | 5308 | 54x | 22x | 0.57x |
| 128 | attn PV (768,64,64)x(768,64,16) | 3152 | 111 | 266/210 | 5650 | 28x | 15x | 0.56x |
| 128 | softmax (768,64,64) | 23813 | 146 | 234 | 7309 | 163x | 102x | 3.3x |

Throughput: the simple register-blocked kernel reaches 3.6–4.1 TFLOP/s on the head matmul. That is roughly 35–40% of the card's fp32 peak, so a tuned GEMM could do better, but it is already far ahead of the CPU. The CPU reaches 110–140 GFLOP/s.

### What the numbers say
1. **Copying on every call loses for nearly every op.** All the d_model-sized matmuls run 0.16x–0.74x of CPU speed even at batch 128. Only the vocab head (from batch 32) and softmax win, because their CPU cost is large. Swapping single ops to the GPU while the data stays in NumPy would make training slower.
2. **Data kept on the device wins at every batch size, including batch 8.** With ops queued, matmuls run 5–10x faster at batch 8, 10–22x at batch 32 and 16–54x at batch 128. Below about 64 KFLOP of work per op the GPU time is pure launch cost (about 15–20 µs per op), so at batch 8 the GPU is mostly idle and limited by launches.
3. **Syncing after every op (≈90 µs) erases most of the gain at batch 8.** At batch 8, dev+sync gives only 0.9–1.9x on the small matmuls. The design must not read anything back mid-step: no `.item()`, no NumPy-side shape logic on values, and only the loss read back once per step.
4. **Softmax is the CPU's worst op.** At batch 8, `ops.softmax` costs 1.4 ms for 48×64×64. That is more than all the other per-layer matmuls together, because it makes four single-threaded NumPy passes plus temporaries. A quick test shows that an in-place NumPy version (`np.exp(e, out=e); e /= ...`) is about 40% faster. That is a free CPU win, separate from OpenCL.
5. The `dW = Xᵀ·dY` shape (K = batch·seq, large) is where the simple kernels are weakest: only about 1 TFLOP/s, and the register kernel is slower than the tiled one there. Splitting the reduction over K (split-K) would fix this if it ever matters.

### Rough per-step estimate (extrapolated, not measured)
This adds up only the ops measured above. It assumes 4 layers of forward (q/k/v/o, FFN up and down, QKᵀ, PV, softmax) plus the head, with backward at about 2x forward:

| batch | CPU (these ops) | GPU, device-resident (these ops) |
|---|---|---|
| 8 | ≈ 37 ms | ≈ 2.5 ms |
| 128 | ≈ 600 ms | ≈ 15 ms |

A real device-resident step also needs about 200–400 more small kernels: layernorm, GELU, adds, dropout masks, cross-entropy, embedding gather/scatter and the AdamW update. At about 3–20 µs each that adds roughly 2–6 ms, plus numpy-grad's own Python graph overhead, which is the same on either backend. So at batch 8 a realistic target is **about 3–5x faster per step**, limited by Python and launches. At batch 32–128 the gain should be **about 10x or more per example**, and the GPU stays nearly idle until about batch 32.

## Recommendation

**Yes, an OpenCL backend is worth it, but only if the data lives on the device for the whole training step.** Moving single ops to the GPU while tensors stay in NumPy is a net loss (point 1). With device-resident tensors the GPU wins even at today's batch 8, and the win grows quickly with batch size. **Batch 32 or more** is where it clearly pays off. At batch 32 the measured ops take about 4.7 ms per step on the GPU, against about 2.5 ms at batch 8, because batch 8 is launch-bound. So 4x the examples costs less than 2x the time. Moving to the GPU and raising the batch to 32–64 at the same time is where the big gain in examples per second comes from. Learning rate and warmup will need re-tuning for the larger batch.

Before any of this, apply the in-place NumPy softmax (point 4). It costs almost nothing.

### Design sketch (owner constraint: optional, teaching-first, inside numpy-grad, NumPy stays the default and reference, CL can be switched on per op, same autograd)

**Module layout**
```
numpy_grad/
  tensor.py          # unchanged API; Tensor.data may be np.ndarray OR cl.ClArray
  ops.py             # unchanged: the NumPy reference implementation of every op
  cl/                # optional; importing numpy_grad never imports pyopencl
    __init__.py      # enable(ops=...), disable(), is_enabled(op); lazy pyopencl import
    device.py        # one Context + one CommandQueue; ClArray (buffer, shape, dtype);
                     # to_device(np) / to_host(cl); counts host<->device copies
    kernels/
      matmul.cl      # the 16x16 tiled kernel first (≈25 readable lines), register-blocked later
      softmax.cl     # one work-group per row
      elementwise.cl # add/mul/gelu/... later, generated from one template
    ops_cl.py        # CL forward + backward for each op, side by side with ops.py
README_CL.md         # the beginner's tour (see below)
```

**How an op picks NumPy or CL.** Each op in `ops.py` gets one dispatch line at the top:
```python
def matmul(a, b):
    if _cl.wants("matmul", a, b):      # enabled for this op AND an input is on the device
        return _cl_ops.matmul(a, b)    # builds the same Tensor/_bw closure, on CL buffers
    ...unchanged NumPy code...
```
- `ng.cl.enable(ops=["matmul", "softmax"])` turns on individual ops. `ng.cl.enable("all")` turns on every op that has a CL kernel.
- An op that is not enabled, or has no kernel yet, falls back to NumPy. Its inputs are copied to the host, and the copy is **counted and warned about once per op name**. This lets a learner see exactly which op is causing transfers.
- The autograd stays the same: the CL op returns a normal `Tensor` with `_parents` and a `_bw` closure, and that closure calls CL kernels too. `backward()`, `_accum` and the topological sort in `tensor.py` don't change; `_accum` only needs `+=` to work on `ClArray`.

**Where data lives**
- The device is chosen by the tensor, not by a global switch: `x.to("cl")` / `x.to("cpu")` (or `model.to("cl")` for all parameters).
- Parameters, gradients and optimizer state live on the device. Only the token ids go up each step, and only the scalar loss comes back once per step.
- Per-op enabling decides which kernels run. Device placement decides where the bytes are. Keeping these two separate is the teaching point: the benchmark shows that the first without the second is slower.

**Which ops first** (the order follows the measured wins and keeps the step on the device)
1. `matmul` (2D and batched) plus its backward (two more matmuls with transposed operands; add a transpose flag to the kernel instead of materialising `swapaxes`).
2. `softmax` plus its backward (one row-reduction kernel).
3. Elementwise and broadcast ops (`add`, `mul`, `gelu`, `masked_fill`, scale), the fused `layer_norm` forward and backward, and `sum` / `mean` reductions. Without these, the step keeps crossing PCIe.
4. Embedding gather and scatter-add, cross-entropy, and AdamW as a single fused kernel over each parameter buffer.

Up to step 2, the honest result for a learner is that it runs but is not faster. After step 4, nami-lm should run fully on the device.

**What a beginner reads first**
1. `README_CL.md`: one page with the three-column table above (cpu / copy / pipe). It explains why "where the data lives" matters more than "how fast the kernel is", and covers the two pyopencl pitfalls: untyped scalar arguments, and syncing on every op.
2. `cl/kernels/matmul.cl` (the 16x16 tiled kernel) next to `ops.matmul`.
3. `cl/ops_cl.py::matmul`: forward and backward in about 30 lines, mirroring `ops.py`.
4. `cl/device.py`: buffers, the queue, and the transfer counter.

Correctness tests reuse the existing NumPy ops as the reference: for each enabled op, check that `cl_op(x).to("cpu")` matches `np_op(x)` within 1e-4, both forward and gradient. Mark them skipped when pyopencl or a GPU is absent.
