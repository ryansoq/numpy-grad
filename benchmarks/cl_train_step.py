"""One small training step end to end: NumPy vs OpenCL (matmul + softmax enabled).

Usage:  python benchmarks/cl_train_step.py [--batches 8,32] [--steps 10]

Model: a 2-layer nami-lm-sized transformer (d_model 96, 6 heads, d_ff 256,
seq 64, vocab 4125), float32, AdamW, cross-entropy. One step = forward +
backward + optimizer update, timed wall-clock (median over --steps after
2 warm-up steps). The CL run puts every parameter on the device with
model.to("cl"); every op without a CL kernel falls back to NumPy, and the
transfers this causes are counted and printed per step.
"""
import argparse
import os
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy_grad as ng                                     # noqa: E402
from numpy_grad import Tensor, nn                           # noqa: E402

D, H, FF, T, V, LAYERS = 96, 6, 256, 64, 4125, 2


class TinyLM(nn.Module):
    def __init__(self):
        self.emb = nn.Embedding(V, D)
        self.blocks = [nn.TransformerBlock(D, H, FF) for _ in range(LAYERS)]
        self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, ids):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


def cpu_load_percent():
    """Total CPU load over ~3 s (Windows typeperf); None elsewhere."""
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["typeperf", r"\Processor(_Total)\% Processor Time",
                              "-sc", "3"], capture_output=True, text=True, timeout=20).stdout
        vals = [float(l.split(",")[1].strip('"')) for l in out.splitlines()
                if l.startswith('"') and l.count(",") == 1 and "Processor" not in l]
        return sum(vals) / len(vals) if vals else None
    except Exception:
        return None


def run(device, batch, steps):
    np.random.seed(0)
    model = TinyLM()
    if device == "cl":
        model.to("cl")
    opt = nn.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    ids = rng.integers(0, V, size=(batch, T + 1))
    times, losses = [], []
    for i in range(steps + 2):
        if i == 2:
            ng.cl.reset_stats()
        t0 = time.perf_counter()
        opt.zero_grad()
        logits = model(ids[:, :-1])
        loss = nn.cross_entropy(logits, ids[:, 1:])
        loss.backward()
        opt.step()
        if device == "cl":
            ng.cl.finish()
        dt = time.perf_counter() - t0
        losses.append(float(loss.data))
        if i >= 2:
            times.append(dt)
    s = ng.cl.stats()
    per = {k: s[k] / steps for k in ("uploads", "downloads", "bytes_up", "bytes_down")}
    per["fallback_ops"] = sum(s["fallbacks"].values()) / steps
    return statistics.median(times) * 1e3, losses, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="8,32")
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    ng.set_default_dtype(np.float32)
    warnings.simplefilter("ignore")              # fallbacks are counted below
    print(f"device: {ng.cl.get_device()}")
    print(f"CPU load before: {cpu_load_percent()}%")
    ng.cl.enable(ops=["matmul", "softmax"])
    print("| batch | cpu ms/step | cl ms/step | cl/cpu | uploads/step | downloads/step "
          "| MB up+down/step | NumPy fallbacks/step | loss diff (step 1..n) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for b in [int(x) for x in args.batches.split(",")]:
        cpu_ms, cpu_l, _ = run("cpu", b, args.steps)
        cl_ms, cl_l, per = run("cl", b, args.steps)
        diff = max(abs(x - y) for x, y in zip(cpu_l, cl_l))
        mb = (per["bytes_up"] + per["bytes_down"]) / 1e6
        print(f"| {b} | {cpu_ms:.1f} | {cl_ms:.1f} | {cl_ms / cpu_ms:.2f}x "
              f"| {per['uploads']:.0f} | {per['downloads']:.0f} | {mb:.1f} "
              f"| {per['fallback_ops']:.0f} | {diff:.1e} |")
    print(f"CPU load after: {cpu_load_percent()}%")


if __name__ == "__main__":
    main()
