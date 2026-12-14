"""Train a small MLP classifier with matmul + softmax on OpenCL.

Run: python examples/mlp_cl.py      (needs `pip install pyopencl` and a GPU driver)

Three spiral arms, 2-D points, 3 classes. The same script runs on NumPy if
you change DEVICE to "cpu"; the losses agree to about 1e-6.
"""

import warnings

import numpy as np

import numpy_grad as ng
from numpy_grad import Tensor
from numpy_grad.nn import Linear, ReLU, Sequential, SGD

DEVICE = "cl"


def spirals(n_per_class=100, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(3):
        r = np.linspace(0.05, 1.0, n_per_class)
        t = np.linspace(c * 4.0, (c + 1) * 4.0, n_per_class) + rng.normal(0, 0.2, n_per_class)
        xs.append(np.stack([r * np.sin(t), r * np.cos(t)], axis=1))
        ys.append(np.full(n_per_class, c))
    return np.concatenate(xs), np.concatenate(ys)


def main():
    ng.set_default_dtype(np.float32)              # the CL kernels are float32
    np.random.seed(0)
    x_np, y_np = spirals()
    onehot = Tensor(np.eye(3)[y_np])              # stays on the host

    # The last layer has no bias, so its matmul output goes straight into
    # softmax on the device. (A bias add has no CL kernel yet: it would bring
    # the logits back to the host first.)
    model = Sequential(Linear(2, 64), ReLU(), Linear(64, 3, bias=False))

    if DEVICE == "cl":
        print("device:", ng.cl.get_device())
        ng.cl.enable(ops=["matmul", "softmax"])   # 1. which kernels may run
        model.to("cl")                            # 2. where the weights live
    x = Tensor(x_np).to(DEVICE)                   # 3. where the input lives

    opt = SGD(model.parameters(), lr=1.0)
    warnings.simplefilter("once")                 # show each fallback warning once
    for step in range(301):
        opt.zero_grad()
        probs = model(x).softmax()                # on CL: matmul -> softmax
        # negative log-likelihood, computed on the host: one explicit copy
        nll = -((probs.to("cpu") * onehot).sum(axis=-1) + 1e-9).log().mean()
        nll.backward()
        opt.step()                                # SGD runs on the device too
        if step % 50 == 0:
            acc = (probs.to("cpu").data.argmax(-1) == y_np).mean()
            print(f"step {step:3d}  loss {float(nll.data):.4f}  acc {acc:.2f}")
        if step == 0 and DEVICE == "cl":
            ng.cl.reset_stats()                   # count one steady-state step

    if DEVICE == "cl":
        print("copies over the last 300 steps:", ng.cl.stats())


if __name__ == "__main__":
    main()
