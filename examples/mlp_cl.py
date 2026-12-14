"""Train a small MLP classifier entirely on OpenCL.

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
    model = Sequential(Linear(2, 64), ReLU(), Linear(64, 3))

    if DEVICE == "cl":
        print("device:", ng.cl.get_device())
        ng.cl.enable("all")                       # 1. which kernels may run
        model.to("cl")                            # 2. where the weights live
    x = Tensor(x_np).to(DEVICE)                   # 3. where the data lives (uploaded once)
    onehot = Tensor(np.eye(3)[y_np]).to(DEVICE)

    opt = SGD(model.parameters(), lr=1.0)
    warnings.simplefilter("once")                 # show each fallback warning once
    for step in range(301):
        opt.zero_grad()
        probs = model(x).softmax()                # matmul, + bias, relu, softmax: all CL
        nll = -((probs * onehot).sum(axis=-1) + 1e-9).log().mean()   # still on the device
        nll.backward()                            # every backward kernel on the device too
        opt.step()                                # SGD: p -= lr * grad, on the device
        if step % 50 == 0:
            acc = (probs.to("cpu").data.argmax(-1) == y_np).mean()
            print(f"step {step:3d}  loss {float(nll.data):.4f}  acc {acc:.2f}")
        if step == 0 and DEVICE == "cl":
            ng.cl.reset_stats()                   # count steps 1..300

    if DEVICE == "cl":
        # only the printing above copies anything: loss + probs, 6 times
        print("copies over the last 300 steps:", ng.cl.stats())


if __name__ == "__main__":
    main()
