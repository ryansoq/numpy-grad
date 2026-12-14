"""OpenCL backend: every CL op must match the NumPy reference (ops.py),
forward and backward. Skipped when pyopencl or an OpenCL device is absent."""

import subprocess
import sys
import warnings

import numpy as np
import pytest

import numpy_grad as ng
from numpy_grad import Tensor, ops
from numpy_grad.nn import AdamW, Linear, ReLU, SGD, Sequential


def test_import_does_not_load_pyopencl():
    # runs everywhere, with or without pyopencl
    code = "import sys, numpy_grad; print('pyopencl' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


needs_cl = pytest.mark.skipif(not ng.cl.available(), reason="pyopencl / OpenCL device absent")


@pytest.fixture
def cl32():
    """float32 default, matmul + softmax enabled, fresh counters."""
    prev = ng.set_default_dtype(np.float32)
    ng.cl.enable(ops=["matmul", "softmax"])
    ng.cl.reset_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # fallback warnings are tested separately
        yield
    ng.cl.disable()
    ng.set_default_dtype(prev)


def close(got, ref, tol=1e-4):
    """Max error relative to the reference's scale (float32 vs float64 ref)."""
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    err = np.abs(got - ref).max() / (np.abs(ref).max() + 1e-12)
    assert err < tol, err


def run_both(f, *arrays, grad_seed=0):
    """f(*Tensors) -> Tensor. Run once on NumPy (float64) and once with the
    inputs on the device. Return (cl_out, np_out, cl_grads, np_grads)."""
    rng = np.random.default_rng(grad_seed)
    prev = ng.set_default_dtype(np.float64)
    ts = [Tensor(a.astype(np.float64), requires_grad=True) for a in arrays]
    y = f(*ts)
    g = rng.standard_normal(y.shape)
    y.backward(g)
    ref = (y.data, [t.grad for t in ts])
    ng.set_default_dtype(prev)

    ts = [Tensor(a, requires_grad=True).to("cl") for a in arrays]
    y = f(*ts)
    if y.device == "cl":
        y.backward(ng.cl.upload(g))
        out = y.data.to_host()
    else:                               # the last op fell back to NumPy
        y.backward(g.astype(np.float32))
        out = y.data
    return (out, ref[0], [t.grad.to_host() for t in ts], ref[1])


def check(f, *shapes, seed=0, scale=1.0, tol=1e-4):
    rng = np.random.default_rng(seed)
    arrays = [(rng.standard_normal(s) * scale).astype(np.float32) for s in shapes]
    out, ref, grads, ref_grads = run_both(f, *arrays, grad_seed=seed)
    close(out, ref, tol)
    for g, rg in zip(grads, ref_grads):
        close(g, rg, tol)


# (a shape, b shape): 2-D, folded leading dims, batched, odd sizes, and the
# nami-lm sizes (batch 8, seq 64, d_model 96, 6 heads x 16, d_ff 256, vocab 4125)
MATMUL_SHAPES = [
    ((1, 1), (1, 1)),
    ((5, 7), (7, 3)),
    ((17, 33), (33, 15)),
    ((3, 10, 20), (20, 9)),          # (B, T, D) @ (D, N): leading dims folded
    ((4, 9, 13), (4, 13, 6)),        # batched
    ((2, 3, 5, 7), (2, 3, 7, 4)),    # 4-D batched (attention layout)
    ((512, 96), (96, 96)),           # q/k/v/o projection
    ((8, 64, 96), (96, 256)),        # FFN up
    ((8, 64, 256), (256, 96)),       # FFN down
    ((512, 96), (96, 4125)),         # vocab head
    ((8, 6, 64, 16), (8, 6, 16, 64)),  # Q K^T
    ((8, 6, 64, 64), (8, 6, 64, 16)),  # P V
]


@needs_cl
@pytest.mark.parametrize("sa,sb", MATMUL_SHAPES)
def test_matmul_matches_numpy(cl32, sa, sb):
    check(lambda a, b: a @ b, sa, sb)
    assert ng.cl.stats()["fallbacks"] == {}


@needs_cl
def test_matmul_random_shapes(cl32):
    rng = np.random.default_rng(42)
    for i in range(10):
        M, K, N = rng.integers(1, 70, size=3)
        lead = tuple(rng.integers(1, 4, size=rng.integers(0, 3)))
        check(lambda a, b: a @ b, lead + (M, K), lead + (K, N), seed=i)


SOFTMAX_SHAPES = [(1, 1), (3, 7), (5, 64), (4, 100), (2, 3, 129),
                  (8, 6, 64, 64), (512, 4125)]


@needs_cl
@pytest.mark.parametrize("shape", SOFTMAX_SHAPES)
def test_softmax_matches_numpy(cl32, shape):
    check(lambda a: a.softmax(axis=-1), shape, scale=4.0)


@needs_cl
def test_softmax_large_logits_stable(cl32):
    # subtracting the row max must keep exp() finite. With logits ~300 the
    # float32 gradient loses ~4e-4 relative to float64: NumPy's own float32
    # softmax has exactly the same error, so the tolerance is float32's.
    check(lambda a: a.softmax(), (4, 50), scale=300.0, tol=1e-3)


@needs_cl
def test_chain_stays_on_device(cl32):
    """matmul -> softmax -> matmul: no copies between the ops, none in backward."""
    rng = np.random.default_rng(0)
    x = Tensor(rng.standard_normal((6, 8))).to("cl")
    W1 = Tensor(rng.standard_normal((8, 5)), requires_grad=True).to("cl")
    W2 = Tensor(rng.standard_normal((5, 3)), requires_grad=True).to("cl")
    ng.cl.reset_stats()
    y = (x @ W1).softmax() @ W2
    y.backward(ng.cl.full(y.shape, 1.0))
    s = ng.cl.stats()
    assert (s["uploads"], s["downloads"], s["fallbacks"]) == (0, 0, {})
    assert W1.grad.shape == (8, 5) and W2.grad.shape == (5, 3)


@needs_cl
def test_fallback_is_counted_and_warned():
    prev = ng.set_default_dtype(np.float32)
    ng.cl.enable(ops=["softmax"])          # matmul NOT enabled
    ng.cl.reset_stats()
    try:
        rng = np.random.default_rng(0)
        a = rng.standard_normal((4, 6)).astype(np.float32)
        b = rng.standard_normal((6, 3)).astype(np.float32)
        A, B = Tensor(a).to("cl"), Tensor(b).to("cl")
        with pytest.warns(UserWarning, match="'matmul' runs on NumPy"):
            y = A @ B
        assert y.device == "cpu"
        close(y.data, a.astype(np.float64) @ b)
        s = ng.cl.stats()
        assert s["fallbacks"] == {"matmul": 1} and s["downloads"] == 2

        # an enabled op on a case without a kernel (axis 0) also falls back
        with pytest.warns(UserWarning, match="'softmax' runs on NumPy"):
            z = A.softmax(axis=0)
        close(z.data, ops.softmax.numpy(Tensor(a), axis=0).data)
    finally:
        ng.cl.disable()
        ng.set_default_dtype(prev)


@needs_cl
def test_gradient_crosses_devices(cl32):
    """CL matmul -> NumPy-only op (relu, sum): grads flow back through the
    transfer nodes and land on the device, matching pure NumPy."""
    def f(x, W):
        return (x @ W).relu() * 1.5
    check(f, (7, 4), (4, 5))
    assert ng.cl.stats()["fallbacks"].get("relu") == 1


@needs_cl
def test_no_silent_numpy_conversion(cl32):
    t = Tensor(np.ones((2, 2))).to("cl")
    with pytest.raises(TypeError, match="to_host"):
        np.asarray(t.data)
    assert t.to("cpu").device == "cpu"


def _mlp_run(device, opt_cls, steps=20, **opt_kw):
    np.random.seed(0)
    model = Sequential(Linear(4, 16), ReLU(), Linear(16, 3))
    model.to(device)
    opt = opt_cls(model.parameters(), **opt_kw)
    rng = np.random.default_rng(1)
    x_np = rng.standard_normal((32, 4)).astype(np.float32)
    target = np.eye(3, dtype=np.float32)[rng.integers(0, 3, 32)]
    x = Tensor(x_np).to(device)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        p = model(x).softmax()
        loss = ((p.to("cpu") - Tensor(target)) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
    return losses, model


@needs_cl
@pytest.mark.parametrize("opt_cls,kw", [(SGD, {"lr": 0.5}), (AdamW, {"lr": 1e-2})])
def test_mlp_training_matches_cpu(cl32, opt_cls, kw):
    cpu, _ = _mlp_run("cpu", opt_cls, **kw)
    gpu, model = _mlp_run("cl", opt_cls, **kw)
    assert all(p.device == "cl" for p in model.parameters())
    assert cpu[-1] < cpu[0]
    np.testing.assert_allclose(gpu, cpu, rtol=1e-4, atol=1e-6)
    model.to("cpu")
    assert all(p.device == "cpu" for p in model.parameters())
