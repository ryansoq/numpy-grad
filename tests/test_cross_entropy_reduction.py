"""LM-01 support: cross_entropy(..., reduction="none") returns per-position
losses so a caller can weight samples and have the weights reach the gradient.
Same behaviour on NumPy and on OpenCL (no fallback, kernel count pinned)."""

import warnings

import numpy as np
import pytest

import numpy_grad as ng
from numpy_grad import Tensor, nn, ops
from tests.test_cl import needs_cl


@pytest.fixture(params=["cpu", pytest.param("cl", marks=needs_cl)])
def device(request):
    if request.param == "cpu":
        yield "cpu"
        return
    prev = ng.set_default_dtype(np.float32)
    ng.cl.enable("all")
    ng.cl.reset_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield "cl"
    fallbacks = ng.cl.stats()["fallbacks"]
    ng.cl.disable()
    ng.set_default_dtype(prev)
    assert fallbacks == {}, f"ops fell back to NumPy: {fallbacks}"


def _t(data, device, grad=True):
    t = Tensor(np.asarray(data, dtype=np.float32), requires_grad=grad)
    return t.to("cl") if device == "cl" else t


def _host(x):
    return np.asarray(x.to_host() if hasattr(x, "to_host") else x, dtype=np.float64)


def _weighted(logits, targets, w, device):
    """mean_b( w_b * mean_t loss_bt ) -- the nami-lm training objective."""
    per = nn.cross_entropy(logits, targets, reduction="none")       # (B, T)
    seq = per.mean(axis=-1) if per.data.ndim > 1 else per           # (B,)
    return (seq * _t(w, device, grad=False)).mean()


def test_none_values_and_shape(device):
    logits = _t([[2.0, 0.0], [0.0, 2.0]], device)
    per = ops.cross_entropy_loss(logits, np.array([0, 0]), reduction="none")
    assert per.shape == (2,)
    np.testing.assert_allclose(_host(per.data), [0.126928, 2.126928], atol=1e-5)


def test_review_example_weighted_mean(device):
    # old: mean(loss) * mean(w) = 2.253856 ; new: mean(loss * w) = 1.253856
    logits = _t([[2.0, 0.0], [0.0, 2.0]], device)
    loss = _weighted(logits, np.array([0, 0]), [3.0, 1.0], device)
    assert abs(float(_host(loss.data)) - 1.253856) < 1e-5


def test_none_matches_mean_when_averaged(device):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 4, 7))
    t = rng.integers(0, 7, size=(3, 4))
    a, b = _t(x, device), _t(x, device)
    la = nn.cross_entropy(a, t)
    lb = nn.cross_entropy(b, t, reduction="none").mean()
    np.testing.assert_allclose(_host(la.data), _host(lb.data), rtol=1e-5)
    la.backward(); lb.backward()
    np.testing.assert_allclose(_host(a.grad), _host(b.grad), atol=1e-6)


def test_weights_scale_gradient_3_to_1(device):
    row = np.random.default_rng(2).standard_normal((1, 5, 6))
    x = np.concatenate([row, row])                      # two identical sequences
    t = np.tile(np.random.default_rng(3).integers(0, 6, size=(1, 5)), (2, 1))
    logits = _t(x, device)
    _weighted(logits, t, [3.0, 1.0], device).backward()
    g = _host(logits.grad)
    np.testing.assert_allclose(g[0], 3.0 * g[1], rtol=1e-5, atol=1e-7)
    assert np.abs(g[1]).max() > 1e-4


def test_all_ones_weights_reproduce_mean(device):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((2, 3, 5))
    t = rng.integers(0, 5, size=(2, 3))
    a, b = _t(x, device), _t(x, device)
    la = nn.cross_entropy(a, t)                         # equal-length rows: same objective
    lb = _weighted(b, t, [1.0, 1.0], device)
    np.testing.assert_allclose(_host(la.data), _host(lb.data), rtol=1e-5)
    la.backward(); lb.backward()
    np.testing.assert_allclose(_host(a.grad), _host(b.grad), rtol=1e-5, atol=1e-7)


def test_zero_weight_row_gets_zero_gradient(device):
    rng = np.random.default_rng(5)
    logits = _t(rng.standard_normal((2, 3, 5)), device)
    _weighted(logits, rng.integers(0, 5, size=(2, 3)), [0.0, 2.0], device).backward()
    g = _host(logits.grad)
    assert np.all(g[0] == 0.0) and np.abs(g[1]).max() > 0


def test_non_scalar_upstream_gradient(device):
    rng = np.random.default_rng(6)
    x = rng.standard_normal((2, 3, 5))
    t = rng.integers(0, 5, size=(2, 3))
    up = rng.standard_normal((2, 3))
    logits = _t(x, device)
    per = nn.cross_entropy(logits, t, reduction="none")
    per.backward(ng.cl.upload(up.astype(np.float32)) if device == "cl" else up)
    p = np.exp(x - x.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    ref = p.copy()
    np.put_along_axis(ref, t[..., None], np.take_along_axis(ref, t[..., None], -1) - 1, -1)
    np.testing.assert_allclose(_host(logits.grad), ref * up[..., None], rtol=1e-4, atol=1e-6)


def test_bad_reduction_rejected(device):
    with pytest.raises(ValueError, match="reduction"):
        nn.cross_entropy(_t([[1.0, 0.0]], device), np.array([0]), reduction="sum")


@needs_cl
def test_weighted_step_stays_on_device(device):
    """One weighted loss + backward: the targets and weights go up, nothing comes
    down until the caller asks."""
    if device != "cl":
        pytest.skip("cl only")
    rng = np.random.default_rng(7)
    logits = _t(rng.standard_normal((4, 8, 33)), device)
    w = rng.random(4).astype(np.float32)
    t = rng.integers(0, 33, size=(4, 8))
    ng.cl.reset_stats()
    loss = _weighted(logits, t, w, device)
    loss.backward()
    st = ng.cl.stats()
    assert st["downloads"] == 0, st
    assert st["uploads"] <= 3, st          # targets, weights, d(loss)=1
