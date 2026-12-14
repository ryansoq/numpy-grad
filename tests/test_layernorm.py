"""Fused ops.layer_norm vs numerical grad and vs the old composed LayerNorm."""

import numpy as np
import pytest

from numpy_grad import Tensor
from numpy_grad.nn import LayerNorm
from numpy_grad.ops import layer_norm
from tests.test_ops import gradcheck


def composed_layer_norm(x, gamma, beta=None, eps=1e-5):
    """The pre-fusion nn.LayerNorm.forward, built from primitive ops."""
    mu = x.mean(axis=-1, keepdims=True)
    centered = x - mu
    var = (centered * centered).mean(axis=-1, keepdims=True)
    out = centered / (var + eps).sqrt() * gamma
    return out + beta if beta is not None else out


def test_layer_norm_gradcheck_bias():
    gradcheck(lambda x, g, b: (layer_norm(x, g, b) * Tensor(np.arange(15.).reshape(3, 5))).sum(),
              (3, 5), (5,), (5,))


def test_layer_norm_gradcheck_no_bias_3d():
    w = Tensor(np.random.default_rng(1).standard_normal((2, 3, 6)))
    gradcheck(lambda x, g: (layer_norm(x, g) * w).sum(), (2, 3, 6), (6,))


@pytest.mark.parametrize("bias", [True, False])
def test_fused_matches_composed(bias):
    rng = np.random.default_rng(0)
    xa = rng.standard_normal((2, 4, 8)) * 3 + 1
    ga, ba = rng.standard_normal(8), rng.standard_normal(8)
    w = rng.standard_normal((2, 4, 8))

    results = []
    for fn in (layer_norm, composed_layer_norm):
        x = Tensor(xa.copy(), requires_grad=True)
        g = Tensor(ga.copy(), requires_grad=True)
        b = Tensor(ba.copy(), requires_grad=True) if bias else None
        y = fn(x, g, b, 1e-5)
        (y * Tensor(w)).sum().backward()
        results.append((y.data, x.grad, g.grad, b.grad if bias else None))

    (y1, dx1, dg1, db1), (y2, dx2, dg2, db2) = results
    np.testing.assert_allclose(y1, y2, atol=1e-10)
    np.testing.assert_allclose(dx1, dx2, atol=1e-10)
    np.testing.assert_allclose(dg1, dg2, atol=1e-10)
    if bias:
        np.testing.assert_allclose(db1, db2, atol=1e-10)


@pytest.mark.parametrize("bias", [True, False])
def test_layernorm_module_bias_kwarg(bias):
    ln = LayerNorm(8, bias=bias)
    assert (ln.beta is not None) == bias
    assert len(ln.parameters()) == (2 if bias else 1)
    x = Tensor(np.random.randn(3, 8), requires_grad=True)
    ln(x).sum().backward()
    assert ln.gamma.grad.shape == (8,) and x.grad.shape == (3, 8)
    if bias:
        assert np.allclose(ln.beta.grad, 3.0)
