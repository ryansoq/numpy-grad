"""float32 default dtype: no silent upcasts through ops, modules, optimizer."""

import numpy as np
import pytest

import numpy_grad
from numpy_grad import Tensor
from numpy_grad.nn import (
    AdamW, Embedding, LayerNorm, Linear, RMSNorm, SwiGLU, TransformerBlock,
    clip_grad_norm_, cross_entropy,
)
from tests.test_ops import gradcheck


@pytest.fixture
def f32():
    prev = numpy_grad.set_default_dtype(np.float32)
    yield
    numpy_grad.set_default_dtype(prev)


def _graph(root):
    seen, out = set(), []

    def walk(t):
        if id(t) in seen:
            return
        seen.add(id(t))
        out.append(t)
        for p in t._parents:
            walk(p)

    walk(root)
    return out


def test_default_is_float64():
    assert numpy_grad.get_default_dtype() is np.float64
    assert Tensor([1, 2]).data.dtype == np.float64
    assert Tensor(np.ones(2, dtype=np.float32)).data.dtype == np.float64


def test_set_default_dtype_casts_inputs(f32):
    assert Tensor(np.random.randn(3)).data.dtype == np.float32
    assert Tensor(1.5).data.dtype == np.float32
    assert (Tensor([1.0]) * 0.5).data.dtype == np.float32


def test_float32_training_step_stays_float32(f32):
    np.random.seed(0)
    emb = Embedding(11, 16)
    block = TransformerBlock(d_model=16, n_heads=4)
    ln = LayerNorm(16, bias=False)
    rms = RMSNorm(16)
    ff = SwiGLU(16, 32)
    head = Linear(16, 11)
    params = (emb.parameters() + block.parameters() + ln.parameters()
              + rms.parameters() + ff.parameters() + head.parameters())
    opt = AdamW(params, lr=1e-2, weight_decay=0.01)

    ids = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    for _ in range(2):
        opt.zero_grad()
        h = block(emb(ids))
        h = ff(rms(ln(h))).silu() + h.relu() - h.exp().log() / 2.0
        loss = cross_entropy(head(h), ids)
        loss.backward()
        clip_grad_norm_(params, 0.5)
        opt.step()

    for t in _graph(loss):
        assert t.data.dtype == np.float32, t
        if t.grad is not None:
            assert t.grad.dtype == np.float32, t
    for p in params:
        assert p.data.dtype == np.float32
    for m, v in zip(opt.m, opt.v):
        assert m.dtype == np.float32 and v.dtype == np.float32


def test_gradcheck_runs_in_float64_under_float32_default(f32):
    seen = []

    def f(x):
        seen.append(x.data.dtype)
        return (x * x).gelu().sum()

    gradcheck(f, (3, 4))
    assert set(seen) == {np.dtype(np.float64)}
    assert numpy_grad.get_default_dtype() is np.float32
