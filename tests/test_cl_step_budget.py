"""How much device work one nami-lm-shaped training step asks for, without a GPU.

A fake OpenCL device (kernels are no-ops, the pool hands out tokens) runs the
real CL code path: dispatch, ops_cl, autograd, clip_grad_norm_, AdamW. The test
counts kernel launches, pool allocations and host<->device copies per step and
pins them. A change that adds a per-leaf copy, a sync or a per-parameter kernel
shows up here on any machine, before it costs time on the GPU.

The numbers were measured on 0f550bb (before the 2026-12-15 review fixes) and
on 6391112 (after): they are the same, see
D:/Nami/memory/reviews/numpy-grad-perf-2026-12-16.md.
"""

from collections import Counter

import numpy as np
import pytest

import numpy_grad as ng
from numpy_grad import Tensor
from numpy_grad.cl import device as cl_device
from numpy_grad.cl import dispatch
from numpy_grad.nn import (AdamW, Embedding, GELU, LayerNorm, Linear, Module,
                           MultiHeadAttention, Sequential, SwiGLU,
                           clip_grad_norm_, cross_entropy)
from numpy_grad.ops import embedding

V, D, FF, H, LAYERS, B, T = 300, 32, 64, 4, 2, 4, 12


class _Kernel:
    def __init__(self, name, launches):
        self.name, self.launches = name, launches

    def __call__(self, *args):
        self.launches[self.name] += 1


class _Pool:
    def __init__(self, counts):
        self.counts = counts

    def allocate(self, nbytes):
        self.counts["allocs"] += 1
        return object()

    def free_held(self):
        pass


class _Cl:
    @staticmethod
    def enqueue_copy(queue, dst, src):
        pass


class FakeDevice:
    def __init__(self):
        self.launches, self.counts = Counter(), Counter()
        self.cl, self.queue, self.pool = _Cl(), None, _Pool(self.counts)
        self.k = {n: _Kernel(n, self.launches) for n in (
            "matmul softmax_fwd softmax_bwd axpby fill binary unary unary_bwd "
            "masked_fill sum_to layernorm_fwd layernorm_bwd embedding_fwd "
            "embedding_bwd cross_entropy_fwd cross_entropy_bwd adamw sumsq "
            "clip_coef scale_by").split()}


@pytest.fixture
def fake_cl():
    """Install the fake device; restore the real module state afterwards so
    the real CL tests (and the NumPy fast path) are unaffected."""
    saved = (cl_device._device, cl_device._in_use, dict(cl_device._constants),
             set(dispatch._enabled))
    prev_dtype = ng.set_default_dtype(np.float32)
    fake = FakeDevice()
    cl_device._device = fake
    cl_device._constants.clear()
    dispatch._enabled.update(dispatch.IMPLEMENTED)
    ng.cl.reset_stats()
    yield fake
    ng.set_default_dtype(prev_dtype)
    cl_device._device, cl_device._in_use = saved[0], saved[1]
    cl_device._constants.clear()
    cl_device._constants.update(saved[2])
    dispatch._enabled.clear()
    dispatch._enabled.update(saved[3])
    ng.cl.reset_stats()


class _Block(Module):
    def __init__(self):
        self.ln1 = LayerNorm(D, bias=False)
        self.mha = MultiHeadAttention(D, H, bias=False)
        self.ln2 = LayerNorm(D, bias=False)
        self.ff = SwiGLU(D, FF)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        return x + self.ff(self.ln2(x))


class _NamiLM(Module):
    """nami-lm's GPTMini in small: tied output projection, learned positions
    gathered with embedding(), bias-free LayerNorm and attention, SwiGLU."""

    def __init__(self):
        self.token_emb = Embedding(V, D)
        self.pos_emb = Tensor(np.random.randn(32, D) * 0.02, requires_grad=True)
        self.blocks = [_Block() for _ in range(LAYERS)]
        self.head = Sequential(Linear(D, FF, bias=False), GELU(),
                               Linear(FF, D, bias=False))

    def forward(self, ids):
        x = self.token_emb(ids) + embedding(self.pos_emb, np.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(x) @ self.token_emb.weight.transpose(1, 0)


def _step_counts(fake, steps=3):
    np.random.seed(0)
    model = _NamiLM().to("cl")
    params = model.parameters()
    opt = AdamW(params, lr=1e-3, weight_decay=0.02)
    rng = np.random.default_rng(0)
    per_step = []
    for _ in range(steps):
        ids = rng.integers(0, V, size=(B, T + 1))
        fake.launches.clear()
        fake.counts.clear()
        ng.cl.reset_stats()
        opt.zero_grad()
        loss = cross_entropy(model(ids[:, :-1]), ids[:, 1:]) * 0.9
        loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=0.5)
        opt.step()
        float(loss.data)
        st = ng.cl.stats()
        per_step.append(dict(fake.launches, allocs=fake.counts["allocs"],
                             uploads=st["uploads"], downloads=st["downloads"],
                             fallbacks=st["fallbacks"]))
    return len(params), per_step


def test_nami_lm_step_device_work_is_pinned(fake_cl):
    n_params, steps = _step_counts(fake_cl)
    assert n_params == 22
    s = steps[-1]
    # per-parameter work: one sumsq + one scale_by (clip) and one adamw each
    assert s["sumsq"] == s["scale_by"] == s["adamw"] == n_params
    # host <-> device: token ids, targets and the positions up; the loss down
    assert (s["uploads"], s["downloads"], s["fallbacks"]) == (3, 1, {})
    # the whole step, kernel by kernel; an extra copy, fill or per-leaf
    # kernel changes one of these
    kernels = {k: v for k, v in s.items()
               if k not in ("allocs", "uploads", "downloads", "fallbacks")}
    assert kernels == {
        "matmul": 63, "binary": 33, "axpby": 11, "unary": 10, "unary_bwd": 3,
        "sum_to": 6, "fill": 3, "masked_fill": 4,
        "layernorm_fwd": 4, "layernorm_bwd": 4,
        "softmax_fwd": 2, "softmax_bwd": 2,
        "embedding_fwd": 2, "embedding_bwd": 2,
        "cross_entropy_fwd": 1, "cross_entropy_bwd": 1,
        "sumsq": 22, "clip_coef": 1, "scale_by": 22, "adamw": 22,
    }
    assert sum(kernels.values()) == 218
    assert s["allocs"] == 168            # pool allocations (ClArrays made)
    assert steps[1] == steps[2]          # steady state from the second step on
