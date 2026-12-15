"""Round 2 OpenCL ops vs the NumPy reference (forward and gradients), the
on-device optimizer, and a whole transformer training step that must stay on
the device. Skipped when pyopencl or an OpenCL device is absent."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import numpy_grad as ng
from numpy_grad import Tensor, nn, ops
from tests.test_cl import check, close, needs_cl

pytestmark = needs_cl


@pytest.fixture
def cl_all():
    """float32 default, every CL op enabled, fresh counters, no fallbacks allowed."""
    prev = ng.set_default_dtype(np.float32)
    ng.cl.enable("all")
    ng.cl.reset_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    fallbacks = ng.cl.stats()["fallbacks"]
    ng.cl.disable()
    ng.set_default_dtype(prev)
    assert fallbacks == {}, f"ops fell back to NumPy: {fallbacks}"


def test_implemented_list_matches_ops_cl():
    from numpy_grad.cl import ops_cl
    assert set(ng.cl.IMPLEMENTED) == set(ops_cl.OPS)


# ---------------------------------------------------------------- elementwise

BROADCAST = [((3, 4), (3, 4)), ((2, 3, 4), (4,)), ((2, 3, 4), (3, 1)),
             ((4,), (2, 3, 4)), ((2, 1, 4), (1, 3, 1)), ((2, 3, 1, 5), (1, 1, 4, 5)),
             ((8, 64, 96), (96,))]


@pytest.mark.parametrize("sa,sb", BROADCAST)
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
def test_binary_broadcast(cl_all, op, sa, sb):
    f = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
         "mul": lambda a, b: a * b}[op]
    check(f, sa, sb)


@pytest.mark.parametrize("sa,sb", BROADCAST[:5])
def test_div_broadcast(cl_all, sa, sb):
    check(lambda a, b: a / (b * b + 0.5), sa, sb)


@pytest.mark.parametrize("name,f", [
    ("scale", lambda a: a * 0.25), ("rscale", lambda a: 3.0 * a),
    ("addc", lambda a: a + 1.5), ("subc", lambda a: a - 1.0),
    ("rsubc", lambda a: 2.0 - a), ("divc", lambda a: a / 4.0),
    ("rdivc", lambda a: 3.0 / (a * a + 1.0)), ("neg", lambda a: -a),
    ("pow2", lambda a: a ** 2), ("pow3_negative_base", lambda a: a ** 3),
    ("pow_half", lambda a: (a * a + 0.5) ** 0.5),
])
def test_scalar_ops(cl_all, name, f):
    check(f, (5, 7))
    # run_both uploads the input and the output gradient; the constants
    # travel as kernel arguments, so nothing else is uploaded
    assert ng.cl.stats()["uploads"] == 2


@pytest.mark.parametrize("name,f", [
    ("gelu", lambda a: a.gelu()), ("silu", lambda a: a.silu()),
    ("relu", lambda a: a.relu()), ("exp", lambda a: a.exp()),
    ("log", lambda a: (a * a + 0.5).log()), ("sqrt", lambda a: (a * a + 0.5).sqrt()),
])
@pytest.mark.parametrize("shape", [(7,), (3, 33), (8, 64, 256)])
def test_unary_ops(cl_all, name, f, shape):
    check(f, shape)


def test_silu_large_inputs(cl_all):
    check(lambda a: a.silu(), (4, 10), scale=40.0)


# ---------------------------------------------------------------- views and reductions

@pytest.mark.parametrize("shape,new", [((6, 4), (4, 6)), ((2, 3, 4), (6, -1)),
                                       ((8, 64, 96), (8, 64, 6, 16))])
def test_reshape(cl_all, shape, new):
    check(lambda a: a.reshape(new) * 2.0, shape)


@pytest.mark.parametrize("shape,axes", [((5, 7), None), ((2, 3, 4), (2, 0, 1)),
                                        ((2, 3, 4, 5), (0, 2, 1, 3)),
                                        ((2, 3, 4, 5), (0, 1, 3, 2))])
def test_transpose(cl_all, shape, axes):
    check(lambda a: a.transpose(axes) if axes else a.T, shape)


def test_split_heads(cl_all):
    B, T, H, hd = 2, 8, 6, 16
    check(lambda a: a.reshape(B, T, H, hd).transpose(0, 2, 1, 3), (B, T, H * hd))


@pytest.mark.parametrize("axis,keepdims", [(None, False), (-1, False), (0, True),
                                           ((0, 1), False), (1, True)])
@pytest.mark.parametrize("op", ["sum", "mean"])
def test_reductions(cl_all, op, axis, keepdims):
    if op == "sum":
        check(lambda a: a.sum(axis=axis, keepdims=keepdims), (3, 5, 7))
    else:
        check(lambda a: a.mean(axis=axis, keepdims=keepdims), (3, 5, 7))


# ---------------------------------------------------------------- fused / indexed ops

@pytest.mark.parametrize("shape", [(4, 7), (2, 5, 96), (8, 64, 96)])
@pytest.mark.parametrize("bias", [True, False])
def test_layer_norm(cl_all, shape, bias):
    D = shape[-1]
    if bias:
        check(lambda x, g, b: ops.layer_norm(x, g, b), shape, (D,), (D,))
    else:
        check(lambda x, g: ops.layer_norm(x, g, None), shape, (D,))


@pytest.mark.parametrize("V,D,ids_shape", [(10, 4, (3, 5)), (4125, 96, (8, 64))])
def test_embedding_with_repeated_ids(cl_all, V, D, ids_shape):
    rng = np.random.default_rng(0)
    ids = rng.integers(0, min(V, 7), size=ids_shape)    # many repeats: atomics must not lose any
    check(lambda t: ops.embedding(t, ids), (V, D))


def test_masked_fill_causal_and_cached(cl_all):
    T = 6
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    check(lambda a: ops.masked_fill(a, mask, -1e9).softmax(), (2, 3, T, T))
    rng = np.random.default_rng(0)
    x = Tensor(rng.standard_normal((2, 3, T, T))).to("cl")
    ng.cl.reset_stats()
    ops.masked_fill(x, np.triu(np.ones((T, T), dtype=bool), k=1), -1e9)  # a new but equal mask
    assert ng.cl.stats()["uploads"] == 0                                 # served from the cache


@pytest.mark.parametrize("shape", [(6, 10), (2, 5, 33), (512, 4125)])
def test_cross_entropy(cl_all, shape):
    rng = np.random.default_rng(3)
    targets = rng.integers(0, shape[-1], size=shape[:-1])
    check(lambda x: ops.cross_entropy_loss(x, targets), shape, scale=3.0)


def test_bad_index_falls_back_to_numpy_error(cl_all):
    t = Tensor(np.ones((5, 3)), requires_grad=True).to("cl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(IndexError):
            ops.embedding(t, np.array([1, 5]))
    assert ng.cl.stats()["fallbacks"] == {"embedding": 1}   # on purpose here
    ng.cl.reset_stats()


# ---------------------------------------------------------------- optimizer

def _params(rng, shapes):
    return [Tensor(rng.standard_normal(s), requires_grad=True) for s in shapes]


def test_adamw_and_clip_match_cpu(cl_all):
    shapes = [(7, 5), (5,), (300, 3)]
    rng = np.random.default_rng(0)
    cpu = _params(rng, shapes)
    gpu = [Tensor(p.data.copy(), requires_grad=True).to("cl") for p in cpu]
    oc = nn.AdamW(cpu, lr=1e-2, weight_decay=0.1)
    og = nn.AdamW(gpu, lr=1e-2, weight_decay=0.1)
    for step in range(5):
        grads = [rng.standard_normal(s).astype(np.float32) * 3 for s in shapes]
        for p, q, g in zip(cpu, gpu, grads):
            p.grad, q.grad = g.copy(), ng.cl.upload(g)
        ng.cl.reset_stats()
        n_cpu = nn.clip_grad_norm_(cpu, 1.0)
        n_gpu = nn.clip_grad_norm_(gpu, 1.0)
        og.step()
        assert ng.cl.stats()["downloads"] == 0          # nothing came back
        oc.step()
        assert abs(float(n_gpu) - n_cpu) < 1e-4 * n_cpu
        for p, q in zip(cpu, gpu):
            close(q.data.to_host(), p.data, tol=1e-5)


def test_adamw_per_parameter_steps_match_cpu(cl_all):
    """Review F7: a parameter without a gradient on step 1 starts its own bias
    correction at t=1 on step 2, on the device as on the CPU."""
    cpu = [Tensor(np.zeros(3, np.float32), requires_grad=True) for _ in range(2)]
    gpu = [Tensor(np.zeros(3, np.float32), requires_grad=True).to("cl") for _ in range(2)]
    oc, og = nn.AdamW(cpu, lr=0.1), nn.AdamW(gpu, lr=0.1)
    g = np.ones(3, np.float32)
    for step, who in enumerate(([1], [0, 1])):
        for k in who:
            cpu[k].grad, gpu[k].grad = g.copy(), ng.cl.upload(g)
        oc.step()
        og.step()
    close(gpu[0].data.to_host(), cpu[0].data, tol=1e-5)
    close(gpu[0].data.to_host(), np.full(3, -0.1, np.float32), tol=1e-5)
    close(gpu[1].data.to_host(), cpu[1].data, tol=1e-5)


def test_clip_with_shared_gradient_buffers(cl_all):
    """Review F3: add hands the same gradient to both parents; clipping must
    scale each parameter once, not the shared buffer twice."""
    for build in (lambda A, B: A + B,
                  lambda A, B: A.reshape(4) + B.reshape(4),
                  lambda A, B: A - B):
        A = Tensor(np.ones((2, 2)), requires_grad=True).to("cl")
        B = Tensor(np.ones((2, 2)), requires_grad=True).to("cl")
        build(A, B).sum().backward()
        assert A.grad.buffer is not B.grad.buffer
        total = float(nn.clip_grad_norm_([A, B], 1.0))
        assert abs(total - np.sqrt(8)) < 1e-5
        norm = np.sqrt((A.grad.to_host() ** 2).sum() + (B.grad.to_host() ** 2).sum())
        assert abs(norm - 1.0) < 1e-5


# ---------------------------------------------------------------- the whole step

def _lm_steps(device, steps, batch=2):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from cl_train_step import TinyLM, T, V
    np.random.seed(0)
    model = TinyLM()
    model.to(device)
    opt = nn.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    ids = np.random.default_rng(0).integers(0, V, size=(batch, T + 1))
    losses, per_step = [], []
    for _ in range(steps):
        ng.cl.reset_stats()
        opt.zero_grad()
        loss = nn.cross_entropy(model(ids[:, :-1]), ids[:, 1:])
        loss.backward()
        nn.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.data))
        per_step.append(ng.cl.stats())
    return losses, per_step


def test_transformer_step_stays_on_device(cl_all):
    cpu, _ = _lm_steps("cpu", 3)
    gpu, stats = _lm_steps("cl", 3)
    np.testing.assert_allclose(gpu, cpu, rtol=1e-5)
    for s in stats[1:]:         # step 1 also uploads the causal mask once
        # uploads: token ids + targets. downloads: the scalar loss. Nothing else.
        assert (s["uploads"], s["downloads"], s["bytes_down"], s["fallbacks"]) == (2, 1, 4, {})
