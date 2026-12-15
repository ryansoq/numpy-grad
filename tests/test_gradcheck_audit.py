"""The 2026-12-15 gradient audit, kept as permanent tests.

Every case is a float64 central-difference check with a random upstream
gradient (loss = sum(out * W), W random), so softmax and permutation errors
cannot hide behind an all-ones gradient. Engine cases (two backward passes,
shared gradient memory plus clipping, AdamW step counts, ...) follow.

Cases for findings that are not fixed yet are marked xfail(strict=True), so
the marker has to be removed in the same commit as the fix.
"""

import numpy as np
import pytest

import numpy_grad as ng
from numpy_grad import Tensor, nn, ops


@pytest.fixture(autouse=True)
def _float64():
    prev = ng.set_default_dtype(np.float64)
    try:
        yield
    finally:
        ng.set_default_dtype(prev)


def numgrad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        o = x[idx]
        x[idx] = o + eps
        p = f()
        x[idx] = o - eps
        m = f()
        x[idx] = o
        g[idx] = (p - m) / (2 * eps)
    return g


def check(build, arrays, tol=1e-6, seed=123):
    """build(*tensors) -> Tensor. Max relative error of every input's grad < tol."""
    rng = np.random.default_rng(seed)
    W = {}

    def loss_of(ts):
        out = build(*ts)
        if out.shape not in W:
            W[out.shape] = rng.standard_normal(out.shape)
        return (out * Tensor(W[out.shape])).sum()

    ts = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    loss_of(ts).backward()
    for i, a in enumerate(arrays):
        n = numgrad(lambda: float(loss_of([Tensor(x) for x in arrays]).data), a)
        an = np.zeros_like(a) if ts[i].grad is None else np.asarray(ts[i].grad)
        assert an.shape == a.shape, f"input {i}: grad shape {an.shape} vs {a.shape}"
        err = np.abs(an - n).max() / max(np.abs(n).max(), np.abs(an).max(), 1e-8)
        assert err < tol, f"input {i}: max relative error {err:.2e}"


_r = np.random.default_rng(0)


def R(*s):
    return _r.standard_normal(s)


def P(*s):
    return np.abs(_r.standard_normal(s)) + 0.5


def _xfail(finding):
    return pytest.mark.xfail(strict=True, reason=f"review {finding}, not fixed yet")


_mask = np.triu(np.ones((4, 4), bool), 1)
_idx = np.array([[0, 2, 2], [4, 0, 0]])
_tg = np.array([[1, 0, 3], [2, 2, 4]])


def _drop(a):
    np.random.seed(7)
    return ops.dropout(a, 0.3)


# (id, build, arrays, tol, marks)
CASES = [
    ("add_same", lambda a, b: a + b, [R(3, 4), R(3, 4)]),
    ("add_bcast_31_14", lambda a, b: a + b, [R(3, 1), R(1, 4)]),
    ("add_bcast_234_4", lambda a, b: a + b, [R(2, 3, 4), R(4)]),
    ("add_bcast_234_31", lambda a, b: a + b, [R(2, 3, 4), R(3, 1)]),
    ("add_bcast_scalar", lambda a, b: a + b, [R(2, 3), R()]),
    ("add_bcast_1_23", lambda a, b: a + b, [R(1), R(2, 3)]),
    ("sub_bcast", lambda a, b: a - b, [R(4, 1, 3), R(5, 1)]),
    ("mul_bcast", lambda a, b: a * b, [R(2, 1, 4), R(3, 1)]),
    ("div_bcast", lambda a, b: a / b, [R(3, 4), P(4)]),
    ("rsub_rdiv_const", lambda a: (2.0 - a) + (3.0 / a), [P(3, 4)]),
    ("neg", lambda a: -a, [R(3, 4)]),
    ("pow_3", lambda a: a ** 3, [R(3, 4)]),
    ("pow_m1.5", lambda a: a ** -1.5, [P(3, 4)]),
    ("pow_0.5", lambda a: a ** 0.5, [P(3, 4)]),
    ("reuse_a_times_a", lambda a: a * a, [R(3, 4)]),
    ("reuse_a_plus_a_plus_a", lambda a: a + a + a, [R(3, 4)]),
    ("reuse_diamond", lambda a: (a.exp() * a).sum(axis=0) + a.mean(axis=0), [R(3, 4)]),
    ("matmul_2d", lambda a, b: a @ b, [R(3, 4), R(4, 5)]),
    ("matmul_batched", lambda a, b: a @ b, [R(2, 3, 4), R(2, 4, 5)]),
    ("matmul_4d", lambda a, b: a @ b, [R(2, 2, 3, 4), R(2, 2, 4, 5)]),
    ("matmul_BMK_KN", lambda a, b: a @ b, [R(2, 3, 4), R(4, 5)]),
    ("matmul_MK_BKN", lambda a, b: a @ b, [R(3, 4), R(2, 4, 5)]),
    ("matmul_bcast_batch", lambda a, b: a @ b, [R(1, 3, 4), R(2, 4, 5)]),
    ("matmul_1d_1d", lambda a, b: a @ b, [R(4), R(4)]),
    ("matmul_1d_2d", lambda a, b: a @ b, [R(4), R(4, 5)]),
    ("matmul_2d_1d", lambda a, b: a @ b, [R(3, 4), R(4)]),
    ("matmul_3d_1d", lambda a, b: a @ b, [R(2, 3, 4), R(4)]),
    ("matmul_1d_3d", lambda a, b: a @ b, [R(4), R(2, 4, 5)]),
    ("sum_all", lambda a: a.sum(), [R(3, 4)]),
    ("sum_axis1", lambda a: a.sum(axis=1), [R(2, 3, 4)]),
    ("sum_axis_m1", lambda a: a.sum(axis=-1), [R(2, 3, 4)]),
    ("sum_axis_02", lambda a: a.sum(axis=(0, 2)), [R(2, 3, 4)]),
    ("sum_axis_02_keep", lambda a: a.sum(axis=(0, 2), keepdims=True), [R(2, 3, 4)]),
    ("sum_axis_m1_0", lambda a: a.sum(axis=(-1, 0)), [R(2, 3, 4)]),
    ("mean_all", lambda a: a.mean(), [R(3, 4)]),
    ("mean_axis_12", lambda a: a.mean(axis=(1, 2)), [R(2, 3, 4)]),
    ("mean_axis_m1_keep", lambda a: a.mean(axis=-1, keepdims=True), [R(2, 3, 4)]),
    ("exp", lambda a: a.exp(), [R(3, 4)]),
    ("log", lambda a: a.log(), [P(3, 4)]),
    ("sqrt", lambda a: a.sqrt(), [P(3, 4)]),
    ("relu_away_from_0", lambda a: a.relu(), [np.sign(R(3, 4)) * P(3, 4)]),
    ("gelu", lambda a: a.gelu(), [R(3, 4) * 2]),
    ("silu", lambda a: a.silu(), [R(3, 4) * 3]),
    ("silu_large", lambda a: a.silu(), [np.array([-25., -19.5, 19.5, 25., -40.])]),
    ("softmax_m1", lambda a: a.softmax(-1), [R(2, 3, 5)]),
    ("softmax_0", lambda a: a.softmax(0), [R(3, 4)]),
    ("softmax_1_of_3d", lambda a: a.softmax(1), [R(2, 3, 4)]),
    ("softmax_big_logits", lambda a: (a * 50.0).softmax(-1), [R(3, 6)], 1e-4),
    ("transpose_T_2d", lambda a: a.T, [R(3, 4)]),
    ("transpose_T_3d", lambda a: a.T, [R(2, 3, 4)]),
    ("transpose_120", lambda a: a.transpose(1, 2, 0), [R(2, 3, 4)]),
    ("transpose_0213", lambda a: a.transpose(0, 2, 1, 3), [R(2, 3, 4, 5)]),
    ("transpose_neg_axes", lambda a: a.transpose(-1, 0, 1), [R(2, 3, 4)]),
    ("reshape", lambda a: a.reshape(4, 6), [R(2, 3, 4)]),
    ("reshape_m1", lambda a: a.reshape(-1, 2), [R(2, 3, 4)]),
    ("split_heads", lambda a: a.reshape(2, 3, 2, 2).transpose(0, 2, 1, 3), [R(2, 3, 4)]),
    ("embedding_repeated_idx", lambda t: ops.embedding(t, _idx), [R(5, 3)]),
    ("embedding_1d_idx", lambda t: ops.embedding(t, np.array([1, 1, 1, 3])), [R(5, 3)]),
    ("cross_entropy_3d", lambda l: ops.cross_entropy_loss(l, _tg), [R(2, 3, 5)]),
    ("cross_entropy_2d", lambda l: ops.cross_entropy_loss(l, np.array([0, 4, 1])), [R(3, 5)]),
    ("cross_entropy_big_logits",
     lambda l: ops.cross_entropy_loss(l * 100.0, np.array([0, 4, 1])), [R(3, 5)], 1e-4),
    ("masked_fill_causal", lambda a: a.masked_fill(_mask, -5.0), [R(2, 4, 4)]),
    ("masked_fill_softmax", lambda a: a.masked_fill(_mask, -1e9).softmax(-1), [R(2, 4, 4)]),
    ("layer_norm_beta", lambda x, g, b: ops.layer_norm(x, g, b), [R(2, 3, 6), R(6), R(6)]),
    ("layer_norm_no_beta", lambda x, g: ops.layer_norm(x, g), [R(4, 7), R(7)]),
    ("layer_norm_tiny_var", lambda x, g, b: ops.layer_norm(x, g, b),
     [1.0 + 1e-3 * R(3, 6), R(6), R(6)], 1e-4),
    ("layer_norm_x_twice", lambda x, g: ops.layer_norm(x, g) * x, [R(3, 5), R(5)]),
    ("dropout_fixed_seed", _drop, [R(4, 5)]),
]


def _param(case):
    name, build, arrays, *rest = case
    tol = rest[0] if rest else 1e-6
    marks = rest[1] if len(rest) > 1 else []
    return pytest.param(build, arrays, tol, id=name, marks=marks)


@pytest.mark.parametrize("build, arrays, tol", [_param(c) for c in CASES])
def test_op_gradcheck(build, arrays, tol):
    check(build, [a.copy() for a in arrays], tol=tol)


# ------------------------------------------------------------------ modules

MODULES = [
    ("Linear", lambda: nn.Linear(4, 3), (2, 5, 4), 1e-6, None),
    ("RMSNorm", lambda: nn.RMSNorm(6), (2, 3, 6), 1e-6, None),
    ("LayerNorm", lambda: nn.LayerNorm(6), (2, 3, 6), 1e-6, None),
    ("SwiGLU", lambda: nn.SwiGLU(4, 6), (2, 3, 4), 1e-6, None),
    ("MultiHeadAttention_causal", lambda: nn.MultiHeadAttention(8, 2), (2, 5, 8), 1e-6, None),
    ("TransformerBlock", lambda: nn.TransformerBlock(8, 2, 16), (2, 4, 8), 1e-5, None),
    ("mse_loss", lambda: nn.Linear(3, 2), (5, 3), 1e-6,
     lambda o: nn.mse_loss(o, Tensor(np.ones((5, 2))))),
]


@pytest.mark.parametrize("make_mod, xshape, tol, loss",
                         [pytest.param(*m[1:], id=m[0]) for m in MODULES])
def test_module_gradcheck(make_mod, xshape, tol, loss):
    np.random.seed(0)
    mod = make_mod()
    rng = np.random.default_rng(1)
    x = rng.standard_normal(xshape)
    if loss is None:
        Wt = rng.standard_normal(mod(Tensor(x)).shape)

        def loss(o):
            return (o * Tensor(Wt)).sum()

    xt = Tensor(x.copy(), requires_grad=True)
    mod.zero_grad()
    loss(mod(xt)).backward()
    for p in mod.parameters() + [xt]:
        an = p.grad.copy()
        n = numgrad(lambda: float(loss(mod(Tensor(xt.data))).data), p.data)
        err = np.abs(an - n).max() / max(np.abs(n).max(), 1.0)
        assert err < tol, f"{p}: max relative error {err:.2e}"


# ------------------------------------------------------------------- engine

def _xW():
    r = np.random.default_rng(0)
    W = Tensor(r.standard_normal((3, 2)), requires_grad=True)
    x = Tensor(r.standard_normal((4, 3)))
    return x, W


def test_f2_two_losses_sharing_a_subgraph():
    """l1.backward(); l2.backward() accumulates dl1 + dl2 (3x here), not 4x."""
    x, W = _xW()
    h = x @ W
    l1, l2 = h.sum(), (h * 2.0).sum()
    l1.backward()
    l2.backward()
    np.testing.assert_allclose(W.grad, 3 * x.data.T @ np.ones((4, 2)))


def test_f2_same_loss_backward_twice_accumulates_2x():
    x, W = _xW()
    loss = ((x @ W) * (x @ W)).sum()
    loss.backward()
    g1 = W.grad.copy()
    loss.backward()
    np.testing.assert_allclose(W.grad, 2 * g1)


def _clipped_norm(A, B):
    return np.sqrt((A.grad ** 2).sum() + (B.grad ** 2).sum())


def test_f3_clip_grad_norm_with_shared_gradient_memory():
    A = Tensor(np.ones((2, 2)), requires_grad=True)
    B = Tensor(np.ones((2, 2)), requires_grad=True)
    (A + B).sum().backward()
    total = nn.clip_grad_norm_([A, B], 1.0)
    assert total == pytest.approx(np.sqrt(8))
    assert _clipped_norm(A, B) == pytest.approx(1.0)


def test_f3_clip_grad_norm_with_reshape_views():
    A = Tensor(np.ones((2, 2)), requires_grad=True)
    B = Tensor(np.ones((2, 2)), requires_grad=True)
    (A.reshape(4) + B.reshape(4)).sum().backward()
    nn.clip_grad_norm_([A, B], 1.0)
    assert _clipped_norm(A, B) == pytest.approx(1.0)


def test_f3_leaf_grads_never_share_memory():
    """A leaf's gradient is its own array: not another leaf's, not the
    caller's seed gradient, not a view of either."""
    A = Tensor(np.ones((2, 3)), requires_grad=True)
    B = Tensor(np.ones((3, 2)), requires_grad=True)
    C = Tensor(np.ones((2, 3)), requires_grad=True)
    seed = np.ones((2, 3))
    (A + B.T - C).backward(seed)
    grads = [A.grad, B.grad, C.grad, seed]
    for i in range(len(grads)):
        for j in range(i + 1, len(grads)):
            assert not np.shares_memory(grads[i], grads[j]), (i, j)
    D = Tensor(np.ones(4), requires_grad=True)
    seed = np.ones((2, 2))
    D.reshape(2, 2).backward(seed)
    assert not np.shares_memory(D.grad, seed)


def test_float32_default_keeps_everything_float32():
    ng.set_default_dtype(np.float32)
    np.random.seed(0)
    blk = nn.TransformerBlock(8, 2, 16)
    out = blk(Tensor(np.random.randn(2, 4, 8)))
    ops.cross_entropy_loss(out, np.zeros((2, 4), int)).backward()
    assert {p.data.dtype for p in blk.parameters()} == {np.dtype(np.float32)}
    assert {p.grad.dtype for p in blk.parameters()} == {np.dtype(np.float32)}
    opt = nn.AdamW(blk.parameters(), lr=1e-3, weight_decay=0.1)
    opt.step()
    assert {p.data.dtype for p in blk.parameters()} == {np.dtype(np.float32)}
    assert {m.dtype for m in opt.m} == {np.dtype(np.float32)}


def test_f8_relu_of_minus_inf_is_zero():
    out = Tensor(np.array([-np.inf, -1.0, 2.0])).relu().data
    np.testing.assert_array_equal(out, [0.0, 0.0, 2.0])


def test_f6_cross_entropy_rejects_negative_target():
    lg = Tensor(np.array([[0., 0., 10.]]), requires_grad=True)
    with pytest.raises((ValueError, IndexError)):
        ops.cross_entropy_loss(lg, np.array([-1]))


def test_f6_embedding_rejects_negative_index():
    with pytest.raises((ValueError, IndexError)):
        ops.embedding(Tensor(np.eye(3)), np.array([-1]))


def test_adamw_matches_reference_with_grads_every_step():
    r = np.random.default_rng(0)
    p0 = r.standard_normal(5)
    grads = [r.standard_normal(5) for _ in range(3)]
    P_ = Tensor(p0.copy(), requires_grad=True)
    opt = nn.AdamW([P_], lr=0.1, weight_decay=0.01)
    m = v = np.zeros(5)
    ref = p0.copy()
    for t, g in enumerate(grads, 1):
        P_.grad = g.copy()
        opt.step()
        ref = ref * (1 - 0.1 * 0.01)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        ref = ref - 0.1 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    np.testing.assert_allclose(P_.data, ref, rtol=0, atol=1e-12)


def test_f7_adamw_counts_steps_per_parameter():
    """Q gets no gradient on step 1; its first real update must be the full lr."""
    Q = Tensor(np.zeros(1), requires_grad=True)
    Z = Tensor(np.zeros(1), requires_grad=True)
    opt = nn.AdamW([Q, Z], lr=0.1)
    Z.grad = np.ones(1)
    opt.step()
    Q.grad = np.ones(1)
    Z.grad = np.ones(1)
    opt.step()
    np.testing.assert_allclose(Q.data, [-0.1], rtol=1e-6)


def test_f9_deep_graph_backward():
    t = Tensor(np.ones(2), requires_grad=True)
    y = t
    for _ in range(1500):
        y = y + 1.0
    y.sum().backward()
    np.testing.assert_array_equal(t.grad, [1.0, 1.0])
    y.zero_grad()
    assert t.grad is None


@_xfail("F10")
def test_f10_leaf_does_not_alias_callers_array():
    arr = np.ones(3)
    P_ = Tensor(arr, requires_grad=True)
    P_.grad = np.ones(3)
    nn.SGD([P_], lr=0.5).step()
    np.testing.assert_array_equal(arr, [1.0, 1.0, 1.0])


def test_relu_keeps_float32():
    ng.set_default_dtype(np.float32)
    assert Tensor(np.array([-1.0, 2.0])).relu().data.dtype == np.float32
