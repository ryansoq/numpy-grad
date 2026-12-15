"""Per-op gradcheck — analytical grad must match central-difference numerical."""

import numpy as np
import pytest

from numpy_grad import Tensor, set_default_dtype


def numerical_grad(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central-difference grad of scalar f(x) w.r.t. x."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        plus = f(x)
        x[idx] = orig - eps
        minus = f(x)
        x[idx] = orig
        g[idx] = (plus - minus) / (2 * eps)
        it.iternext()
    return g


def gradcheck(make_expr, *shapes, atol=1e-5, seed=0):
    """make_expr(*ndarrays) -> Tensor scalar. Verifies grad via central diff.

    Always runs in float64 (central differences need it), whatever the
    global default dtype is.
    """
    prev = set_default_dtype(np.float64)
    try:
        _gradcheck(make_expr, *shapes, atol=atol, seed=seed)
    finally:
        set_default_dtype(prev)


def _gradcheck(make_expr, *shapes, atol, seed):
    rng = np.random.default_rng(seed)
    arrays = [rng.standard_normal(s) for s in shapes]

    tensors = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    out = make_expr(*tensors)
    # Random upstream gradient: loss = sum(out * u). An all-ones u hides
    # softmax errors (sum(softmax) is constant) and permutation errors.
    u = rng.standard_normal(out.shape)
    out.backward(u)
    analytic = [t.grad.copy() for t in tensors]

    for i, a in enumerate(arrays):
        def f(xi, i=i):
            ts = [Tensor(arr.copy()) for arr in arrays]
            ts[i] = Tensor(xi.copy())
            r = make_expr(*ts)
            return (r.data * u).sum()

        numeric = numerical_grad(f, a.copy())
        np.testing.assert_allclose(
            analytic[i], numeric, atol=atol,
            err_msg=f"grad mismatch on input {i}",
        )


def test_add():
    gradcheck(lambda a, b: a + b, (3, 4), (3, 4))


def test_add_broadcast():
    gradcheck(lambda a, b: a + b, (3, 4), (4,))


def test_sub():
    gradcheck(lambda a, b: a - b, (3, 4), (3, 4))


def test_mul():
    gradcheck(lambda a, b: a * b, (3, 4), (3, 4))


def test_mul_broadcast():
    gradcheck(lambda a, b: a * b, (3, 4), (1, 4))


def test_div():
    gradcheck(lambda a, b: a / b, (3, 4), (3, 4))


def test_neg():
    gradcheck(lambda a: -a, (3, 4))


def test_pow_scalar():
    gradcheck(lambda a: a ** 3, (2, 3))


def test_matmul_2d():
    gradcheck(lambda a, b: a @ b, (3, 4), (4, 5))


def test_matmul_batched():
    gradcheck(lambda a, b: a @ b, (2, 3, 4), (2, 4, 5))


def test_sum_all():
    gradcheck(lambda a: a.sum(), (3, 4))


def test_sum_axis():
    gradcheck(lambda a: a.sum(axis=0), (3, 4))


def test_sum_axis_keepdims():
    gradcheck(lambda a: a.sum(axis=1, keepdims=True), (3, 4))


def test_mean():
    gradcheck(lambda a: a.mean(), (3, 4))


def test_mean_axis():
    gradcheck(lambda a: a.mean(axis=0), (3, 4))


def test_exp():
    gradcheck(lambda a: a.exp(), (3, 4))


def test_log():
    # positive-only: shift to ensure data > 0
    gradcheck(lambda a: (a + 5.0).log(), (3, 4))


def test_relu():
    # gradcheck near 0 is noisy; test on a positive-shifted input
    gradcheck(lambda a: (a + 0.5).relu().sum() + (a - 0.5).relu().sum(),
              (3, 4), atol=1e-4)


def test_transpose():
    gradcheck(lambda a: a.T, (3, 4))


def test_reshape():
    gradcheck(lambda a: a.reshape(6, 2), (3, 4))


def test_chain():
    """Compound: y = ((x @ W).relu() + b).sum()"""
    def f(x, W, b):
        return ((x @ W).relu() + b).sum()
    gradcheck(f, (3, 4), (4, 5), (5,))


def _softmax_with_sign_error(a):
    """softmax whose backward is s * (sum(g*s) - g): the sign is flipped."""
    from numpy_grad.ops import _accum
    s = np.exp(a.data - a.data.max(axis=-1, keepdims=True))
    s /= s.sum(axis=-1, keepdims=True)
    out = Tensor(s, _parents=(a,))

    def _bw():
        g = out.grad
        _accum(a, s * ((g * s).sum(axis=-1, keepdims=True) - g))

    out._backward = _bw
    return out


def test_gradcheck_catches_wrong_softmax_backward():
    """F5: with an all-ones upstream gradient sum(softmax) is constant, so any
    s*(g - c) backward passes. gradcheck must use a random upstream gradient."""
    with pytest.raises(AssertionError):
        gradcheck(_softmax_with_sign_error, (3, 4))


def test_gradcheck_catches_wrong_transpose_backward():
    """F5: an all-ones upstream gradient hides a permutation error."""
    from numpy_grad.ops import _accum

    def bad_transpose(a):
        out = Tensor(a.data.transpose(1, 2, 0), _parents=(a,))
        # wrong inverse permutation, same shape because all dims are equal
        out._backward = lambda: _accum(a, out.grad.transpose(1, 2, 0))
        return out

    with pytest.raises(AssertionError):
        gradcheck(bad_transpose, (3, 3, 3))


def test_transpose_negative_axes():
    """F1: negative axes must be normalised before the inverse permutation."""
    gradcheck(lambda a: a.transpose(-1, 0, 1), (2, 3, 4))
    gradcheck(lambda a: a.transpose(0, -1, -2), (2, 3, 4))


def test_matmul_1d_with_batched():
    """F4: a 1-D operand against a 3-D one crashed in backward."""
    gradcheck(lambda a, b: a @ b, (2, 3, 4), (4,))
    gradcheck(lambda a, b: a @ b, (4,), (2, 4, 5))
    gradcheck(lambda a, b: a @ b, (2, 1, 3, 4), (4,))
