"""Primitive ops — array-level forward + backward.

Each op:
  1. Computes forward via numpy.
  2. Builds a child Tensor with parents.
  3. Closes a `_backward()` over parents that, when called, accumulates each
     parent's `.grad` from `out.grad`.

Broadcast handling: every gradient destined for a parent is reduced via
`_unbroadcast` to match the parent's original shape.
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor, _unbroadcast
from .cl.dispatch import on_device  # NumPy, or OpenCL if enabled + on device


def _accum(t: Tensor, g: np.ndarray, shared: bool = False):
    """Add g into t.grad.

    shared=True: g is out.grad itself or a view of it (add, sub, reshape,
    transpose pass it straight through). A leaf must not keep such an array
    as its .grad: two parameters would share one buffer, and an in-place
    update (clip_grad_norm_'s g *= scale) would hit it twice. So a leaf
    copies it, once. Fresh arrays (the usual case, including every
    unbroadcast sum) are stored as they are."""
    src = g
    g = _unbroadcast(g, t.shape)
    if t.grad is None:
        if shared and not t._parents and np.may_share_memory(g, src):
            g = g.copy()
        t.grad = g
    else:
        t.grad = t.grad + g


@on_device("add")
def add(a: Tensor, b: Tensor) -> Tensor:
    out = Tensor(a.data + b.data, _parents=(a, b))

    def _bw():
        _accum(a, out.grad, shared=True)
        _accum(b, out.grad, shared=True)

    out._backward = _bw
    return out


@on_device("sub")
def sub(a: Tensor, b: Tensor) -> Tensor:
    out = Tensor(a.data - b.data, _parents=(a, b))

    def _bw():
        _accum(a, out.grad, shared=True)
        _accum(b, -out.grad)

    out._backward = _bw
    return out


@on_device("mul")
def mul(a: Tensor, b: Tensor) -> Tensor:
    out = Tensor(a.data * b.data, _parents=(a, b))

    def _bw():
        _accum(a, out.grad * b.data)
        _accum(b, out.grad * a.data)

    out._backward = _bw
    return out


@on_device("div")
def div(a: Tensor, b: Tensor) -> Tensor:
    out = Tensor(a.data / b.data, _parents=(a, b))

    def _bw():
        _accum(a, out.grad / b.data)
        _accum(b, -out.grad * a.data / (b.data ** 2))

    out._backward = _bw
    return out


@on_device("neg")
def neg(a: Tensor) -> Tensor:
    out = Tensor(-a.data, _parents=(a,))

    def _bw():
        _accum(a, -out.grad)

    out._backward = _bw
    return out


@on_device("pow_scalar")
def pow_scalar(a: Tensor, p: float) -> Tensor:
    out = Tensor(a.data ** p, _parents=(a,))

    def _bw():
        _accum(a, out.grad * p * a.data ** (p - 1))

    out._backward = _bw
    return out


@on_device("matmul")
def matmul(a: Tensor, b: Tensor) -> Tensor:
    out = Tensor(a.data @ b.data, _parents=(a, b))

    def _bw():
        # supports 2D @ 2D and batched (..., M, K) @ (..., K, N)
        if a.data.ndim >= 2 and b.data.ndim >= 2:
            _accum(a, out.grad @ np.swapaxes(b.data, -1, -2))
            _accum(b, np.swapaxes(a.data, -1, -2) @ out.grad)
        elif a.data.ndim == 1 and b.data.ndim == 1:
            _accum(a, out.grad * b.data)
            _accum(b, out.grad * a.data)
        else:
            # one 1-D operand, the other any ndim >= 2: promote the vector
            # to a matrix as NumPy does ((K,) -> (1, K) on the left, (K, 1)
            # on the right), use the batched formula, then drop the axis again.
            A = a.data[None, :] if a.data.ndim == 1 else a.data
            B = b.data[:, None] if b.data.ndim == 1 else b.data
            G = out.grad
            if a.data.ndim == 1:
                G = np.expand_dims(G, -2)
            if b.data.ndim == 1:
                G = np.expand_dims(G, -1)
            dA = G @ np.swapaxes(B, -1, -2)
            dB = np.swapaxes(A, -1, -2) @ G
            _accum(a, dA[..., 0, :] if a.data.ndim == 1 else dA)
            _accum(b, dB[..., 0] if b.data.ndim == 1 else dB)

    out._backward = _bw
    return out


@on_device("sum")
def sum_op(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    out = Tensor(a.data.sum(axis=axis, keepdims=keepdims), _parents=(a,))

    def _bw():
        g = out.grad
        if axis is not None and not keepdims:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            for ax in sorted([ax % a.ndim for ax in axes]):
                g = np.expand_dims(g, axis=ax)
        _accum(a, np.broadcast_to(g, a.shape).copy())

    out._backward = _bw
    return out


@on_device("mean")
def mean_op(a: Tensor, axis=None, keepdims: bool = False) -> Tensor:
    out = Tensor(a.data.mean(axis=axis, keepdims=keepdims), _parents=(a,))
    if axis is None:
        n = a.data.size
    else:
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        n = int(np.prod([a.shape[ax] for ax in axes]))

    def _bw():
        g = out.grad
        if axis is not None and not keepdims:
            axes_local = (axis,) if isinstance(axis, int) else tuple(axis)
            for ax in sorted([ax % a.ndim for ax in axes_local]):
                g = np.expand_dims(g, axis=ax)
        _accum(a, np.broadcast_to(g, a.shape).copy() / n)

    out._backward = _bw
    return out


@on_device("exp")
def exp(a: Tensor) -> Tensor:
    e = np.exp(a.data)
    out = Tensor(e, _parents=(a,))

    def _bw():
        _accum(a, out.grad * e)

    out._backward = _bw
    return out


@on_device("log")
def log(a: Tensor) -> Tensor:
    out = Tensor(np.log(a.data), _parents=(a,))

    def _bw():
        _accum(a, out.grad / a.data)

    out._backward = _bw
    return out


@on_device("relu")
def relu(a: Tensor) -> Tensor:
    mask = a.data > 0
    out = Tensor(np.where(mask, a.data, 0.0), _parents=(a,))  # -inf * 0 would be NaN

    def _bw():
        _accum(a, out.grad * mask)

    out._backward = _bw
    return out


@on_device("transpose")
def transpose(a: Tensor, axes=None) -> Tensor:
    if axes:
        # normalise negative axes: argsort of (-1, 0, 1) is not the inverse
        axes = tuple(ax % a.ndim for ax in axes)
    out = Tensor(a.data.transpose(axes) if axes else a.data.T,
                 _parents=(a,))

    def _bw():
        if not axes:
            _accum(a, out.grad.T, shared=True)
        else:
            inv = np.argsort(axes)
            _accum(a, out.grad.transpose(inv), shared=True)

    out._backward = _bw
    return out


@on_device("reshape")
def reshape(a: Tensor, shape) -> Tensor:
    out = Tensor(a.data.reshape(shape), _parents=(a,))

    def _bw():
        _accum(a, out.grad.reshape(a.shape), shared=True)

    out._backward = _bw
    return out


@on_device("sqrt")
def sqrt(a: Tensor) -> Tensor:
    s = np.sqrt(a.data)
    out = Tensor(s, _parents=(a,))

    def _bw():
        _accum(a, out.grad * 0.5 / s)

    out._backward = _bw
    return out


@on_device("gelu")
def gelu(a: Tensor) -> Tensor:
    """GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))"""
    x = a.data
    c = float(np.sqrt(2.0 / np.pi))  # python float: keeps float32 inputs float32
    inner = c * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    out = Tensor(0.5 * x * (1 + t), _parents=(a,))

    def _bw():
        # dGELU/dx = 0.5*(1+t) + 0.5*x*(1-t^2)*c*(1 + 0.134145*x^2)
        d_inner = c * (1.0 + 0.134145 * x ** 2)
        d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * d_inner
        _accum(a, out.grad * d)

    out._backward = _bw
    return out


@on_device("softmax")
def softmax(a: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable softmax: subtract max before exp."""
    # In place: one temporary instead of four (exp and divide reuse `s`).
    # About 40% faster than the textbook version; same numbers.
    s = a.data - a.data.max(axis=axis, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(axis=axis, keepdims=True)
    out = Tensor(s, _parents=(a,))

    def _bw():
        # softmax Jacobian-vector product: dx = s * (g - sum(g * s, axis))
        g = out.grad
        sum_term = (g * s).sum(axis=axis, keepdims=True)
        _accum(a, s * (g - sum_term))

    out._backward = _bw
    return out


def _check_indices(idx: np.ndarray, n: int, what: str):
    """Indices must be in [0, n). NumPy would wrap -1 to the last row/class,
    so a padding or ignore value of -1 would silently train on a real one."""
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise IndexError(f"{what} out of range [0, {n}): "
                         f"min {idx.min()}, max {idx.max()}")


def check_target_shape(logits_shape: tuple, targets: np.ndarray, what: str = "cross_entropy"):
    """targets must have exactly logits.shape[:-1]. A (1,) or flattened target
    would otherwise broadcast through the fancy index and give a wrong loss."""
    want = tuple(logits_shape[:-1])
    got = tuple(np.shape(targets))
    if got != want:
        raise ValueError(f"{what}: targets shape {got} must equal logits shape[:-1] "
                         f"{want} (logits {tuple(logits_shape)})")


def check_reduction(reduction: str):
    if reduction not in ("mean", "none"):
        raise ValueError(f"cross_entropy: reduction must be 'mean' or 'none', got {reduction!r}")


@on_device("embedding")
def embedding(table: Tensor, indices: np.ndarray) -> Tensor:
    """Gather rows of `table` by `indices`. Backward scatter-adds."""
    idx = np.asarray(indices, dtype=np.int64)
    _check_indices(idx, table.shape[0], "embedding index")
    out = Tensor(table.data[idx], _parents=(table,))

    def _bw():
        g = np.zeros_like(table.data)
        np.add.at(g, idx, out.grad)
        _accum(table, g)

    out._backward = _bw
    return out


@on_device("cross_entropy")
def cross_entropy_loss(logits: Tensor, targets: np.ndarray, reduction: str = "mean") -> Tensor:
    """Cross-entropy. logits: (..., V), targets: (...,) ints with exactly logits.shape[:-1].

    Computed as logsumexp - logits[target] in a numerically stable way.
    reduction="mean" (default) averages to a scalar; "none" returns the
    per-position losses with targets' shape, for weighting by the caller.
    """
    check_reduction(reduction)
    targets = np.asarray(targets, dtype=np.int64)
    check_target_shape(logits.data.shape, targets)
    flat_logits = logits.data.reshape(-1, logits.data.shape[-1])
    flat_targets = targets.reshape(-1)
    N, V = flat_logits.shape
    _check_indices(flat_targets, V, "cross_entropy target")

    shifted = flat_logits - flat_logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    row_loss = -log_probs[np.arange(N), flat_targets]
    if reduction == "none":
        out = Tensor(row_loss.reshape(targets.shape), _parents=(logits,))
    else:
        out = Tensor(row_loss.mean(), _parents=(logits,))

    # cache softmax probs for backward
    probs = np.exp(log_probs)

    def _bw():
        g = probs.copy()
        g[np.arange(N), flat_targets] -= 1.0
        if reduction == "none":
            g = g * np.asarray(out.grad).reshape(N, 1)
        else:
            g = g / N * out.grad
        _accum(logits, g.reshape(logits.shape))

    out._backward = _bw
    return out


@on_device("silu")
def silu(a: Tensor) -> Tensor:
    """SiLU/Swish: x * sigmoid(x). Used in SwiGLU FFNs."""
    x = np.clip(a.data, -20, 20)  # avoid overflow in exp(-x)
    sig = 1.0 / (1.0 + np.exp(-x))
    out = Tensor(a.data * sig, _parents=(a,))

    def _bw():
        # d/dx [x * sigmoid(x)] = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
        _accum(a, out.grad * (sig + a.data * sig * (1.0 - sig)))

    out._backward = _bw
    return out


@on_device("masked_fill")
def masked_fill(a: Tensor, mask: np.ndarray, value: float) -> Tensor:
    """Replace positions where mask==True with `value`. Grad zeroes there."""
    mask = np.asarray(mask, dtype=bool)
    out_data = np.where(mask, value, a.data)
    out = Tensor(out_data, _parents=(a,))

    def _bw():
        _accum(a, np.where(mask, 0.0, out.grad))

    out._backward = _bw
    return out


@on_device("dropout")
def dropout(a: Tensor, p: float) -> Tensor:
    """Inverted dropout: zero each element with prob p, scale survivors by
    1/(1-p) so the expected value is unchanged and eval needs no rescale.
    Uses np.random, so np.random.seed makes it reproducible."""
    assert 0.0 <= p < 1.0, "dropout p must be in [0, 1)"
    if p == 0.0:
        return a
    keep = (np.random.random_sample(a.shape) >= p).astype(a.data.dtype)
    keep /= (1.0 - p)
    out = Tensor(a.data * keep, _parents=(a,))

    def _bw():
        _accum(a, out.grad * keep)

    out._backward = _bw
    return out


@on_device("layer_norm")
def layer_norm(x: Tensor, gamma: Tensor, beta: Tensor | None = None,
               eps: float = 1e-5) -> Tensor:
    """Fused LayerNorm over the last dim: gamma * (x - mean) / sqrt(var + eps) + beta.

    One graph node instead of ~10 (mean, sub, mul, mean, add, sqrt, div, ...),
    with the textbook backward:
        xhat = (x - mean) * rstd,  dxhat = g * gamma
        dx   = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))
    """
    mu = x.data.mean(axis=-1, keepdims=True)
    xc = x.data - mu
    rstd = 1.0 / np.sqrt((xc * xc).mean(axis=-1, keepdims=True) + eps)
    xhat = xc * rstd
    y = xhat * gamma.data
    if beta is not None:
        y = y + beta.data
    parents = (x, gamma) if beta is None else (x, gamma, beta)
    out = Tensor(y, _parents=parents)

    def _bw():
        g = out.grad
        dxhat = g * gamma.data
        dx = rstd * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                     - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
        _accum(x, dx)
        _accum(gamma, g * xhat)
        if beta is not None:
            _accum(beta, g)

    out._backward = _bw
    return out
