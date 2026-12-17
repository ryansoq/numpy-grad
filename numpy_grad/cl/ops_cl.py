"""OpenCL versions of ops.py, side by side with the NumPy ones.

Same shape as every op in ops.py:
  1. forward: launch a kernel, the result stays on the device;
  2. build a child Tensor with its parents;
  3. attach a _backward closure that launches more kernels.

An op returns NotImplemented for a case it does not handle (an axis or a
broadcast pattern without a kernel); dispatch.py then runs the NumPy op.

Sections: helpers, elementwise (+ broadcasting), views, reductions, matmul,
softmax, layer_norm, embedding, masked_fill, cross_entropy, optimizer.
OPS at the bottom maps each op name in ops.py to its CL version here.
"""

from __future__ import annotations

import numpy as np

from ..tensor import Tensor
from . import device
from .device import ClArray, _round_up

TS = 16     # tile size, must match matmul.cl
WG = 64     # work-group size of the row kernels (softmax, sum_to, layernorm, loss)

# op codes, must match elementwise.cl
OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_COPY = 0, 1, 2, 3, 4
U_SCALE, U_ADDC, U_POW, U_GELU, U_SILU, U_EXP, U_LOG, U_SQRT, U_RELU, U_RSUBC, U_RDIVC = range(11)


# ================================================================ helpers

def _dev():
    return device.get_device()


def _dev_data(t: Tensor) -> ClArray:
    """The Tensor's data on the device. A host input is uploaded (counted)."""
    return t.data if device.is_device_array(t.data) else device.upload(t.data)


def _dev_grad(g) -> ClArray:
    return g if device.is_device_array(g) else device.upload(g)


def _accum(t: Tensor, g: ClArray, shared: bool = False):
    """Add gradient g into t.grad. g may still have the broadcast output shape:
    sum it down to t's shape first (on the device). If t lives on the host,
    copy the gradient there (counted).

    shared=True: g is out.grad's buffer (add, sub, reshape, ... pass it
    straight through). A leaf must not keep it as its .grad: two parameters
    would share one buffer and clip_grad_norm's scale_by would run on it
    twice. So a leaf copies it, once (one kernel)."""
    if not t.requires_grad:
        return
    src = g
    if g.shape != tuple(t.shape):
        g = _unbroadcast(g, tuple(t.shape))
    if not device.is_device_array(t.data):
        g = g.to_host()
    if t.grad is None:
        if (shared and not t._parents and device.is_device_array(g)
                and g.buffer is src.buffer):
            g = _unary(U_SCALE, g, 1.0)       # own copy (x * 1.0 keeps inf/nan)
        t.grad = g
    else:
        t.grad = t.grad + g


def _launch(name, n, *args, wg=256):
    """One work-item per element, in work-groups of `wg`."""
    _dev().k[name](_dev().queue, (_round_up(max(n, 1), wg),), (wg,), *args)


def _launch_rows(name, rows, *args, wg=WG):
    """One work-group of `wg` work-items per row."""
    _dev().k[name](_dev().queue, (max(rows, 1) * wg,), (wg,), *args)


def _pad4(shape):
    shape = tuple(shape)
    return (1,) * (4 - len(shape)) + shape


def _contig_strides(shape):
    strides, s = [], 1
    for d in reversed(shape):
        strides.append(s)
        s *= d
    return tuple(reversed(strides))


def _bstrides(in_shape, out_shape):
    """Strides (4 of them) to read an `in_shape` array as if it had
    `out_shape`: 0 where the input dim is 1 and gets broadcast."""
    i4, o4 = _pad4(in_shape), _pad4(out_shape)
    return tuple(0 if (i == 1 and o != 1) else s
                 for i, o, s in zip(i4, o4, _contig_strides(i4)))


def _fits(*shapes):
    return all(len(s) <= 4 for s in shapes)


# ================================================================ elementwise

def _binary(op, A: ClArray, B: ClArray, out_shape) -> ClArray:
    Z = ClArray(out_shape)
    d = _pad4(out_shape)
    _launch("binary", Z.size, op, Z.buffer, A.buffer, B.buffer, Z.size,
            d[1], d[2], d[3], *_bstrides(A.shape, out_shape), *_bstrides(B.shape, out_shape))
    return Z


def _strided_copy(A: ClArray, out_shape, strides4) -> ClArray:
    """Z[i] = A[offset(i)]: transpose (permuted strides) or broadcast (0 strides)."""
    Z = ClArray(out_shape)
    d = _pad4(out_shape)
    _launch("binary", Z.size, OP_COPY, Z.buffer, A.buffer, A.buffer, Z.size,
            d[1], d[2], d[3], *strides4, 0, 0, 0, 0)
    return Z


def _broadcast_to(A: ClArray, shape) -> ClArray:
    return _strided_copy(A, shape, _bstrides(A.shape, shape))


def _unary(op, X: ClArray, p=0.0) -> ClArray:
    Z = ClArray(X.shape)
    _launch("unary", Z.size, op, Z.buffer, X.buffer, Z.size, float(p))
    return Z


def _unary_bwd(op, X: ClArray, G: ClArray, p=0.0) -> ClArray:
    DX = ClArray(X.shape)
    _launch("unary_bwd", DX.size, op, DX.buffer, X.buffer, G.buffer, DX.size, float(p))
    return DX


def _host_scalar(t):
    """A constant Python/NumPy number wrapped as a host Tensor (x * 0.25,
    x + 1e-5, ...). Passed to the kernel as an argument: nothing to upload."""
    if (not device.is_device_array(t.data) and t.data.size == 1
            and not t.requires_grad):
        return float(t.data.reshape(-1)[0])
    return None


def _scalar_op(name, a, b):
    """tensor (op) constant, or constant (op) tensor: one unary kernel."""
    ca, cb = _host_scalar(a), _host_scalar(b)
    t, c = (a, cb) if cb is not None else (b, ca)
    if np.broadcast_shapes(a.shape, b.shape) != tuple(t.shape):
        return NotImplemented                  # e.g. (1, 1) constant widening a (N,) tensor
    X = t.data
    if cb is not None:          # t op c
        op, p, gscale = {"add": (U_ADDC, c, 1.0), "sub": (U_ADDC, -c, 1.0),
                         "mul": (U_SCALE, c, c), "div": (U_SCALE, 1.0 / c, 1.0 / c)}[name]
    else:                       # c op t
        if name == "div":       # c / t: derivative -c / t^2 needs t
            out = Tensor(_unary(U_RDIVC, X, c), _parents=(b,))

            def _bw_div():
                if b.requires_grad:
                    _accum(b, _unary_bwd(U_RDIVC, X, _dev_grad(out.grad), c))
            out._backward = _bw_div
            return out
        op, p, gscale = {"add": (U_ADDC, c, 1.0), "sub": (U_RSUBC, c, -1.0),
                         "mul": (U_SCALE, c, c)}[name]
    out = Tensor(_unary(op, X, p), _parents=(t,))

    def _bw():
        if t.requires_grad:
            G = _dev_grad(out.grad)
            _accum(t, G if gscale == 1.0 else _unary(U_SCALE, G, gscale),
                   shared=gscale == 1.0)

    out._backward = _bw
    return out


def _binop(name, a, b):
    if _host_scalar(a) is not None or _host_scalar(b) is not None:
        return _scalar_op(name, a, b)
    out_shape = np.broadcast_shapes(a.shape, b.shape)
    if not _fits(a.shape, b.shape, out_shape):
        return NotImplemented
    A, B = _dev_data(a), _dev_data(b)
    op = {"add": OP_ADD, "sub": OP_SUB, "mul": OP_MUL, "div": OP_DIV}[name]
    Z = _binary(op, A, B, out_shape)
    out = Tensor(Z, _parents=(a, b))

    def _bw():
        G = _dev_grad(out.grad)
        # each gradient has the output shape; _accum sums broadcast dims away
        if name == "add":
            _accum(a, G, shared=True)
            _accum(b, G, shared=True)
        elif name == "sub":
            _accum(a, G, shared=True)
            if b.requires_grad:
                _accum(b, _unary(U_SCALE, G, -1.0))
        elif name == "mul":
            if a.requires_grad:
                _accum(a, _binary(OP_MUL, G, B, out_shape))
            if b.requires_grad:
                _accum(b, _binary(OP_MUL, G, A, out_shape))
        else:  # div: d/da = g / b,  d/db = -g * a / b^2 = -(g * out) / b
            if a.requires_grad:
                _accum(a, _binary(OP_DIV, G, B, out_shape))
            if b.requires_grad:
                t = _binary(OP_DIV, _binary(OP_MUL, G, Z, out_shape), B, out_shape)
                _accum(b, _unary(U_SCALE, t, -1.0))

    out._backward = _bw
    return out


def add(a, b):
    return _binop("add", a, b)


def sub(a, b):
    return _binop("sub", a, b)


def mul(a, b):
    return _binop("mul", a, b)


def div(a, b):
    return _binop("div", a, b)


def _unary_op(a, op, p=0.0, bw_uses_output=False):
    """Forward f(x); backward g * f'(.) from the input (or from the output,
    for exp and sqrt, whose derivatives are easiest written with it)."""
    X = _dev_data(a)
    Z = _unary(op, X, p)
    out = Tensor(Z, _parents=(a,))

    def _bw():
        if a.requires_grad:
            G = _dev_grad(out.grad)
            if op == U_SCALE:
                _accum(a, _unary(U_SCALE, G, p))
            else:
                _accum(a, _unary_bwd(op, Z if bw_uses_output else X, G, p))

    out._backward = _bw
    return out


def neg(a):
    return _unary_op(a, U_SCALE, -1.0)


def pow_scalar(a, p):
    return _unary_op(a, U_POW, p)


def gelu(a):
    return _unary_op(a, U_GELU)


def silu(a):
    return _unary_op(a, U_SILU)


def relu(a):
    return _unary_op(a, U_RELU)


def exp(a):
    return _unary_op(a, U_EXP, bw_uses_output=True)


def log(a):
    return _unary_op(a, U_LOG)


def sqrt(a):
    return _unary_op(a, U_SQRT, bw_uses_output=True)


# ================================================================ views

def reshape(a, shape):
    """Free: same buffer, new shape. No kernel at all."""
    out = Tensor(_dev_data(a).reshape(shape), _parents=(a,))

    def _bw():
        if a.requires_grad:
            _accum(a, _dev_grad(out.grad).reshape(a.shape), shared=True)

    out._backward = _bw
    return out


def _permute(X: ClArray, axes) -> ClArray:
    """Copy kernel: read X with permuted strides, write contiguously."""
    out_shape = tuple(X.shape[ax] for ax in axes)
    cs = _contig_strides(X.shape)
    strides = (0,) * (4 - len(axes)) + tuple(cs[ax] for ax in axes)
    return _strided_copy(X, out_shape, strides)


def transpose(a, axes=None):
    nd = len(a.shape)
    if nd > 4:
        return NotImplemented
    axes = tuple(reversed(range(nd))) if axes is None else tuple(ax % nd for ax in axes)
    out = Tensor(_permute(_dev_data(a), axes), _parents=(a,))

    def _bw():
        if a.requires_grad:
            _accum(a, _permute(_dev_grad(out.grad), tuple(np.argsort(axes))))

    out._backward = _bw
    return out


# ================================================================ reductions

def _sum_to(X: ClArray, shape) -> ClArray:
    """Sum X down to `shape` (same ndim, each dim kept or 1)."""
    Z = ClArray(shape)
    _launch_rows("sum_to", Z.size, Z.buffer, X.buffer, *_pad4(X.shape), *_pad4(shape))
    return Z


def _unbroadcast(G: ClArray, shape) -> ClArray:
    """Gradient of a broadcast: sum over the dims that were broadcast."""
    target = (1,) * (G.ndim - len(shape)) + tuple(shape)
    return _sum_to(G, target).reshape(shape)


def _reduce(a, axis, keepdims, scale_by_count):
    nd = len(a.shape)
    if nd > 4:
        return NotImplemented
    axes = tuple(range(nd)) if axis is None else \
        tuple(ax % nd for ax in ((axis,) if isinstance(axis, int) else axis))
    keep = tuple(1 if i in axes else s for i, s in enumerate(a.shape))
    final = keep if keepdims else tuple(s for i, s in enumerate(a.shape) if i not in axes)
    count = int(np.prod([a.shape[i] for i in axes]))
    scale = 1.0 / max(count, 1) if scale_by_count else 1.0

    Z = _sum_to(_dev_data(a), keep)
    if scale != 1.0:
        Z = _unary(U_SCALE, Z, scale)
    out = Tensor(Z.reshape(final), _parents=(a,))

    def _bw():
        if a.requires_grad:
            G = _broadcast_to(_dev_grad(out.grad).reshape(keep), a.shape)
            _accum(a, G if scale == 1.0 else _unary(U_SCALE, G, scale))

    out._backward = _bw
    return out


def sum_op(a, axis=None, keepdims=False):
    return _reduce(a, axis, keepdims, scale_by_count=False)


def mean_op(a, axis=None, keepdims=False):
    return _reduce(a, axis, keepdims, scale_by_count=True)


# ================================================================ matmul

def _launch_matmul(A: ClArray, B: ClArray, batch: int, M: int, N: int, K: int,
                   transA=False, transB=False) -> ClArray:
    """C = op(A) @ op(B) for `batch` matrices. Returns C with shape (batch*M, N)."""
    dev = _dev()
    C = ClArray((batch * M, N))
    # global size: one work-item per element of C, rounded up to whole tiles
    gsize = (_round_up(N, TS), _round_up(M, TS), batch)
    dev.k["matmul"](dev.queue, gsize, (TS, TS, 1),
                    A.buffer, B.buffer, C.buffer, M, N, K, int(transA), int(transB))
    return C


def matmul(a: Tensor, b: Tensor):
    sa, sb = a.shape, b.shape
    if len(sa) >= 2 and len(sb) == 2 and sa[-1] == sb[0]:
        # (..., M, K) @ (K, N): fold the leading dims into M, one big matmul.
        batch, M, K, N = 1, _prod(sa[:-1]), sa[-1], sb[1]
    elif len(sa) >= 3 and sa[:-2] == sb[:-2] and sa[-1] == sb[-2]:
        # (..., M, K) @ (..., K, N) with the same batch dims: batched matmul.
        batch, M, K, N = _prod(sa[:-2]), sa[-2], sa[-1], sb[-1]
    else:
        return NotImplemented          # 1-D or broadcast batch: NumPy handles it

    A, B = _dev_data(a), _dev_data(b)
    C = _launch_matmul(A, B, batch, M, N, K)
    out = Tensor(C.reshape(sa[:-1] + sb[-1:]), _parents=(a, b))

    def _bw():
        G = _dev_grad(out.grad)
        if a.requires_grad:   # dA = G @ B^T          (batch, M, N) x (batch, N, K)
            _accum(a, _launch_matmul(G, B, batch, M, K, N, transB=True).reshape(sa))
        if b.requires_grad:   # dB = A^T @ G          (batch, K, M) x (batch, M, N)
            # with folded leading dims (batch == 1) this sums over all of them
            _accum(b, _launch_matmul(A, G, batch, K, N, M, transA=True).reshape(sb))

    out._backward = _bw
    return out


# ================================================================ softmax

def softmax(a: Tensor, axis: int = -1):
    if axis not in (-1, len(a.shape) - 1):
        return NotImplemented          # kernel reduces over the last axis only
    L = a.shape[-1]
    rows = a.data.size // max(L, 1)
    X = _dev_data(a)
    S = ClArray(a.shape)
    _launch_rows("softmax_fwd", rows, X.buffer, S.buffer, L)
    out = Tensor(S, _parents=(a,))

    def _bw():
        if not a.requires_grad:
            return
        G = _dev_grad(out.grad)
        DX = ClArray(a.shape)
        _launch_rows("softmax_bwd", rows, S.buffer, G.buffer, DX.buffer, L)
        _accum(a, DX)

    out._backward = _bw
    return out


# ================================================================ layer_norm

def layer_norm(x, gamma, beta=None, eps=1e-5):
    D = x.shape[-1]
    rows = x.data.size // max(D, 1)
    X, Gm = _dev_data(x), _dev_data(gamma)
    Bt = _dev_data(beta) if beta is not None else Gm      # dummy when no beta
    Y, MEAN, RSTD = ClArray(x.shape), ClArray((rows,)), ClArray((rows,))
    _launch_rows("layernorm_fwd", rows, X.buffer, Gm.buffer, Bt.buffer, Y.buffer,
                 MEAN.buffer, RSTD.buffer, D, float(eps), int(beta is not None))
    parents = (x, gamma) if beta is None else (x, gamma, beta)
    out = Tensor(Y, _parents=parents)

    def _bw():
        G = _dev_grad(out.grad)
        DX, GX = ClArray(x.shape), ClArray(x.shape)
        _launch_rows("layernorm_bwd", rows, X.buffer, Gm.buffer, G.buffer,
                     MEAN.buffer, RSTD.buffer, DX.buffer, GX.buffer, D)
        _accum(x, DX)
        _accum(gamma, GX)              # summed over rows by _accum (broadcast)
        if beta is not None:
            _accum(beta, G, shared=True)

    out._backward = _bw
    return out


# ================================================================ embedding

def _valid_indices(idx, n):
    return idx.size == 0 or (idx.min() >= 0 and idx.max() < n)


def embedding(table, indices):
    idx = np.asarray(indices)
    V, D = table.shape
    if not _valid_indices(idx, V):
        return NotImplemented          # let NumPy raise the IndexError
    I = device.upload_int(idx)         # the batch's token ids: one upload
    T = _dev_data(table)
    total = idx.size * D
    Z = ClArray(idx.shape + (D,))
    _launch("embedding_fwd", total, Z.buffer, T.buffer, I.buffer, D, total)
    out = Tensor(Z, _parents=(table,))

    def _bw():
        if table.requires_grad:
            dT = device.zeros((V, D))
            _launch("embedding_bwd", total, dT.buffer, _dev_grad(out.grad).buffer,
                    I.buffer, D, total)
            _accum(table, dT)

    out._backward = _bw
    return out


# ================================================================ masked_fill

def masked_fill(a, mask, value):
    mask = np.asarray(mask, dtype=bool)
    if np.broadcast_shapes(mask.shape, a.shape) != tuple(a.shape) or not _fits(a.shape):
        return NotImplemented
    M = device.constant(mask)          # uploaded once, reused every step
    d, ms = _pad4(a.shape), _bstrides(mask.shape, a.shape)

    def fill(X, v):
        Z = ClArray(a.shape)
        _launch("masked_fill", Z.size, Z.buffer, X.buffer, M.buffer, Z.size,
                float(v), d[1], d[2], d[3], *ms)
        return Z

    out = Tensor(fill(_dev_data(a), value), _parents=(a,))

    def _bw():
        if a.requires_grad:
            _accum(a, fill(_dev_grad(out.grad), 0.0))

    out._backward = _bw
    return out


# ================================================================ cross_entropy

def cross_entropy(logits, targets, reduction="mean"):
    V = logits.shape[-1]
    N = logits.data.size // max(V, 1)
    from ..ops import check_target_shape, check_reduction
    check_reduction(reduction)
    targets = np.asarray(targets)
    check_target_shape(logits.shape, targets)       # same rule as NumPy, host-side only
    t = targets.reshape(-1)
    if t.size != N or not _valid_indices(t, V):
        return NotImplemented
    Tg = device.upload_int(t)          # the batch's targets: one upload
    X = _dev_data(logits)
    LOSS, LSE = ClArray((N,)), ClArray((N,))
    _launch_rows("cross_entropy_fwd", N, X.buffer, Tg.buffer, LOSS.buffer, LSE.buffer, V)
    if reduction == "none":
        loss, g_stride, inv_n = LOSS.reshape(targets.shape), 1, 1.0   # per-row losses
    else:
        loss, g_stride, inv_n = _unary(U_SCALE, _sum_to(LOSS, (1,)), 1.0 / N).reshape(()), 0, 1.0 / N
    out = Tensor(loss, _parents=(logits,))

    def _bw():
        if logits.requires_grad:
            G = _dev_grad(out.grad)    # d(loss): a scalar, or one per row; read by the kernel
            DX = ClArray(logits.shape)
            _launch("cross_entropy_bwd", DX.size, X.buffer, Tg.buffer, LSE.buffer,
                    G.buffer, DX.buffer, V, DX.size, g_stride, inv_n)
            _accum(logits, DX)

    out._backward = _bw
    return out


# ================================================================ optimizer

def adamw_step(p: ClArray, g: ClArray, m: ClArray, v: ClArray,
               lr, b1, b2, eps, wd, t):
    """One fused AdamW update of a device parameter, in place."""
    _launch("adamw", p.size, p.buffer, g.buffer, m.buffer, v.buffer, p.size,
            float(lr), float(b1), float(b2), float(eps), float(wd),
            1.0 - b1 ** t, 1.0 - b2 ** t)


def clip_grad_norm(grads, max_norm) -> ClArray:
    """Global gradient clipping on the device. Returns the pre-clip norm as a
    device scalar: float(...) it only if you really want it (one download)."""
    norms = ClArray((len(grads),))
    for k, g in enumerate(grads):
        _launch_rows("sumsq", 1, g.buffer, norms.buffer, k, g.size, wg=256)
    scale, total = ClArray((1,)), ClArray(())
    _launch("clip_coef", 1, norms.buffer, scale.buffer, total.buffer, len(grads),
            float(max_norm), wg=1)
    for g in grads:
        _launch("scale_by", g.size, g.buffer, scale.buffer, g.size)
    return total


def _prod(xs) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


# op name in ops.py (the @on_device name) -> CL implementation
OPS = {
    "add": add, "sub": sub, "mul": mul, "div": div, "neg": neg,
    "pow_scalar": pow_scalar, "exp": exp, "log": log, "sqrt": sqrt,
    "relu": relu, "gelu": gelu, "silu": silu,
    "reshape": reshape, "transpose": transpose,
    "sum": sum_op, "mean": mean_op,
    "matmul": matmul, "softmax": softmax, "layer_norm": layer_norm,
    "embedding": embedding, "masked_fill": masked_fill,
    "cross_entropy": cross_entropy,
}
