"""OpenCL versions of ops.py, side by side with the NumPy ones.

Same shape as every op in ops.py:
  1. forward: launch a kernel, the result stays on the device;
  2. build a child Tensor with its parents;
  3. attach a _backward closure that launches more kernels.

An op returns NotImplemented for a case it does not handle (an axis or a
broadcast pattern without a kernel); dispatch.py then runs the NumPy op.
"""

from __future__ import annotations

from ..tensor import Tensor
from . import device
from .device import ClArray, _round_up

TS = 16     # tile size, must match matmul.cl
WG = 64     # work-group size, must match softmax.cl


def _dev_data(t: Tensor) -> ClArray:
    """The Tensor's data on the device. A host input is uploaded (counted)."""
    return t.data if device.is_device_array(t.data) else device.upload(t.data)


def _dev_grad(g) -> ClArray:
    return g if device.is_device_array(g) else device.upload(g)


def _accum(t: Tensor, g: ClArray):
    """Add gradient g into t.grad, on whichever side t lives (copy counted)."""
    if not t.requires_grad:
        return
    g = g.reshape(t.shape)
    if not device.is_device_array(t.data):
        g = g.to_host()
    t.grad = g if t.grad is None else t.grad + g


# ---------------------------------------------------------------- matmul

def _launch_matmul(A: ClArray, B: ClArray, batch: int, M: int, N: int, K: int,
                   transA=False, transB=False) -> ClArray:
    """C = op(A) @ op(B) for `batch` matrices. Returns C with shape (batch*M, N)."""
    dev = device.get_device()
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
            _accum(a, _launch_matmul(G, B, batch, M, K, N, transB=True))
        if b.requires_grad:   # dB = A^T @ G          (batch, K, M) x (batch, M, N)
            # with folded leading dims (batch == 1) this sums over all of them
            _accum(b, _launch_matmul(A, G, batch, K, N, M, transA=True))

    out._backward = _bw
    return out


# ---------------------------------------------------------------- softmax

def softmax(a: Tensor, axis: int = -1):
    if axis not in (-1, len(a.shape) - 1):
        return NotImplemented          # kernel reduces over the last axis only
    L = a.shape[-1]
    rows = a.data.size // max(L, 1)
    dev = device.get_device()
    X = _dev_data(a)
    S = ClArray(a.shape)
    # one work-group of WG work-items per row
    dev.k["softmax_fwd"](dev.queue, (rows * WG,), (WG,), X.buffer, S.buffer, L)
    out = Tensor(S, _parents=(a,))

    def _bw():
        if not a.requires_grad:
            return
        G = _dev_grad(out.grad)
        DX = ClArray(a.shape)
        dev.k["softmax_bwd"](dev.queue, (rows * WG,), (WG,),
                             S.buffer, G.buffer, DX.buffer, L)
        _accum(a, DX)

    out._backward = _bw
    return out


def _prod(xs) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n
