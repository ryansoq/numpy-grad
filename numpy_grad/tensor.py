"""Tensor — array-level autograd node wrapping np.ndarray."""

from __future__ import annotations

import numpy as np

from .cl.device import is_device_array  # pure Python; never imports pyopencl

# Global default float dtype. Every Tensor's data is stored in this dtype.
# float64 keeps the original behaviour (and is what gradcheck needs);
# float32 halves memory and roughly doubles BLAS throughput for training.
_default_dtype = np.float64


def set_default_dtype(dtype):
    """Set the dtype new Tensors are created with. Returns the previous one."""
    global _default_dtype
    dtype = np.dtype(dtype).type
    assert dtype in (np.float32, np.float64), "only float32 / float64"
    prev, _default_dtype = _default_dtype, dtype
    return prev


def get_default_dtype():
    return _default_dtype


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum grad along broadcasted axes so it matches `shape`."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, (g, s) in enumerate(zip(grad.shape, shape)):
        if s == 1 and g != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    __slots__ = ("data", "grad", "_parents", "_backward", "requires_grad")

    def __init__(self, data, requires_grad: bool = False, _parents=()):
        if is_device_array(data):
            self.data = data                # an OpenCL ClArray (float32)
        elif requires_grad and not _parents:
            # a parameter: own its memory, or the optimizer's in-place
            # updates would also change the caller's array
            self.data = np.array(data, dtype=_default_dtype)
        else:
            self.data = np.asarray(data, dtype=_default_dtype)
        self.grad: np.ndarray | None = None
        self._parents = _parents
        self._backward = lambda: None
        self.requires_grad = requires_grad or any(
            p.requires_grad for p in _parents
        )

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def device(self) -> str:
        """'cl' if the data is in OpenCL device memory, else 'cpu'."""
        return "cl" if is_device_array(self.data) else "cpu"

    def to(self, device: str) -> "Tensor":
        """Copy this tensor to 'cl' (OpenCL device, float32) or 'cpu'.

        A leaf (no parents, e.g. an input batch or a weight) becomes a new
        leaf on the other side with the same requires_grad. A tensor computed
        by ops goes through a graph node, so its gradient flows back across.
        Module.to() moves parameters in place instead."""
        if device not in ("cpu", "cl"):
            raise ValueError(f"device must be 'cpu' or 'cl', not {device!r}")
        if device == self.device:
            return self
        from .cl.dispatch import transfer
        if self._parents:
            return transfer(self, device)
        from .cl import device as _dev
        data = _dev.upload(self.data) if device == "cl" else self.data.to_host()
        return Tensor(data, requires_grad=self.requires_grad)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def backward(self, grad: np.ndarray | None = None):
        if grad is None:
            assert self.data.size == 1, "scalar-only when grad is None"
            if is_device_array(self.data):
                from .cl.device import full
                grad = full(self.shape, 1.0)
            else:
                grad = np.ones_like(self.data)

        topo = self._topo()
        # Gradients accumulate into leaves only. An intermediate node's .grad
        # is left over from an earlier backward() through a shared subgraph;
        # pushing it through again would double-count, so clear it first.
        for t in topo:
            if t._parents:
                t.grad = None
        self.grad = grad
        for t in reversed(topo):
            t._backward()

    def _topo(self) -> list:
        """Every node of the graph, parents before children. Iterative
        depth-first search: recursion hit Python's limit at ~1000 ops."""
        topo, visited = [], set()
        stack = [(self, False)]
        while stack:
            t, parents_done = stack.pop()
            if parents_done:
                topo.append(t)
                continue
            if id(t) in visited:
                continue
            visited.add(id(t))
            stack.append((t, True))
            for p in reversed(t._parents):
                if id(p) not in visited:
                    stack.append((p, False))
        return topo

    def zero_grad(self):
        for t in self._topo():
            t.grad = None

    # --- arithmetic ---
    def __add__(self, other):
        from .ops import add
        return add(self, _wrap(other))

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        from .ops import sub
        return sub(self, _wrap(other))

    def __rsub__(self, other):
        from .ops import sub
        return sub(_wrap(other), self)

    def __mul__(self, other):
        from .ops import mul
        return mul(self, _wrap(other))

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        from .ops import div
        return div(self, _wrap(other))

    def __rtruediv__(self, other):
        from .ops import div
        return div(_wrap(other), self)

    def __neg__(self):
        from .ops import neg
        return neg(self)

    def __matmul__(self, other):
        from .ops import matmul
        return matmul(self, _wrap(other))

    def __pow__(self, p):
        assert isinstance(p, (int, float)), "only scalar exponent"
        from .ops import pow_scalar
        return pow_scalar(self, p)

    # --- shape ---
    def reshape(self, *shape):
        from .ops import reshape
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return reshape(self, shape)

    def transpose(self, *axes):
        from .ops import transpose
        if not axes:
            axes = None
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return transpose(self, axes)

    @property
    def T(self):
        return self.transpose()

    def sum(self, axis=None, keepdims=False):
        from .ops import sum_op
        return sum_op(self, axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        from .ops import mean_op
        return mean_op(self, axis, keepdims)

    def relu(self):
        from .ops import relu
        return relu(self)

    def gelu(self):
        from .ops import gelu
        return gelu(self)

    def silu(self):
        from .ops import silu
        return silu(self)

    def exp(self):
        from .ops import exp
        return exp(self)

    def log(self):
        from .ops import log
        return log(self)

    def sqrt(self):
        from .ops import sqrt
        return sqrt(self)

    def softmax(self, axis: int = -1):
        from .ops import softmax
        return softmax(self, axis)

    def masked_fill(self, mask, value: float):
        from .ops import masked_fill
        return masked_fill(self, mask, value)


def _wrap(x):
    return x if isinstance(x, Tensor) else Tensor(x)
