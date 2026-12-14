"""How an op chooses between NumPy and OpenCL.

Every op in ops.py is decorated with @on_device("name"). When it is called:

  1. Nothing was ever put on the device?        -> NumPy, no checks (fast path).
  2. No input Tensor lives on the device?       -> NumPy.
  3. The op is enabled AND ops_cl has it AND
     ops_cl accepts these shapes?               -> OpenCL; the result stays on the device.
  4. Otherwise                                  -> NumPy, after copying each device
     input to the host through `transfer()`. Each copy is counted in
     ng.cl.stats(), and the first time per op name a warning says why.

Two separate questions, on purpose:
  * WHERE the data lives is decided by the tensors (Tensor.to / Module.to).
  * WHICH kernels may run is decided by ng.cl.enable(ops=[...]).
"""

from __future__ import annotations

import functools
import os
import sys
import warnings

from . import device

# ops that have a CL version in ops_cl.py (kept equal to ops_cl.OPS by a test;
# written out here so importing numpy_grad never imports ops_cl)
IMPLEMENTED = (
    "add", "sub", "mul", "div", "neg", "pow_scalar", "exp", "log", "sqrt",
    "relu", "gelu", "silu", "reshape", "transpose", "sum", "mean",
    "matmul", "softmax", "layer_norm", "embedding", "masked_fill", "cross_entropy",
)
_enabled: set[str] = set()
_warned: set[str] = set()


def enable(ops="all"):
    """Turn on CL kernels for some ops: enable(ops=["matmul"]) or enable("all")."""
    names = IMPLEMENTED if ops == "all" else ([ops] if isinstance(ops, str) else list(ops))
    for n in names:
        if n not in IMPLEMENTED:
            raise ValueError(f"no CL kernel for {n!r} yet; have {IMPLEMENTED}")
        _enabled.add(n)
    device.get_device()           # fail now, not in the middle of training
    return sorted(_enabled)


def disable(ops="all"):
    names = list(_enabled) if ops == "all" else ([ops] if isinstance(ops, str) else list(ops))
    for n in names:
        _enabled.discard(n)
    return sorted(_enabled)


def is_enabled(op: str) -> bool:
    return op in _enabled


def _on_cl(x) -> bool:
    return hasattr(x, "data") and device.is_device_array(x.data)


def on_device(name: str):
    """Decorator for ops.py: route one op to OpenCL or NumPy (see module doc)."""

    def deco(np_op):
        @functools.wraps(np_op)
        def op(*args, **kwargs):
            if not device.in_use():                                    # rule 1
                return np_op(*args, **kwargs)
            if not any(_on_cl(x) for x in (*args, *kwargs.values())):  # rule 2
                return np_op(*args, **kwargs)
            if name in _enabled:                                       # rule 3
                from . import ops_cl
                out = ops_cl.OPS[name](*args, **kwargs)
                if out is not NotImplemented:
                    return out
                why = "this shape/axis has no CL kernel"
            elif name in IMPLEMENTED:
                why = "not enabled (ng.cl.enable(ops=[...]))"
            else:
                why = "no CL kernel yet"
            return _fallback(name, why, np_op, args, kwargs)           # rule 4
        op.numpy = np_op          # the plain NumPy version, always reachable
        return op

    return deco


def _fallback(name, why, np_op, args, kwargs):
    fb = device.STATS["fallbacks"]
    fb[name] = fb.get(name, 0) + 1
    if name not in _warned:
        _warned.add(name)
        msg = (f"numpy_grad.cl: {name!r} runs on NumPy ({why}); its device "
               f"inputs are copied to the host. Count: ng.cl.stats()")
        if sys.version_info >= (3, 12):   # point at the user's line, not ours
            pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            warnings.warn(msg, skip_file_prefixes=(pkg,))
        else:
            warnings.warn(msg, stacklevel=3)
    args = [transfer(x, "cpu") if _on_cl(x) else x for x in args]
    kwargs = {k: transfer(v, "cpu") if _on_cl(v) else v for k, v in kwargs.items()}
    return np_op(*args, **kwargs)


def transfer(t, dev: str):
    """A graph node that copies a Tensor between host and device.

    Forward copies the data; backward copies the gradient the other way.
    So autograd works across devices, and every copy is counted.
    """
    from ..tensor import Tensor

    on_cl = device.is_device_array(t.data)
    if dev == "cl":
        if on_cl:
            return t
        out = Tensor(device.upload(t.data), _parents=(t,))
    elif dev == "cpu":
        if not on_cl:
            return t
        out = Tensor(t.data.to_host(), _parents=(t,))
    else:
        raise ValueError(f"device must be 'cpu' or 'cl', not {dev!r}")

    def _bw():
        if not t.requires_grad:       # nobody needs this gradient: don't copy it
            return
        g = out.grad
        g = g.to_host() if dev == "cl" else device.upload(g)
        t.grad = g if t.grad is None else t.grad + g

    out._backward = _bw
    return out
