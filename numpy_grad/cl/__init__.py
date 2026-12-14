"""Optional OpenCL backend for numpy-grad. Tutorial: README_CL.md.

    import numpy_grad as ng
    ng.cl.enable(ops=["matmul", "softmax"])   # which kernels may run
    model.to("cl")                            # where the parameters live
    x = Tensor(batch).to("cl")                # where the input lives
    ...
    print(ng.cl.stats())                      # every host<->device copy, counted

Importing this package does not import pyopencl; that happens on first use.
NumPy (ops.py) stays the default and the reference.
"""

from .device import available, finish, init, get_device, upload, zeros, full, STATS
from .dispatch import enable, disable, is_enabled, IMPLEMENTED


def stats() -> dict:
    """A copy of the transfer counters: uploads, downloads, bytes, and how
    many times each op fell back to NumPy because its input was on the device."""
    return {**STATS, "fallbacks": dict(STATS["fallbacks"])}


def reset_stats():
    STATS.update(uploads=0, downloads=0, bytes_up=0, bytes_down=0, fallbacks={})


__all__ = ["available", "enable", "disable", "is_enabled", "IMPLEMENTED",
           "init", "get_device", "upload", "zeros", "full", "finish", "stats", "reset_stats"]
