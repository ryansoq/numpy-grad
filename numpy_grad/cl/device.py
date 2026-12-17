"""The OpenCL device: one context, one queue, compiled kernels, and ClArray.

Nothing here imports pyopencl until a device array is actually made, so
`import numpy_grad` works on machines without pyopencl or a GPU.

Read this file top to bottom:
  1. get_device()  picks a platform + device, makes a Context and a CommandQueue,
                   compiles the .cl files in kernels/.
  2. ClArray       a float32 buffer on the device plus its shape. That is all.
  3. upload() / upload_int() / constant() / ClArray.to_host()
                   the only places bytes cross between host and device.
                   All are counted in STATS, so you can see every copy.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

KERNEL_DIR = Path(__file__).parent / "kernels"

# Every host<->device copy is counted here. ng.cl.stats() returns a copy of it.
STATS = {"uploads": 0, "downloads": 0, "bytes_up": 0, "bytes_down": 0,
         "fallbacks": {}}

_device = None      # the one Device, made on first use
_in_use = False     # becomes True the first time anything is put on the device


def in_use() -> bool:
    """True once any ClArray has been made. While False, every op runs the
    plain NumPy path with no checks at all."""
    return _in_use


def available() -> bool:
    """True if pyopencl imports and there is at least one OpenCL device."""
    try:
        import pyopencl as cl
        return any(p.get_devices() for p in cl.get_platforms())
    except Exception:
        return False


class Device:
    """Platform -> device -> context -> queue, plus the compiled kernels."""

    def __init__(self, platform: int | None = None, device: int | None = None):
        import pyopencl as cl
        self.cl = cl

        # 1. platform: one vendor's OpenCL driver (AMD, NVIDIA, Intel, ...).
        # 2. device:   one GPU (or CPU) that driver can see.
        # Default: the first GPU on any platform; set NUMPY_GRAD_CL="p,d" to pick.
        if platform is None and os.environ.get("NUMPY_GRAD_CL"):
            platform, device = (int(v) for v in os.environ["NUMPY_GRAD_CL"].split(","))
        platforms = cl.get_platforms()
        if platform is not None:
            self.device = platforms[platform].get_devices()[device or 0]
        else:
            gpus = [d for p in platforms for d in p.get_devices(cl.device_type.ALL)
                    if d.type & cl.device_type.GPU]
            anything = [d for p in platforms for d in p.get_devices()]
            if not anything:
                raise RuntimeError("pyopencl found no OpenCL device")
            self.device = (gpus or anything)[0]

        # 3. context: owns buffers and programs for the devices in it.
        self.ctx = cl.Context([self.device])
        # 4. queue: we put work (kernel launches, copies) on it; it runs in order.
        self.queue = cl.CommandQueue(self.ctx)
        # A training step makes hundreds of temporary arrays. Asking the driver
        # for fresh memory each time is slow, so a pool keeps freed buffers and
        # hands them out again. (Safe with one in-order queue: a reused buffer
        # is only written by kernels queued after the ones that read it.)
        import pyopencl.tools
        self.pool = cl.tools.MemoryPool(cl.tools.ImmediateAllocator(self.queue))

        # 5. program: compile all .cl files once (the driver caches the binary).
        src = "\n".join(p.read_text(encoding="utf-8")
                        for p in sorted(KERNEL_DIR.glob("*.cl")))
        self.program = cl.Program(self.ctx, src).build()

        # 6. kernels. set_scalar_arg_dtypes tells pyopencl the C type of each
        # scalar argument up front (None = buffer). Without it every launch
        # costs ~100 us of Python; with it, ~2 us (see benchmarks/opencl.md).
        i32, f32 = np.int32, np.float32
        self.k = {}
        for name, types in {
            # matmul.cl, softmax.cl
            "matmul":       [None, None, None, i32, i32, i32, i32, i32],
            "softmax_fwd":  [None, None, i32],
            "softmax_bwd":  [None, None, None, i32],
            # elementwise.cl
            "axpby":        [None, f32, None, f32, None, i32],
            "fill":         [None, f32, i32],
            "binary":       [i32, None, None, None, i32] + [i32] * 11,
            "unary":        [i32, None, None, i32, f32],
            "unary_bwd":    [i32, None, None, None, i32, f32],
            "masked_fill":  [None, None, None, i32, f32] + [i32] * 7,
            # reduce.cl
            "sum_to":       [None, None] + [i32] * 8,
            # layernorm.cl
            "layernorm_fwd": [None] * 6 + [i32, f32, i32],
            "layernorm_bwd": [None] * 7 + [i32],
            # embedding.cl
            "embedding_fwd": [None, None, None, i32, i32],
            "embedding_bwd": [None, None, None, i32, i32],
            # loss.cl
            "cross_entropy_fwd": [None, None, None, None, i32],
            "cross_entropy_bwd": [None] * 5 + [i32, i32, i32, f32],
            # optim.cl
            "adamw":        [None] * 4 + [i32] + [f32] * 7,
            "sumsq":        [None, None, i32, i32],
            "clip_coef":    [None, None, None, i32, f32],
            "scale_by":     [None, None, i32],
        }.items():
            kern = cl.Kernel(self.program, name)
            kern.set_scalar_arg_dtypes(types)
            self.k[name] = kern

    def __repr__(self):
        d = self.device
        return f"<cl.Device {d.name.strip()} | {d.platform.name.strip()} | {d.version.strip()}>"


def get_device() -> Device:
    global _device
    if _device is None:
        _device = Device()
    return _device


def init(platform: int | None = None, device: int | None = None) -> Device:
    """Choose the device explicitly (optional; get_device() picks one lazily)."""
    global _device
    _device = Device(platform, device)
    return _device


class ClArray:
    """A float32, C-contiguous array that lives in device memory.

    It has a shape and a buffer, and very little else: a few in-place
    arithmetic helpers so gradients can be accumulated and SGD can update
    parameters without leaving the device. Anything else is an op's job.
    """

    is_device_array = True
    dtype = np.dtype(np.float32)

    def __init__(self, shape, buffer=None):
        global _in_use
        _in_use = True
        dev = get_device()
        self.shape = tuple(int(s) for s in shape)
        self.size = math.prod(self.shape)
        if buffer is None:
            # from the pool; OpenCL refuses 0-byte buffers, so at least one float
            buffer = dev.pool.allocate(max(self.size, 1) * 4)
        self.buffer = buffer

    # --- what Tensor and autograd need ---
    @property
    def ndim(self):
        return len(self.shape)

    @property
    def nbytes(self):
        return self.size * 4

    def reshape(self, *shape):
        """Same buffer, new shape (free: no copy, no kernel)."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = list(shape)
        if -1 in shape:
            i = shape.index(-1)
            rest = math.prod(s for j, s in enumerate(shape) if j != i)
            shape[i] = self.size // max(rest, 1)
        assert math.prod(shape) == self.size, f"cannot reshape {self.shape} to {shape}"
        return ClArray(shape, self.buffer)

    def to_host(self) -> np.ndarray:
        """Copy device -> host. Counted in ng.cl.stats()['downloads']."""
        out = np.empty(self.shape, np.float32)
        dev = get_device()
        dev.cl.enqueue_copy(dev.queue, out, self.buffer)  # blocks until done
        STATS["downloads"] += 1
        STATS["bytes_down"] += out.nbytes
        return out

    def __float__(self):
        """float(loss.data): copies ONE number to the host (counted)."""
        assert self.size == 1, "float() needs a single element"
        return float(self.to_host().reshape(-1)[0])

    def __array__(self, *args, **kwargs):
        # NumPy would otherwise copy silently. Make every copy explicit.
        raise TypeError("ClArray lives on the device: call .to_host() "
                        "(or Tensor.to('cpu')) to copy it to NumPy explicitly")

    def __repr__(self):
        return f"ClArray(shape={self.shape}, float32)"

    # --- elementwise helpers: all one kernel, z = a*x + b*y ---
    def _axpby(self, a, x, b, y, out=None):
        assert x.size == y.size == self.size, (x.shape, y.shape, self.shape)
        out = out if out is not None else ClArray(self.shape)
        dev = get_device()
        n = self.size
        dev.k["axpby"](dev.queue, (_round_up(n, 256),), (256,),
                       out.buffer, float(a), x.buffer, float(b), y.buffer, n)
        return out

    def __add__(self, other):
        return self._axpby(1.0, self, 1.0, _same_device(other, self))

    def __sub__(self, other):
        return self._axpby(1.0, self, -1.0, _same_device(other, self))

    def __iadd__(self, other):
        return self._axpby(1.0, self, 1.0, _same_device(other, self), out=self)

    def __isub__(self, other):
        return self._axpby(1.0, self, -1.0, _same_device(other, self), out=self)

    def __mul__(self, s):
        if not isinstance(s, (int, float, np.floating)):
            raise TypeError("ClArray * only takes a Python scalar")
        return self._axpby(float(s), self, 0.0, self)

    __rmul__ = __mul__

    def __imul__(self, s):
        if not isinstance(s, (int, float, np.floating)):
            raise TypeError("ClArray *= only takes a Python scalar")
        return self._axpby(float(s), self, 0.0, self, out=self)

    def __neg__(self):
        return self * -1.0


def _round_up(n: int, m: int) -> int:
    return (n + m - 1) // m * m


def _same_device(other, like: ClArray) -> ClArray:
    if isinstance(other, ClArray):
        assert other.size == like.size, f"shape mismatch {other.shape} vs {like.shape}"
        return other
    raise TypeError("ClArray arithmetic needs both sides on the device; "
                    "move the NumPy array with numpy_grad.cl.upload() first")


def upload(a) -> ClArray:
    """Copy host -> device (as float32). Counted in ng.cl.stats()['uploads']."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    dev = get_device()
    out = ClArray(a.shape)
    if a.size:
        dev.cl.enqueue_copy(dev.queue, out.buffer, a)
    STATS["uploads"] += 1
    STATS["bytes_up"] += a.nbytes
    return out


class IntBuffer:
    """int32 indices on the device (token ids, targets). Not a ClArray:
    autograd never sees it, kernels only read it."""

    def __init__(self, a):
        a = np.ascontiguousarray(a, dtype=np.int32)
        dev = get_device()
        self.shape, self.size = a.shape, a.size
        self.buffer = dev.pool.allocate(max(a.size, 1) * 4)
        if a.size:
            dev.cl.enqueue_copy(dev.queue, self.buffer, a)
        STATS["uploads"] += 1
        STATS["bytes_up"] += a.nbytes


def upload_int(a) -> IntBuffer:
    """Copy integer indices host -> device as int32. Counted as an upload."""
    return IntBuffer(a)


_constants: dict = {}


def constant(a) -> ClArray:
    """Upload a constant array (like the causal mask) once and reuse it.

    The model rebuilds its mask with np.triu(...) on every forward pass; the
    cache is keyed by the array's shape and bytes, so the same mask is uploaded
    (and counted) only the first time. Only for small, truly constant arrays."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    key = (a.shape, a.tobytes())
    if key not in _constants:
        if len(_constants) > 64:          # don't grow without bound
            _constants.clear()
        _constants[key] = upload(a)
    return _constants[key]


def zeros(shape) -> ClArray:
    return full(shape, 0.0)


def full(shape, value: float) -> ClArray:
    out = ClArray(shape)
    dev = get_device()
    dev.k["fill"](dev.queue, (_round_up(max(out.size, 1), 256),), (256,),
                  out.buffer, float(value), out.size)
    return out


def is_device_array(x) -> bool:
    return isinstance(x, ClArray)


def finish():
    """Wait until every queued kernel has run (for timing)."""
    if _device is not None:
        _device.queue.finish()
