"""numpy-grad — array-level autograd in pure NumPy.

A reverse-mode autograd engine where each node wraps an `np.ndarray`. Same
expression API as cpp-grad / micrograd, but ops run on whole arrays so BLAS
handles matmul at full speed.

Quickstart:

    import numpy as np
    from numpy_grad import Tensor

    x = Tensor(np.random.randn(8, 4))
    W = Tensor(np.random.randn(4, 2), requires_grad=True)
    y = (x @ W).relu().sum()
    y.backward()
    print(W.grad.shape)  # (4, 2)

float32 (default is float64):

    import numpy_grad
    numpy_grad.set_default_dtype(np.float32)  # before building the model

OpenCL (optional, needs pyopencl): see README_CL.md and numpy_grad.cl.
"""

from .tensor import Tensor, get_default_dtype, set_default_dtype
from . import nn
from . import cl   # optional OpenCL backend; pyopencl is imported only on use

__all__ = ["Tensor", "nn", "cl", "get_default_dtype", "set_default_dtype"]
__version__ = "0.1.0"
