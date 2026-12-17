"""Composable layers — built from primitives in ops.py.

The point: ANY layer (Linear, MLP, LayerNorm, attention) is just a sequence
of primitive ops. The autograd engine doesn't know about layers — it only
sees the expression graph.
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor
from . import ops


class Module:
    """Base class — collects parameters via __dict__ walking."""

    def parameters(self):
        seen, out = set(), []

        def walk(obj):
            if isinstance(obj, Tensor) and obj.requires_grad and id(obj) not in seen:
                seen.add(id(obj))
                out.append(obj)
            elif isinstance(obj, Module):
                for v in obj.__dict__.values():
                    walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v)

        walk(self)
        return out

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def train(self, mode: bool = True):
        """Set training mode on this module and every sub-module (only
        Dropout behaves differently). Returns self."""
        def walk(obj):
            if isinstance(obj, Module):
                obj.training = mode
                for v in obj.__dict__.values():
                    walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v)

        walk(self)
        return self

    def eval(self):
        return self.train(False)

    def to(self, device: str):
        """Move every parameter to 'cl' (OpenCL, float32) or 'cpu', in place:
        the same Tensor objects, so an optimizer made before or after still
        updates them. Gradients are cleared. Returns self."""
        if device not in ("cpu", "cl"):
            raise ValueError(f"device must be 'cpu' or 'cl', not {device!r}")
        from .cl import device as _dev
        for p in self.parameters():
            if p.device == device:
                continue
            p.data = _dev.upload(p.data) if device == "cl" else p.data.to_host()
            p.grad = None
        return self

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    """y = x @ W + b. He-style init."""

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        scale = np.sqrt(2.0 / in_dim)
        self.W = Tensor(
            np.random.randn(in_dim, out_dim) * scale, requires_grad=True
        )
        self.b = Tensor(np.zeros(out_dim), requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.W
        return out + self.b if self.b is not None else out


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x) if callable(layer) else layer.forward(x)
        return x


class Dropout(Module):
    """Inverted dropout. Active in training mode (the default); identity
    after .eval(). Switch with model.train() / model.eval()."""

    def __init__(self, p: float = 0.1):
        self.p = p
        self.training = True

    def forward(self, x: Tensor) -> Tensor:
        return ops.dropout(x, self.p) if self.training else x


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class SGD:
    def __init__(self, params, lr: float = 0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.params:
            p.grad = None


def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    diff = pred - target
    return (diff * diff).mean()


def cross_entropy(logits: Tensor, targets, reduction: str = "mean") -> Tensor:
    return ops.cross_entropy_loss(logits, targets, reduction=reduction)


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.gelu()


class SiLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.silu()


class SwiGLU(Module):
    """SwiGLU FFN (Shazeer 2020): SiLU(xW1) ⊙ (xW_gate) @ W2.

    Uses bias-free Linear layers. Per Shazeer's recommendation, the inner
    dim is 2/3 of d_ff to match parameter count of a 2-matrix GELU FFN.
    """

    def __init__(self, d_model: int, d_ff: int):
        d_inner = max(int(d_ff * 2 // 3), 1)
        self.w1 = Linear(d_model, d_inner, bias=False)
        self.gate = Linear(d_model, d_inner, bias=False)
        self.w2 = Linear(d_inner, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(self.w1(x).silu() * self.gate(x))


def clip_grad_norm_(params, max_norm: float) -> float:
    """Global gradient clipping (in place). Returns the pre-clip total norm.

    With OpenCL gradients the whole computation stays on the device and the
    norm comes back as a device scalar: float(norm) copies it (one download)."""
    grads = [p.grad for p in params if p.grad is not None]
    on_cl = [hasattr(g, "is_device_array") for g in grads]
    if any(on_cl):
        assert all(on_cl), "clip_grad_norm_: gradients are split between cpu and cl"
        from .cl.ops_cl import clip_grad_norm
        return clip_grad_norm(grads, max_norm)
    total = float(np.sqrt(sum((g * g).sum() for g in grads)))
    if total > max_norm:
        scale = max_norm / (total + 1e-8)
        for g in grads:
            g *= scale
    return total


class Embedding(Module):
    """Token embedding table. Forward: gather rows by integer indices."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        scale = np.sqrt(2.0 / (num_embeddings + embedding_dim))
        self.weight = Tensor(
            np.random.randn(num_embeddings, embedding_dim) * scale,
            requires_grad=True,
        )

    def forward(self, indices) -> Tensor:
        return ops.embedding(self.weight, indices)


class LayerNorm(Module):
    """LayerNorm over the last dim. y = gamma * (x - mean) / sqrt(var + eps) + beta

    Set bias=False to drop the additive beta term (modern practice — LLaMA,
    PaLM, GPT-NeoX. Per Stanford CS336 Lecture 3: bias is hard to learn at
    small scale, drop it).
    """

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True):
        self.gamma = Tensor(np.ones(dim), requires_grad=True)
        self.beta = (
            Tensor(np.zeros(dim), requires_grad=True) if bias else None
        )
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Fused op with a hand-written backward (ops.layer_norm); same math as
        # the composed mean/sub/pow/sqrt graph, one node instead of ~10.
        return ops.layer_norm(x, self.gamma, self.beta, self.eps)


class RMSNorm(Module):
    """Root Mean Square LayerNorm — the LLaMA / T5 / GPT-NeoX variant.

    y = gamma * x / sqrt(mean(x^2) + eps)

    Differences vs LayerNorm:
      - No mean centering (skips the subtract-mu step)
      - No additive beta bias (always gamma-only)
      - ~25% less compute (Zhang & Sennrich 2019 result), reportedly
        no quality loss in practice on Llama-scale models.

    Used in Llama 1/2/3, T5, GPT-NeoX, Falcon. Stanford CS336 Lec 3
    flags it as a "free speed + matched quality" swap from LayerNorm.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        self.gamma = Tensor(np.ones(dim), requires_grad=True)
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # mean(x^2) over last dim → scale to unit RMS, then re-scale by gamma.
        mean_sq = (x * x).mean(axis=-1, keepdims=True)
        normed = x / (mean_sq + self.eps).sqrt()
        return normed * self.gamma


class MultiHeadAttention(Module):
    """Causal multi-head self-attention via three separate projections.

    Three Linear layers (Wq/Wk/Wv) instead of one fused QKV — keeps the
    reshape graph simple, costs one extra matmul that BLAS handles in a blink.
    """

    def __init__(self, d_model: int, n_heads: int, bias: bool = True):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.Wq = Linear(d_model, d_model, bias=bias)
        self.Wk = Linear(d_model, d_model, bias=bias)
        self.Wv = Linear(d_model, d_model, bias=bias)
        self.Wo = Linear(d_model, d_model, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim

        # (B, T, D) -> (B, H, T, hd)
        def split_heads(t: Tensor) -> Tensor:
            return t.reshape(B, T, H, hd).transpose(0, 2, 1, 3)

        q = split_heads(self.Wq(x))
        k = split_heads(self.Wk(x))
        v = split_heads(self.Wv(x))

        # scores: (B, H, T, T)
        scores = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(hd))

        # causal mask: True where future
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = scores.masked_fill(mask, -1e9)

        attn = scores.softmax(axis=-1)
        out = attn @ v                                         # (B, H, T, hd)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.Wo(out)


class TransformerBlock(Module):
    """Pre-norm Transformer block: x + MHA(LN(x)); x + FFN(LN(x))."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None):
        d_ff = d_ff or 4 * d_model
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = LayerNorm(d_model)
        self.ff = Sequential(Linear(d_model, d_ff), GELU(), Linear(d_ff, d_model))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class AdamW:
    """AdamW with decoupled weight decay (Loshchilov 2019)."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0                              # step() calls
        # Bias correction counts each parameter's own updates (as PyTorch
        # does): a parameter with no gradient for a step is not advanced.
        self.steps = [0] * len(self.params)
        # moment buffers live where the parameter lives
        self.m = [self._zeros_like(p) for p in self.params]
        self.v = [self._zeros_like(p) for p in self.params]

    @staticmethod
    def _zeros_like(p):
        if p.device == "cl":
            from .cl import device as _dev
            return _dev.zeros(p.shape)
        return np.zeros_like(p.data)

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.steps[i] += 1
            if p.device == "cl":
                self._step_cl(i, p)
                continue
            data, grad = p.data, p.grad
            if self.wd:
                data -= self.lr * self.wd * data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * grad
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * grad ** 2
            t = self.steps[i]
            m_hat = self.m[i] / (1 - self.b1 ** t)
            v_hat = self.v[i] / (1 - self.b2 ** t)
            data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def _step_cl(self, i, p):
        """Same update as above, as one fused kernel per parameter (optim.cl)."""
        from .cl import device as _dev
        from .cl.ops_cl import adamw_step
        if not _dev.is_device_array(self.m[i]):
            # the model was moved after this optimizer was made: move the state once
            self.m[i], self.v[i] = _dev.upload(self.m[i]), _dev.upload(self.v[i])
        g = p.grad if _dev.is_device_array(p.grad) else _dev.upload(p.grad)
        adamw_step(p.data, g, self.m[i], self.v[i], self.lr, self.b1, self.b2,
                   self.eps, self.wd, self.steps[i])

    def zero_grad(self):
        for p in self.params:
            p.grad = None
