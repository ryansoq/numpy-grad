"""dropout op + nn.Dropout (inverted dropout, train/eval mode)."""

import numpy as np

from numpy_grad import Tensor
from numpy_grad.nn import Dropout, Linear, Sequential
from numpy_grad.ops import dropout


def test_dropout_scales_and_zeros():
    np.random.seed(0)
    x = Tensor(np.ones((200, 50)))
    y = dropout(x, 0.25).data
    kept = y != 0
    assert np.allclose(y[kept], 1 / 0.75)
    assert abs(kept.mean() - 0.75) < 0.02
    assert abs(y.mean() - 1.0) < 0.03      # inverted: expectation preserved


def test_dropout_p0_is_identity():
    x = Tensor(np.random.randn(3, 4))
    assert dropout(x, 0.0) is x


def test_dropout_grad_matches_mask():
    # Gradient = the same mask the forward used: d(sum(w * y))/dx = w * keep/(1-p).
    np.random.seed(1)
    x = Tensor(np.random.randn(6, 7), requires_grad=True)
    w = np.random.randn(6, 7)
    y = dropout(x, 0.4)
    (y * w).sum().backward()
    scale = np.where(x.data != 0, y.data / x.data, 0.0)
    assert np.allclose(x.grad, w * scale)
    assert set(np.round(np.unique(scale), 6)) <= {0.0, round(1 / 0.6, 6)}


def test_dropout_gradcheck_with_fixed_seed():
    # Re-seeding before every forward fixes the mask, so central differences apply.
    from tests.test_ops import gradcheck

    def f(x):
        np.random.seed(123)
        return (dropout(x, 0.3) * x).sum()

    gradcheck(f, (4, 5))


def test_module_train_eval():
    np.random.seed(0)
    net = Sequential(Linear(8, 8), Dropout(0.5), Linear(8, 2))
    x = Tensor(np.random.randn(4, 8))
    assert net.layers[1].training
    a, b = net(x).data, net(x).data
    assert not np.allclose(a, b)           # training: random masks differ
    assert net.eval() is net and not net.layers[1].training
    a, b = net(x).data, net(x).data
    assert np.allclose(a, b)               # eval: deterministic identity
    net.train()
    assert net.layers[1].training
