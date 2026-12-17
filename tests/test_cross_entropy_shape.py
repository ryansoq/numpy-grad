"""NG-01: cross_entropy must reject targets whose shape is not logits.shape[:-1].

Before the fix a (1,) target against 2 rows broadcast through the fancy index
and silently produced a wrong loss (1.126928 instead of 0.126928), on CPU and
-- via the NotImplemented fallback -- on OpenCL too."""

import warnings

import numpy as np
import pytest

import numpy_grad as ng
from numpy_grad import Tensor, nn, ops
from tests.test_cl import needs_cl

LOGITS = [[2.0, 0.0], [0.0, 2.0]]


@pytest.fixture(params=["cpu", pytest.param("cl", marks=needs_cl)])
def device(request):
    if request.param == "cpu":
        yield "cpu"
        return
    prev = ng.set_default_dtype(np.float32)
    ng.cl.enable("all")
    ng.cl.reset_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield "cl"
    ng.cl.disable()
    ng.set_default_dtype(prev)


def _t(data, device, grad=True):
    t = Tensor(np.asarray(data, dtype=np.float32), requires_grad=grad)
    return t.to("cl") if device == "cl" else t


def _host(x):
    return np.asarray(x.to_host() if hasattr(x, "to_host") else x)


def test_reference_value(device):
    loss = ops.cross_entropy_loss(_t(LOGITS, device), np.array([0, 1]))
    assert abs(float(_host(loss.data)) - 0.126928) < 1e-5


@pytest.mark.parametrize("targets", [np.array([0]), np.array(0), np.array([[0, 1]]),
                                     np.array([0, 1, 1])])
def test_wrong_shape_rejected(device, targets):
    with pytest.raises(ValueError, match="shape"):
        ops.cross_entropy_loss(_t(LOGITS, device), targets)


def test_same_count_wrong_shape_rejected(device):
    logits = _t(np.zeros((2, 3, 4)), device)
    with pytest.raises(ValueError, match="shape"):
        nn.cross_entropy(logits, np.zeros((3, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="shape"):
        nn.cross_entropy(logits, np.zeros(6, dtype=np.int64))


def test_btv_with_bt_backprops(device):
    rng = np.random.default_rng(0)
    logits = _t(rng.standard_normal((2, 3, 5)), device)
    loss = nn.cross_entropy(logits, rng.integers(0, 5, size=(2, 3)))
    loss.backward()
    g = _host(logits.grad)
    assert g.shape == (2, 3, 5)
    np.testing.assert_allclose(g.sum(-1), 0.0, atol=1e-6)   # softmax - onehot rows


def test_out_of_range_still_index_error(device):
    with pytest.raises(IndexError):
        ops.cross_entropy_loss(_t(LOGITS, device), np.array([0, 2]))


def test_shape_check_does_not_download(device):
    if device != "cl":
        pytest.skip("cl only")
    logits = _t(np.zeros((2, 3, 4)), device)
    ng.cl.reset_stats()
    with pytest.raises(ValueError):
        nn.cross_entropy(logits, np.zeros((3, 2), dtype=np.int64))
    st = ng.cl.stats()
    assert st.get("downloads", 0) == 0 and st["fallbacks"] == {}, st
