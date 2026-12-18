"""numpy_grad.bundle: the reference reader runs a bundle bit for bit like the
eager model that was traced, and refuses broken or unknown bundles.

tests/data/toy.bundle was written once by numpy-grad-compiler (numpy-grad
itself never imports the compiler):

    from numpy_grad_compiler import trace, save_bundle
    from tests.test_bundle import make_toy
    model, inputs = make_toy()
    save_bundle(trace(model, inputs, params=model), "tests/data/toy.bundle", name="toy")

The model below is the source of truth: if it changes, write the bundle again.

Optional: NG_NAMI_BUNDLE=<dir> runs a nami-lm bundle made with
`python -m numpy_grad_compiler.bundle export-nami <runs/best> <dir>`.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

import numpy_grad as ng
from numpy_grad import Tensor, nn, ops
from numpy_grad.bundle import BundleError, load_bundle, run

TOY = Path(__file__).parent / "data" / "toy.bundle"


class Toy(nn.Module):
    """Small, but touches almost every op: embedding, layer_norm with and
    without beta, matmul, gelu, reshape/transpose, masked_fill, softmax,
    relu/sqrt/div/neg/exp/log, silu, pow, sum/mean with tuple axes, and
    cross_entropy with integer targets."""

    def __init__(self):
        self.emb = nn.Embedding(11, 8)
        self.ln = nn.LayerNorm(8)
        self.gamma2 = Tensor(np.random.randn(12) * 0.1 + 1.0, requires_grad=True)
        self.W = Tensor(np.random.randn(8, 12) * 0.3, requires_grad=True)
        self.b = Tensor(np.random.randn(12) * 0.1, requires_grad=True)

    def forward(self, ids, x, targets):
        h = self.ln(self.emb(ids) + x)                          # (2, 5, 8)
        y = (h @ self.W + self.b).gelu()                        # (2, 5, 12)
        logits = ops.layer_norm(y, self.gamma2)                 # no beta
        loss = ops.cross_entropy_loss(logits, targets)          # ()
        y = y.reshape((2, 5, 3, 4)).transpose((0, 2, 1, 3))     # (2, 3, 5, 4)
        mask = np.triu(np.ones((5, 4), dtype=bool), k=1)
        y = ops.masked_fill(y, mask, -1e9).softmax(axis=-1)
        z = y.relu() + (y * y + 1.0).sqrt() / 2.0 - (-y).exp().log()
        z = z.silu() + z ** 2
        return z.sum(axis=-1), z.mean(axis=(1, 2), keepdims=True), loss


def make_toy():
    """The toy model and its example inputs, float32, from fixed seeds."""
    prev = ng.set_default_dtype(np.float32)
    try:
        np.random.seed(0)
        model = Toy()
        rng = np.random.default_rng(1)
        ids = rng.integers(0, 11, size=(2, 5), dtype=np.int64)
        x = rng.standard_normal((2, 5, 8)).astype(np.float32)
        targets = rng.integers(0, 12, size=(2, 5), dtype=np.int64)
        return model, [ids, Tensor(x), targets]
    finally:
        ng.set_default_dtype(prev)


def raw(inputs):
    return [x.data if isinstance(x, Tensor) else x for x in inputs]


# ------------------------------------------------------------------ runs like the eager model
def test_toy_bundle_is_bitwise_equal_to_eager():
    model, inputs = make_toy()
    prev = ng.set_default_dtype(np.float32)
    try:
        want = [t.data for t in model(*inputs)]
    finally:
        ng.set_default_dtype(prev)

    got = run(load_bundle(TOY), raw(inputs))
    assert len(got) == len(want) == 3
    for g, w in zip(got, want):
        assert g.dtype == w.dtype == np.float32
        assert g.shape == w.shape
        assert g.tobytes() == w.tobytes()          # bit for bit, not just close


def test_toy_bundle_weights_are_the_models():
    model, _ = make_toy()
    values = load_bundle(TOY)["values"]
    for name, p in [("emb.weight", model.emb.weight), ("W", model.W), ("ln.gamma", model.ln.gamma)]:
        assert values[name].tobytes() == p.data.tobytes()


def test_run_restores_default_dtype_and_checks_inputs():
    b = load_bundle(TOY)
    _, inputs = make_toy()
    before = ng.get_default_dtype()
    run(b, raw(inputs))
    assert ng.get_default_dtype() is before
    bad = raw(inputs)
    bad[0] = bad[0].astype(np.int32)
    with pytest.raises(ValueError, match="traced at"):
        run(b, bad)


# ------------------------------------------------------------------ refusals
@pytest.fixture
def toy_copy(tmp_path):
    dst = tmp_path / "toy.bundle"
    shutil.copytree(TOY, dst)
    return dst


def rewrite_json(path, edit, rehash_in=None):
    """Edit a JSON file. With rehash_in, also fix its sha256 in that manifest,
    as someone who edits a bundle on purpose would."""
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    if rehash_in is not None:
        man = json.loads(rehash_in.read_text(encoding="utf-8"))
        man["files"][path.name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        rehash_in.write_text(json.dumps(man), encoding="utf-8")


def test_refuses_hash_mismatch(toy_copy):
    w = toy_copy / "weights.npz"
    data = bytearray(w.read_bytes())
    data[-100] ^= 1                                # one bit flipped
    w.write_bytes(bytes(data))
    with pytest.raises(BundleError, match="weights.npz changed"):
        load_bundle(toy_copy)


def test_refuses_edited_graph_with_stale_hash(toy_copy):
    rewrite_json(toy_copy / "graph.json", lambda g: g["nodes"][0].update(op="add"))
    with pytest.raises(BundleError, match="graph.json changed"):
        load_bundle(toy_copy)


def test_refuses_unknown_op(toy_copy):
    # Even with a correct hash, an op we cannot run is refused, never skipped.
    rewrite_json(toy_copy / "graph.json", lambda g: g["nodes"][3].update(op="fused"),
                 rehash_in=toy_copy / "manifest.json")
    with pytest.raises(BundleError, match="unknown op 'fused'"):
        load_bundle(toy_copy)


def test_refuses_newer_format_version(toy_copy):
    rewrite_json(toy_copy / "manifest.json", lambda m: m.update(format_version=2))
    with pytest.raises(BundleError, match="format_version 2 is not supported"):
        load_bundle(toy_copy)


def test_refuses_missing_manifest(toy_copy):
    (toy_copy / "manifest.json").unlink()
    with pytest.raises(BundleError, match="not a bundle"):
        load_bundle(toy_copy)


# ------------------------------------------------------------------ optional: nami-lm
@pytest.mark.skipif(not os.environ.get("NG_NAMI_BUNDLE"),
                    reason="set NG_NAMI_BUNDLE to an export-nami bundle")
def test_nami_bundle_runs():
    b = load_bundle(os.environ["NG_NAMI_BUNDLE"])
    rng = np.random.default_rng(0)
    inputs = []
    for d in b["graph"]["inputs"]:
        vocab = b["values"]["token_emb.weight"].shape[0]
        inputs.append(rng.integers(0, vocab, size=d["shape"]).astype(d["dtype"]))
    out = run(b, inputs)
    for o, d in zip(out, b["manifest"]["outputs"]):
        assert list(o.shape) == d["shape"] and o.dtype.name == d["dtype"]
        assert np.isfinite(o).all()
    assert run(b, inputs)[0].tobytes() == out[0].tobytes()     # deterministic
