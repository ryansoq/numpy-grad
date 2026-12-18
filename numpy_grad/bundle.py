"""Read and run a model bundle (format v1), one op at a time.

A bundle is a directory that stores a model's forward pass as data:

    manifest.json   format version + the sha256 of every other file
    graph.json      the ops, in order: {"id": "t4", "op": "add", "in": ["t2", "t3"]}
    weights.npz     every param and const array, keyed by its graph id

Bundles are written by numpy-grad-compiler (`save_bundle`, `export-nami`); the
full spec is docs/bundle-format.md there. This module is the plain reference
reader: it checks the files, then runs each node with the matching numpy-grad
op, top to bottom. No fusion and no caching, so it gives the same bits as the
Python model that was traced.

    from numpy_grad.bundle import load_bundle, run
    b = load_bundle("toy.bundle")
    outs = run(b, [ids])            # a list of np.ndarray, one per graph output

It only needs json, hashlib, numpy and numpy-grad's own ops. Only load bundles
from a source you trust: the hashes catch a changed or half-copied file, but
nothing signs the manifest.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import ops
from .tensor import Tensor, set_default_dtype

FORMAT = "ng-bundle"
FORMAT_VERSION = 1          # the newest version this reader understands

# Graph op name -> (numpy-grad function, names of its edge arguments in `in` order).
# An op that is not here is refused: skipping a node would give a wrong answer.
OPS = {
    "add": (ops.add, ["a", "b"]),
    "sub": (ops.sub, ["a", "b"]),
    "mul": (ops.mul, ["a", "b"]),
    "div": (ops.div, ["a", "b"]),
    "neg": (ops.neg, ["a"]),
    "pow_scalar": (ops.pow_scalar, ["a"]),
    "matmul": (ops.matmul, ["a", "b"]),
    "sum": (ops.sum_op, ["a"]),
    "mean": (ops.mean_op, ["a"]),
    "exp": (ops.exp, ["a"]),
    "log": (ops.log, ["a"]),
    "sqrt": (ops.sqrt, ["a"]),
    "relu": (ops.relu, ["a"]),
    "gelu": (ops.gelu, ["a"]),
    "silu": (ops.silu, ["a"]),
    "softmax": (ops.softmax, ["a"]),
    "transpose": (ops.transpose, ["a"]),
    "reshape": (ops.reshape, ["a"]),
    "embedding": (ops.embedding, ["table", "indices"]),
    "masked_fill": (ops.masked_fill, ["a", "mask"]),
    "layer_norm": (ops.layer_norm, ["x", "gamma", "beta"]),   # beta is optional
    "dropout": (ops.dropout, ["a"]),
    "cross_entropy": (ops.cross_entropy_loss, ["logits", "targets"]),
}

# These edges are integer or bool arrays (token ids, a mask, class labels).
# They are passed as they are; every other edge is a float Tensor.
ARRAY_EDGES = {"indices", "mask", "targets"}


class BundleError(ValueError):
    """The bundle is broken, changed, or newer than this reader."""


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_bundle(path):
    """Check a bundle and load it into memory.

    Returns a dict: {"manifest": ..., "graph": ..., "values": {id: np.ndarray}}.
    Raises BundleError if any check fails (see the spec, "Loading checks").
    """
    path = Path(path)
    if not (path / "manifest.json").is_file():
        raise BundleError(f"{path}: no manifest.json, so not a bundle")
    man = _read_json(path / "manifest.json")

    # 1. A format we know, and not a version from the future.
    if man.get("format") != FORMAT:
        raise BundleError(f"{path}: format {man.get('format')!r} is not {FORMAT!r}")
    version = man.get("format_version")
    if not isinstance(version, int) or not 1 <= version <= FORMAT_VERSION:
        raise BundleError(f"{path}: format_version {version!r} is not supported; "
                          f"this reader knows versions up to {FORMAT_VERSION}")

    # 2. Every listed file is there and has the hash the manifest wrote down.
    files = man.get("files", {})
    for required in ("graph.json", "weights.npz"):
        if required not in files:
            raise BundleError(f"{path}: manifest does not list {required}")
    for name, meta in files.items():
        f = path / name
        if not f.is_file():
            raise BundleError(f"{path}: {name} is missing")
        if hashlib.sha256(f.read_bytes()).hexdigest() != meta["sha256"]:
            raise BundleError(f"{path}: {name} changed or is corrupt (sha256 mismatch)")

    # 3. graph.json agrees with the manifest.
    graph = _read_json(path / "graph.json")
    for key in ("format", "format_version", "dtype", "inputs"):
        if graph.get(key) != man.get(key):
            raise BundleError(f"{path}: graph.json {key} differs from the manifest")

    # 4. Every op is one we can run.
    for node in graph["nodes"]:
        if node["op"] not in OPS:
            raise BundleError(f"{path}: node {node['id']} has unknown op {node['op']!r}")

    # 5. weights.npz holds exactly the params and consts, as declared.
    declared = {d["id"]: d for d in graph["params"] + graph["consts"]}
    with np.load(path / "weights.npz", allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    if set(values) != set(declared):
        raise BundleError(f"{path}: weights.npz ids differ from the graph's params + consts")
    for id_, d in declared.items():
        v = values[id_]
        if list(v.shape) != d["shape"] or v.dtype.name != d["dtype"]:
            raise BundleError(f"{path}: {id_} is {v.dtype.name}{list(v.shape)}, "
                              f"graph says {d['dtype']}{d['shape']}")
        # 6. A small const also written inline must match its stored array.
        if "value" in d and not np.array_equal(np.asarray(d["value"], dtype=v.dtype), v):
            raise BundleError(f"{path}: const {id_} inline value differs from weights.npz")

    return {"manifest": man, "graph": graph, "values": values}


def run(bundle, inputs):
    """Run the graph on `inputs` (np arrays, in the order of graph "inputs").

    Returns one np.ndarray per graph output.
    """
    graph = bundle["graph"]
    if len(inputs) != len(graph["inputs"]):
        raise ValueError(f"expected {len(graph['inputs'])} inputs, got {len(inputs)}")

    # env maps every id in the graph to its current value (a plain np.ndarray).
    env = dict(bundle["values"])
    for d, x in zip(graph["inputs"], inputs):
        x = np.asarray(x)
        if list(x.shape) != d["shape"] or x.dtype.name != d["dtype"]:
            raise ValueError(f"input {d['id']}: got {x.dtype.name}{list(x.shape)}, "
                             f"the graph was traced at {d['dtype']}{d['shape']}")
        env[d["id"]] = x

    # Run in the dtype the model was traced in: Tensor(...) casts float values
    # to the default dtype, exactly as it did during the traced forward.
    prev = set_default_dtype(np.dtype(graph["dtype"]))
    try:
        for node in graph["nodes"]:
            fn, edge_names = OPS[node["op"]]
            # attrs are the op's keyword arguments. JSON has no tuples, so a
            # list such as axis=[1, 2] goes back to (1, 2): NumPy wants a tuple.
            kwargs = {k: tuple(v) if isinstance(v, list) else v
                      for k, v in node.get("attr", {}).items()}
            # zip stops at the shorter list, so layer_norm without beta works.
            for name, id_ in zip(edge_names, node["in"]):
                kwargs[name] = env[id_] if name in ARRAY_EDGES else Tensor(env[id_])
            env[node["id"]] = fn(**kwargs).data
    finally:
        set_default_dtype(prev)
    return [env[o] for o in graph["outputs"]]
