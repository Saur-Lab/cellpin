"""Data contracts and numerical helpers shared by the study stages."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(
            value, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)
        )
        + "\n"
    )
    os.replace(temp, path)


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def strings(node):
    return np.asarray(read_elem(node)).astype(str)


def genes(f):
    return strings(f["var"][f["var"].attrs.get("_index", "_index")])


def observations(f, keys):
    return pd.DataFrame({k: strings(f["obs"][k]) for k in keys})


def read_rows(node, rows, columns=None, chunk=4096):
    """Read selected rows from dense or CSR HDF5 without loading a whole atlas."""
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) and np.any(np.diff(rows) <= 0):
        raise ValueError("Rows must be sorted and unique")
    shape = tuple(node.attrs["shape"]) if isinstance(node, h5py.Group) else node.shape
    cols = np.arange(shape[1]) if columns is None else np.asarray(columns)
    out = np.empty((len(rows), len(cols)), np.float32)
    if isinstance(node, h5py.Group) and node.attrs.get("encoding-type") != "csr_matrix":
        raise ValueError("Only CSR or dense matrices are supported")
    for start in range(0, shape[0], chunk):
        left, right = np.searchsorted(rows, [start, min(start + chunk, shape[0])])
        if left == right:
            continue
        stop = min(start + chunk, shape[0])
        if isinstance(node, h5py.Group):
            ptr = node["indptr"][start : stop + 1]
            lo, hi = int(ptr[0]), int(ptr[-1])
            block = csr_matrix((node["data"][lo:hi], node["indices"][lo:hi], ptr - lo), shape=(stop - start, shape[1]))
            out[left:right] = block[rows[left:right] - start][:, cols].toarray()
        else:
            out[left:right] = node[start:stop][rows[left:right] - start][:, cols]
    return out


def check_counts(x):
    if not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x, np.round(x), atol=1e-5):
        raise ValueError("Expression must be finite nonnegative integer counts")


def features(x):
    return np.log1p(100 * x / np.maximum(x.sum(1, keepdims=True), 1)).astype(np.float32)


def fixed_neighbors(pred, target, bank, k=15):
    """Absolute atlas placement; unlike within-prediction kNN this detects translation."""
    k = min(k, len(bank))
    nn = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(bank)
    td, ti = nn.kneighbors(target)
    _, pi = nn.kneighbors(pred)
    recall = (pi[:, :, None] == ti[:, None, :]).any(2).mean(1)
    radius = np.maximum(td[:, -1], 1e-6)
    error = np.linalg.norm(pred - target, axis=1) / radius
    return recall, error


def geometry(pred, target, bank, k=15):
    recall, error = fixed_neighbors(pred, target, bank, k)
    denom = np.maximum(((target - target.mean(0)) ** 2).sum(0), 1e-8)
    r2 = 1 - ((pred - target) ** 2).sum(0) / denom
    return {
        "reference_recall": float(recall.mean()),
        "local_error_median": float(np.median(error)),
        "r2_mean": float(r2.mean()),
        "spread_ratio": float(np.var(pred, axis=0).sum() / max(np.var(target, axis=0).sum(), 1e-8)),
    }


def group_split(groups, rng, forced_test=()):
    unique = np.array(sorted(set(groups) - set(forced_test)))
    rng.shuffle(unique)
    ntest = max(1, round((len(unique) + len(forced_test)) * 0.2))
    nval = max(1, round((len(unique) + len(forced_test)) * 0.2))
    test = set(forced_test) | set(unique[: max(0, ntest - len(forced_test))])
    remaining = [x for x in unique if x not in test]
    val = set(remaining[:nval])
    return {g: "test" if g in test else "val" if g in val else "train" for g in set(groups)}


def balanced_cap(frame, group, cap, rng):
    selected = []
    for _, part in frame.groupby(group, sort=True, observed=True):
        selected.extend(rng.choice(part.index.to_numpy(), min(cap, len(part)), replace=False))
    return np.sort(selected)
