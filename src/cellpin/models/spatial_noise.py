"""Spatial-calibrated quantile-map noise for the panel encoder input.

scRNA panel counts are mapped onto the empirical count distribution of the
target spatial data: per gene, depth-normalised rates are transported by a
rank-preserving 1D optimal-transport (quantile) map, then rescaled to a depth
drawn from the spatial cells. Maps are fitted either globally or per
unsupervised group; groups are k-means clusters of the scRNA panel profiles,
and spatial cells join the nearest cluster prototype. No cell-type labels and
no held-out genes are used: only reference counts and spatial panel counts.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans

PER = 1e3  # Depth-normalised rate unit: counts per 1,000 panel molecules.


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float32)


def _rates(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(x.sum(1, keepdims=True), 1) * PER


def _features(x: np.ndarray) -> np.ndarray:
    return np.log1p(_rates(x) / 10).astype(np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def assign(x: np.ndarray, prototypes: np.ndarray, margin: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Nearest cosine prototype; accepted cells agree across two disjoint gene halves and clear the margin."""
    f = _features(x)
    scores = _unit(f) @ _unit(prototypes).T
    order = np.argsort(scores, axis=1)
    label = order[:, -1]
    rows = np.arange(len(f))
    confident = scores[rows, order[:, -1]] - scores[rows, order[:, -2]] >= margin
    halves = [(_unit(f[:, o::2]) @ _unit(prototypes[:, o::2]).T).argmax(1) for o in (0, 1)]
    return label, confident & (halves[0] == label) & (halves[1] == label)


def _sorted_reference(rates: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    take = rng.choice(len(rates), size, replace=len(rates) < size)
    return np.sort(rates[take], axis=0).T.astype(np.float32)  # genes x size


class QuantileNoise:
    """Callable panel augmentation; tensors move lazily to the input device."""

    def __init__(self, source: np.ndarray, target: np.ndarray, depth: np.ndarray,
                 prototypes: np.ndarray | None = None, report: dict | None = None):
        self.tables = dict(source=source, target=target, depth=depth)
        if prototypes is not None:
            self.tables["prototypes"] = _unit(prototypes)
        self.report = report or {}
        self._device = None

    def _on(self, device: torch.device) -> dict[str, torch.Tensor]:
        if self._device != device:
            self._t = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in self.tables.items()}
            self._device = device
        return self._t

    def groups(self, x: torch.Tensor) -> torch.Tensor:
        t = self._on(x.device)
        if "prototypes" not in t:
            return torch.zeros(len(x), dtype=torch.long, device=x.device)
        f = torch.log1p(x / x.sum(1, keepdim=True).clamp_min(1) * PER / 10)
        return (torch.nn.functional.normalize(f, dim=1) @ t["prototypes"].T).argmax(1)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        t = self._on(x.device)
        labels = self.groups(x)
        rates = x / x.sum(1, keepdim=True).clamp_min(1) * PER
        out = torch.empty_like(rates)
        for label in labels.unique():
            rows = torch.nonzero(labels == label)[:, 0]
            values = rates[rows].T.contiguous()
            src, dst = t["source"][label].contiguous(), t["target"][label].contiguous()
            # Ties (mostly zeros) are spread uniformly over their quantile mass.
            left = torch.searchsorted(src, values, right=False)
            right = torch.searchsorted(src, values, right=True)
            u = (left + torch.rand_like(values) * (right - left)) / src.shape[1]
            index = (u * dst.shape[1]).long().clamp(0, dst.shape[1] - 1)
            out[rows] = torch.gather(dst, 1, index).T
        table = t["depth"][labels]
        position = torch.rand(len(x), device=x.device) * (table.shape[1] - 1)
        low = position.floor().long().clamp(max=table.shape[1] - 2)
        weight = position - low
        rows = torch.arange(len(x), device=x.device)
        depth = (1 - weight) * table[rows, low] + weight * table[rows, low + 1]
        y = out * depth[:, None] / PER
        floor = y.floor()
        return floor + (torch.rand_like(y) < y - floor).float()


def fit_quantile_noise(
    source_counts,
    spatial_counts,
    n_clusters: int = 0,
    quantile_cells: int = 1000,
    min_cells: int = 100,
    margin: float = 0.02,
    seed: int = 0,
) -> QuantileNoise:
    """Fit quantile maps from scRNA panel counts to spatial panel counts (same gene order).

    ``n_clusters=0`` fits one global map. Otherwise maps are fitted per k-means
    cluster of the scRNA panel profiles; clusters with fewer than ``min_cells``
    accepted spatial cells fall back to the global map.
    """
    rng = np.random.default_rng(seed)
    sx, px = _dense(source_counts), _dense(spatial_counts)
    if sx.shape[1] != px.shape[1]:
        raise ValueError(f"Gene mismatch: source {sx.shape[1]} vs spatial {px.shape[1]}")
    s_rates, p_rates = _rates(sx), _rates(px)
    grid = np.linspace(0, 1, 101)
    p_depth = px.sum(1)
    source = [_sorted_reference(s_rates, quantile_cells, rng)]
    target = [_sorted_reference(p_rates, quantile_cells, rng)]
    depth = [np.quantile(p_depth, grid)]
    report = dict(n_clusters=n_clusters, spatial_cells=len(px), source_cells=len(sx))
    if not n_clusters:
        return QuantileNoise(np.stack(source), np.stack(target), np.stack(depth).astype(np.float32), report=report)

    f = _features(sx)
    km = KMeans(n_clusters, n_init=4, random_state=seed).fit(_unit(f))
    prototypes = np.stack([f[km.labels_ == k].mean(0) for k in range(n_clusters)])
    s_label, _ = assign(sx, prototypes, margin)  # same rule as at training time
    p_label, accepted = assign(px, prototypes, margin)
    source, target, depth, groups = [], [], [], []
    for k in range(n_clusters):
        s_ids = np.flatnonzero(s_label == k)
        p_ids = np.flatnonzero((p_label == k) & accepted)
        supported = len(s_ids) >= min_cells and len(p_ids) >= min_cells
        if supported:
            source.append(_sorted_reference(s_rates[s_ids], quantile_cells, rng))
            target.append(_sorted_reference(p_rates[p_ids], quantile_cells, rng))
            depth.append(np.quantile(p_depth[p_ids], grid))
        else:
            source.append(_sorted_reference(s_rates, quantile_cells, rng))
            target.append(_sorted_reference(p_rates, quantile_cells, rng))
            depth.append(np.quantile(p_depth, grid))
        groups.append(dict(cluster=k, source_cells=int(len(s_ids)), spatial_accepted=int(len(p_ids)),
                           spatial_assigned=int((p_label == k).sum()), own_map=bool(supported)))
    report.update(groups=groups, spatial_accepted_fraction=float(accepted.mean()))
    return QuantileNoise(np.stack(source), np.stack(target), np.stack(depth).astype(np.float32),
                         prototypes=prototypes, report=report)
