"""Paired count corruption and fixed-bank scoring for atlas follow-ups."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import torch

from augment import Augmenter


def conditions(draws=5):
    yield {"stress": "clean", "level": 0., "draw": 0}
    grids = {
        "thinning": [.75, .5, .25, .1, .05],
        "mask_shared": [.1, .25, .5], "mask_cell": [.1, .25, .5],
        "sensitivity": [.25, .5, 1.],
        "foreign_same": [.05, .1, .2, .3], "foreign_other": [.05, .1, .2, .3],
        "combined_mask": [.5], "combined_foreign": [.25],
        "legacy_A1": [1.], "matched_A5": [1.],
    }
    for stress, levels in grids.items():
        for level in levels:
            for draw in range(draws):
                yield {"stress": stress, "level": level, "draw": draw}


def condition_seed(split, condition, base=20261003):
    key = f"{base}:{split}:{condition['stress']}:{condition['level']}:{condition['draw']}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def corrupt(x, labels, training_x, training_labels, condition, split, calibration=None, base=20261003):
    """Never filter recipients or read validation/test contaminant profiles."""
    kind, level = condition["stress"], condition["level"]
    rng = np.random.default_rng(condition_seed(split, condition, base))
    if kind == "clean":
        return x.copy()
    if kind in ("legacy_A1", "matched_A5"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(condition_seed(split, condition, base))
            return Augmenter("A1" if kind == "legacy_A1" else "A5", calibration)(torch.tensor(x), 1.).numpy()
    if kind == "thinning":
        return rng.binomial(x.astype(np.int64), level).astype(np.float32)
    if kind in ("mask_shared", "mask_cell", "combined_mask"):
        y = rng.binomial(x.astype(np.int64), .5).astype(np.float32) if kind == "combined_mask" else x.copy()
        fraction = .1 if kind == "combined_mask" else level
        # Exact fraction rounded to the nearest gene, rather than variable mask size.
        k = round(x.shape[1]*fraction)
        if kind == "mask_cell":
            mask = np.argpartition(rng.random(x.shape), k-1, axis=1)[:, :k] if k else np.empty((len(x), 0), int)
            y[np.arange(len(x))[:, None], mask] = 0
        else:
            y[:, rng.choice(x.shape[1], k, replace=False)] = 0
        return y
    if kind == "sensitivity":
        factor = rng.lognormal(-.5*level**2, level, (1, x.shape[1]))
        return (rng.binomial(x.astype(np.int64), np.minimum(factor, 1)) + rng.poisson(x*np.maximum(factor-1, 0))).astype(np.float32)
    if kind in ("foreign_same", "foreign_other", "combined_foreign"):
        y = rng.binomial(x.astype(np.int64), .25).astype(np.float32) if kind == "combined_foreign" else x.copy()
        fraction = .1 if kind == "combined_foreign" else level
        profiles = np.empty_like(x)
        for label in np.unique(labels):
            mask = labels == label
            pool = np.flatnonzero((training_labels == label) if kind == "foreign_same" else (training_labels != label))
            if not len(pool):
                raise ValueError(f"No training contaminant pool for {kind}/{label}")
            profiles[mask] = training_x[rng.choice(pool, mask.sum(), replace=True)]
        profiles /= np.maximum(profiles.sum(1, keepdims=True), 1)
        return y + rng.poisson(y.sum(1, keepdims=True)*fraction/(1-fraction)*profiles).astype(np.float32)
    raise ValueError(kind)


class BankScorer:
    """Cache true neighbors; use original unscaled 10D distances on the GPU."""

    def __init__(self, bank, target, bank_labels, labels, bank_fine, fine, device="cuda", k=15):
        self.device, self.k = device, min(k, len(bank))
        self.bank = torch.as_tensor(np.asarray(bank), dtype=torch.float32, device=device)
        self.target = np.asarray(target)
        self.bank_labels, self.labels = np.asarray(bank_labels), np.asarray(labels)
        self.bank_fine, self.fine = np.asarray(bank_fine), np.asarray(fine)
        distance, self.truth = self.neighbors(self.target)
        self.radius = np.maximum(distance[:, -1], 1e-6)

    @torch.no_grad()
    def neighbors(self, pred):
        ds, ns = [], []
        for start in range(0, len(pred), 512):
            q = torch.as_tensor(np.asarray(pred[start:start+512]), dtype=torch.float32, device=self.device)
            # Direct subtraction avoids cancellation near coincident coordinates
            # and TF32-dependent matrix-product distances.
            dist = torch.cdist(q, self.bank, compute_mode="donot_use_mm_for_euclid_dist")
            values, indices = dist.topk(self.k, largest=False, sorted=True)
            ds.append(values.cpu().numpy()); ns.append(indices.cpu().numpy())
        return np.concatenate(ds), np.concatenate(ns)

    def score(self, pred, clean=None):
        finite = np.isfinite(pred).all(1)
        safe = np.where(finite[:, None], pred, 0)
        distance, neighbors = self.neighbors(safe)
        recall = (neighbors[:, :, None] == self.truth[:, None, :]).any(2).mean(1)
        error = np.linalg.norm(safe-self.target, axis=1)/self.radius
        drift = np.linalg.norm(safe-(pred if clean is None else clean), axis=1)/self.radius
        coarse = (self.bank_labels[neighbors] == self.labels[:, None]).mean(1)
        fine = (self.bank_fine[neighbors] == self.fine[:, None]).mean(1)
        recall[~finite], error[~finite], drift[~finite] = 0, np.inf, np.inf
        coarse[~finite], fine[~finite] = 0, 0
        return {"reference_recall": recall, "local_error": error, "local_drift": drift,
                "coarse_agreement": coarse, "fine_agreement": fine, "failed": ~finite,
                "atlas_distance": distance[:, 0]}


def donor_mean(values, donors):
    return float(pd.Series(values).groupby(np.asarray(donors)).mean().mean())


def summarize(cells, pred, target, donors):
    finite = np.isfinite(pred).all(1)
    return {
        "reference_recall": donor_mean(cells["reference_recall"], donors),
        "coarse_agreement": donor_mean(cells["coarse_agreement"], donors),
        "fine_agreement": donor_mean(cells["fine_agreement"], donors),
        "local_error_median": float(np.median(cells["local_error"])),
        "local_error_p90": float(np.quantile(cells["local_error"], .9)),
        "local_drift_median": float(np.median(cells["local_drift"])),
        "local_drift_p90": float(np.quantile(cells["local_drift"], .9)),
        "failure_fraction": float((~finite).mean()),
        "r2_mean": float(np.mean(1-((pred-target)**2).sum(0)/np.maximum(((target-target.mean(0))**2).sum(0), 1e-8))) if finite.all() else float("nan"),
        "spread_ratio": float(np.var(pred, axis=0).sum()/max(np.var(target, axis=0).sum(), 1e-8)) if finite.all() else float("nan"),
        "n": len(pred), "donors": len(set(donors)),
    }
