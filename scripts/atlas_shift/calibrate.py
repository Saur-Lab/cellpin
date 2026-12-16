"""Estimate modality shifts on development regions without using held-out genes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from augment import Augmenter
from common import dump, features, load


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def annotate(x, prototypes, margin):
    """Agreement between two disjoint gene subsets; labels remain provisional."""
    x = features(x)
    scores = normalize(x) @ normalize(prototypes).T
    order = np.argsort(scores, axis=1)
    label = order[:, -1]
    confidence = scores[np.arange(len(x)), order[:, -1]] - scores[np.arange(len(x)), order[:, -2]]
    half = []
    for offset in [0, 1]:
        half.append((normalize(x[:, offset::2]) @ normalize(prototypes[:, offset::2]).T).argmax(1))
    accepted = (half[0] == half[1]) & (half[0] == label) & (confidence >= margin)
    return label, accepted, confidence


def sample_by_type(x, labels, allowed, rng, n=150):
    indices = []
    for label in allowed:
        ids = np.flatnonzero(labels == label)
        if len(ids):
            indices.extend(rng.choice(ids, min(n, len(ids)), replace=False))
    return x[indices]


def fit_calibration(data, config, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["split_seed"])
    sx = np.load(data / "source_x.npy", mmap_mode="r")
    px = np.load(data / "spatial_x.npy", mmap_mode="r")
    xy = np.load(data / "spatial_xy.npy", mmap_mode="r")
    so, po = pd.read_csv(data / "source_obs.csv"), pd.read_csv(data / "spatial_obs.csv")
    st = np.flatnonzero(so.split == "train")
    labels = sorted(so.iloc[st].label.unique())
    means, profiles, depths = [], [], []
    for label in labels:
        sub = so.iloc[st][so.iloc[st].label == label]
        dm, dp, dd = [], [], []
        for _, part in sub.groupby("donor_id", sort=True):
            x = np.asarray(sx[part.index])
            if len(x) < 10:
                continue
            dm.append(features(x).mean(0))
            dp.append((x / np.maximum(x.sum(1, keepdims=True), 1)).mean(0))
            dd.append(np.median(x.sum(1)))
        if not dm:
            raise ValueError(f"No donor-supported prototype for {label}")
        means.append(np.mean(dm, axis=0))
        profiles.append(np.mean(dp, axis=0))
        depths.append(np.median(dd))
    prototypes, profiles, depths = np.array(means), np.array(profiles), np.array(depths)
    params = {
        "labels": labels,
        "prototypes": prototypes.tolist(),
        "profiles": profiles.tolist(),
        "source_depths": depths.tolist(),
    }
    assignments = []
    rows = []
    calibration_records = []
    depth_samples, factor_samples, supported = [], [], set()
    for role in ["train", "val"]:
        ids = np.flatnonzero(po.split == role)
        pred, accepted, margin = annotate(np.asarray(px[ids]), prototypes, config["annotation_margin"])
        for j, i in enumerate(ids):
            assignments.append(
                {
                    "index": int(i),
                    "split": role,
                    "tile": po.iloc[i].tile,
                    "label": labels[pred[j]],
                    "accepted": bool(accepted[j]),
                    "margin": float(margin[j]),
                }
            )
        for tile in sorted(po.iloc[ids].tile.unique()):
            for li, label in enumerate(labels):
                idx = ids[accepted & (pred == li) & (po.iloc[ids].tile.to_numpy() == tile)]
                if len(idx) < config["min_stratum_cells"]:
                    continue
                x = np.asarray(px[idx])
                raw_depth = np.median(x.sum(1)) / max(depths[li], 1)
                proportions = (x / x.sum(1, keepdims=True)).mean(0)
                ratio = np.log((proportions + 1e-5) / (profiles[li] + 1e-5))
                ratio -= np.mean(ratio)
                eligible = label not in config["calibration_exclude"]
                rows.append(
                    {
                        "split": role,
                        "tile": tile,
                        "label": label,
                        "n": len(idx),
                        "depth_ratio": float(raw_depth),
                        "detected_median": float(np.median((x > 0).sum(1))),
                        "fit_eligible": eligible,
                    }
                )
                if role == "train" and eligible:
                    depth_samples.append(raw_depth)
                    factor_samples.append(ratio)
                    supported.add(label)
                    calibration_records.append((idx, li))
    if len(supported) < config["min_calibration_strata"]:
        raise ValueError(
            f"Calibration gate failed: only {len(supported)} supported non-epithelial strata; no GPU arms will run"
        )
    gene_raw = np.exp(np.median(factor_samples, axis=0))
    gene = np.clip(gene_raw, *config["gene_factor_bounds"])
    depth = np.clip(depth_samples, *config["depth_factor_bounds"])
    # Fit a bounded local-mixture proxy; biological local coexpression can also
    # explain this residual, so these are not identified contamination fractions.
    corrected = profiles * gene[None, :]
    corrected /= corrected.sum(1, keepdims=True)
    contamination, neighbor_profiles = [], []
    for tile in sorted(po.loc[po.split == "train", "tile"].unique()):
        ids = np.flatnonzero((po.split == "train") & (po.tile == tile))
        if len(ids) < 20:
            continue
        x = np.asarray(px[ids])
        pred, accepted, _ = annotate(x, prototypes, config["annotation_margin"])
        nn = NearestNeighbors(n_neighbors=11, n_jobs=1).fit(xy[ids])
        neighbors = nn.kneighbors(xy[ids], return_distance=False)[:, 1:]
        local = corrected[pred[neighbors]].mean(1)
        own = corrected[pred]
        delta = local - own
        y = x / x.sum(1, keepdims=True)
        rho = ((y - own) * delta).sum(1) / np.maximum((delta**2).sum(1), 1e-6)
        valid = (
            accepted
            & np.array([labels[i] not in config["calibration_exclude"] for i in pred])
            & ((delta**2).sum(1) > 1e-4)
        )
        if valid.sum() >= 20:
            contamination.extend(np.clip(rho[valid], 0, config["contamination_max"]).tolist())
            take = rng.choice(np.flatnonzero(valid), min(100, int(valid.sum())), replace=False)
            neighbor_profiles.extend(local[take].tolist())
    if not contamination:
        raise ValueError("No supported local-mixture profiles; A5 must not silently duplicate A4")
    params.update(
        depth_samples=depth.tolist(),
        gene_factors=gene.tolist(),
        contamination_samples=np.quantile(contamination, np.linspace(0, 1, 101)).tolist(),
        profiles=neighbor_profiles,
        source_profiles=profiles.tolist(),
        contamination_interpretation="bounded local-mixture proxy, not identified technical contamination",
        supported_strata=sorted(supported),
        gene_clipped_fraction=float(np.mean(gene != gene_raw)),
        depth_clipped_fraction=float(np.mean(depth != depth_samples)),
    )
    dump(out / "calibration.json", params)
    pd.DataFrame(rows).to_csv(out / "stratum_shift.csv", index=False)
    assn = pd.DataFrame(assignments)
    assn.to_csv(out / "provisional_assignments.csv", index=False)
    gene_names = load(data / "genes.json")["input"]
    pd.DataFrame(
        {
            "gene": gene_names,
            "raw_factor": gene_raw,
            "factor": gene,
            "log_factor_iqr": np.subtract(*np.percentile(factor_samples, [75, 25], axis=0)),
        }
    ).to_csv(out / "gene_factors.csv", index=False)
    # Empirical distribution summaries, including zeros and variance, by coarse
    # population. They explicitly do not claim paired individual cells.
    summaries = []
    for domain, x, obs in [("source", sx, so), ("spatial", px, po)]:
        for role in ["train", "val"]:
            if domain == "source":
                groups = [(label, np.flatnonzero((obs.split == role) & (obs.label == label))) for label in labels]
            else:
                a = assn[(assn.split == role) & assn.accepted]
                groups = [(label, a[a.label == label]["index"].to_numpy(int)) for label in labels]
            for label, idx in groups:
                if len(idx) < 20:
                    continue
                values = np.asarray(x[idx])
                for gi, name in enumerate(gene_names):
                    v = values[:, gi]
                    summaries.append(
                        {
                            "domain": domain,
                            "split": role,
                            "label": label,
                            "gene": name,
                            "n": len(idx),
                            "mean": float(v.mean()),
                            "variance": float(v.var()),
                            "detection": float((v > 0).mean()),
                        }
                    )
    pd.DataFrame(summaries).to_csv(out / "gene_distribution_summary.csv", index=False)
    diagnostics = []
    for arm in config["arms"]:
        rng = np.random.default_rng(config["split_seed"])
        torch.manual_seed(config["split_seed"])
        aug = Augmenter(arm, params)
        datasets = []
        for role in ["train", "val"]:
            si = np.flatnonzero(so.split == role)
            a = assn[(assn.split == role) & assn.accepted & assn.label.isin(supported)]
            # Exactly balance population contributions and modality sample sizes.
            source_parts, spatial_parts = [], []
            for label in sorted(supported):
                sid = si[so.iloc[si].label.to_numpy() == label]
                pid = a.loc[a.label == label, "index"].to_numpy(int)
                n = min(150, len(sid), len(pid))
                if n < 10:
                    continue
                source_parts.append(sx[rng.choice(sid, n, replace=False)])
                spatial_parts.append(px[rng.choice(pid, n, replace=False)])
            source_vals, spatial_vals = np.concatenate(source_parts), np.concatenate(spatial_parts)
            synthetic = aug(torch.tensor(source_vals), 1).numpy()
            f = lambda z: np.column_stack([features(z), np.log1p(z.sum(1)), (z > 0).mean(1)])
            datasets.append(
                (
                    np.concatenate([f(synthetic), f(spatial_vals)]),
                    np.r_[np.zeros(len(synthetic)), np.ones(len(spatial_vals))],
                )
            )
            diagnostics.append(
                {
                    "arm": arm,
                    "split": role,
                    "log_depth_wasserstein": float(
                        wasserstein_distance(np.log1p(synthetic.sum(1)), np.log1p(spatial_vals.sum(1)))
                    ),
                    "detection_mae": float(np.abs((synthetic > 0).mean(0) - (spatial_vals > 0).mean(0)).mean()),
                    "mean_logexpression_mae": float(
                        np.abs(features(synthetic).mean(0) - features(spatial_vals).mean(0)).mean()
                    ),
                }
            )
        scaler = StandardScaler().fit(datasets[0][0])
        clf = LogisticRegression(max_iter=500, C=0.1, random_state=config["split_seed"]).fit(
            scaler.transform(datasets[0][0]), datasets[0][1]
        )
        auc = roc_auc_score(datasets[1][1], clf.predict_proba(scaler.transform(datasets[1][0]))[:, 1])
        diagnostics[-1]["domain_auc"] = float(auc)
    pd.DataFrame(diagnostics).to_csv(out / "simulation_diagnostics.csv", index=False)
    # Scalar QC associations are descriptions, not evidence that biology is noise.
    idx = assn["index"].to_numpy(int)
    associations = {}
    for key in ["cell_area", "nucleus_area", "control_probe_counts"]:
        if key in po:
            r = spearmanr(po.iloc[idx][key], np.asarray(px[idx]).sum(1)).statistic
            associations[key + "_vs_depth_spearman"] = float(r) if np.isfinite(r) else None
    dump(
        out / "status.json",
        {
            "status": "complete",
            "supported_strata": sorted(supported),
            "accepted_fraction": float(assn.accepted.mean()),
            "qc_associations": associations,
            "no_test_regions_or_heldout_genes_used": True,
        },
    )
    print(load(out / "status.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fit_calibration(a.data, load(a.config), a.out)
