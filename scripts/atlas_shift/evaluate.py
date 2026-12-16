"""Evaluate frozen checkpoints against atlas coordinates and unused spatial genes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.neighbors import NearestNeighbors

from augment import Augmenter
from common import dump, fixed_neighbors, geometry, load
from train import make_net, predict


def gene_scores(observed, expected, depth):
    results = []
    covariates = np.column_stack([np.ones(len(depth)), rankdata(depth)])
    for g in range(observed.shape[1]):
        a, b = rankdata(observed[:, g]), rankdata(expected[:, g])
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            results.append((g, np.nan, np.nan))
            continue
        raw = np.corrcoef(a, b)[0, 1]
        ar = a - covariates @ np.linalg.lstsq(covariates, a, rcond=None)[0]
        br = b - covariates @ np.linalg.lstsq(covariates, b, rcond=None)[0]
        partial = np.corrcoef(ar, br)[0, 1] if min(np.std(ar), np.std(br)) > 1e-8 else np.nan
        results.append((g, raw, partial))
    return results


def evaluate(config, data, calibration, run, device="cuda"):
    data, run = Path(data), Path(run)
    sx, sz = np.load(data / "source_x.npy", mmap_mode="r"), np.load(data / "source_z.npy", mmap_mode="r")
    px = np.load(data / "spatial_x.npy", mmap_mode="r")
    sh, ph = np.load(data / "source_heldout.npy", mmap_mode="r"), np.load(data / "spatial_heldout.npy", mmap_mode="r")
    so, po = pd.read_csv(data / "source_obs.csv"), pd.read_csv(data / "spatial_obs.csv")
    bi = np.load(run / "reference_indices.npy")
    bank = sz[bi]
    nn = NearestNeighbors(n_neighbors=config["knn_k"], n_jobs=1).fit(bank)
    source_truth = np.log1p(100 * sh[bi] / np.maximum(sx[bi].sum(1, keepdims=True), 1))
    # Radius threshold is descriptive, not a calibrated novel-state detector.
    dd = nn.kneighbors(bank, n_neighbors=config["knn_k"] + 1)[0][:, -1]
    support_threshold = np.quantile(dd, 0.95)
    rng = np.random.default_rng(config["split_seed"])
    source_idx, spatial_idx = {}, {}
    for role in ["val", "test"]:
        ids = np.flatnonzero(so.split == role)
        source_idx[role] = np.sort(rng.choice(ids, min(len(ids), config["evaluation_cells"]), replace=False))
        ids = np.flatnonzero(po.split == role)
        spatial_idx[role] = np.sort(rng.choice(ids, min(len(ids), config["evaluation_cells"]), replace=False))
    records, groups, gene_records, cell_records = [], [], [], []
    for which in ["best", "last"]:
        checkpoint = torch.load(run / f"{which}.pt", map_location="cpu", weights_only=False)
        net = make_net(config, checkpoint["n_panel"], checkpoint["emb_dim"]).to(device)
        net.load_state_dict(checkpoint["state_dict"])
        base = {"arm": checkpoint["arm"], "seed": checkpoint["seed"], "checkpoint": which, "epoch": checkpoint["epoch"]}
        for role, ids in source_idx.items():
            clean = np.asarray(sx[ids])
            for stress in ["clean", "A1", "A5"]:
                values = clean
                if stress != "clean":
                    torch.manual_seed(config["split_seed"])
                    aug = Augmenter(stress, load(calibration))
                    values = aug(torch.tensor(clean), 1).numpy()
                pred = predict(net, values, device)
                met = geometry(pred, sz[ids], bank, config["knn_k"])
                recall, error = fixed_neighbors(pred, sz[ids], bank, config["knn_k"])
                records.append({**base, "domain": "source", "split": role, "stress": stress, **met, "n": len(ids)})
                for key in ["donor_id", "label", "fine_label", "study"]:
                    column = so.iloc[ids][key].to_numpy()
                    for group in sorted(set(column)):
                        mask = column == group
                        groups.append(
                            {
                                **base,
                                "split": role,
                                "stress": stress,
                                "group_key": key,
                                "group": group,
                                "n": int(mask.sum()),
                                "reference_recall": float(recall[mask].mean()),
                                "local_error_median": float(np.median(error[mask])),
                            }
                        )
                # Quartiles are fixed per source split, identical in every arm.
                bins = pd.qcut(clean.sum(1), 4, labels=False, duplicates="drop")
                for q in np.unique(bins):
                    mask = bins == q
                    groups.append(
                        {
                            **base,
                            "split": role,
                            "stress": stress,
                            "group_key": "depth_quartile",
                            "group": str(q),
                            "n": int(mask.sum()),
                            "reference_recall": float(recall[mask].mean()),
                            "local_error_median": float(np.median(error[mask])),
                        }
                    )
                if which == "best" and stress == "clean":
                    np.savez(run / f"source_{role}_predictions.npz", index=ids, pred=pred, target=sz[ids])
        for role, ids in spatial_idx.items():
            pred = predict(net, px[ids], device)
            distances, neighbors = nn.kneighbors(pred)
            expected = source_truth[neighbors].mean(1)
            depth = px[ids].sum(1)
            observed = np.log1p(100 * ph[ids] / np.maximum(depth[:, None], 1))
            scores = gene_scores(observed, expected, depth)
            names = load(data / "genes.json")["heldout"]
            for g, rho, partial in scores:
                gene_records.append(
                    {**base, "split": role, "gene": names[g], "spearman": rho, "depth_adjusted_spearman": partial}
                )
            records.append(
                {
                    **base,
                    "domain": "spatial",
                    "split": role,
                    "stress": "real",
                    "n": len(ids),
                    "heldout_gene_spearman": float(np.nanmedian([s[1] for s in scores])),
                    "heldout_gene_partial_spearman": float(np.nanmedian([s[2] for s in scores])),
                    "atlas_distance_median": float(np.median(distances[:, 0])),
                    "outside_reference_support_fraction": float((distances[:, 0] > support_threshold).mean()),
                    "depth_distance_spearman": float(spearmanr(depth, distances[:, 0]).statistic),
                }
            )
            for tile in sorted(po.iloc[ids].tile.unique()):
                m = po.iloc[ids].tile.to_numpy() == tile
                if m.sum() < 30:
                    continue
                tile_scores = gene_scores(observed[m], expected[m], depth[m])
                groups.append(
                    {
                        **base,
                        "split": role,
                        "stress": "real",
                        "group_key": "spatial_tile",
                        "group": tile,
                        "n": int(m.sum()),
                        "heldout_gene_partial_spearman": float(np.nanmedian([s[2] for s in tile_scores])),
                    }
                )
            if which == "best":
                np.savez(run / f"spatial_{role}_predictions.npz", index=ids, pred=pred)
                for j, idx in enumerate(ids):
                    cell_records.append(
                        {
                            **base,
                            "index": int(idx),
                            "split": role,
                            "tile": po.iloc[idx].tile,
                            "atlas_distance": float(distances[j, 0]),
                            "depth": float(depth[j]),
                        }
                    )
    pd.DataFrame(records).to_csv(run / "evaluation.csv", index=False)
    pd.DataFrame(groups).to_csv(run / "group_metrics.csv", index=False)
    pd.DataFrame(gene_records).to_csv(run / "heldout_gene_metrics.csv", index=False)
    pd.DataFrame(cell_records).to_csv(run / "spatial_cell_metrics.csv", index=False)
    dump(
        run / "evaluation_status.json",
        {"status": "complete", "no_spatial_ground_truth_claimed": True, "support_threshold": float(support_threshold)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["config", "data", "calibration", "run"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(load(a.config), a.data, a.calibration, a.run, a.device)
