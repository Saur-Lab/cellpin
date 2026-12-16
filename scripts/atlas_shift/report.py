"""Aggregate completed arms, paired uncertainty, and fixed-reference figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import dump, load


def report(config, root):
    root = Path(root)
    out = root / "report"
    out.mkdir(exist_ok=True)
    runs = [root / "runs" / f"{arm}_seed{seed}" for arm in config["arms"] for seed in config["seeds"]]
    for run in runs:
        if load(run / "evaluation_status.json")["status"] != "complete":
            raise RuntimeError(f"Incomplete run {run}")
    metrics = pd.concat([pd.read_csv(r / "evaluation.csv") for r in runs], ignore_index=True)
    groups = pd.concat([pd.read_csv(r / "group_metrics.csv") for r in runs], ignore_index=True)
    metrics.to_csv(out / "all_metrics.csv", index=False)
    groups.to_csv(out / "all_group_metrics.csv", index=False)
    keys = ["arm", "checkpoint", "domain", "split", "stress"]
    numeric = [c for c in metrics.select_dtypes("number").columns if c not in ["seed", "epoch", "n"]]
    summary = metrics.groupby(keys)[numeric].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    # Seed-averaged donor/tile pairing, with intervals over observational groups.
    # Spatial tiles are NOT patients: intervals describe within-slide uncertainty.
    intervals = []
    rng = np.random.default_rng(config["split_seed"])
    for key, metric in [("donor_id", "reference_recall"), ("spatial_tile", "heldout_gene_partial_spearman")]:
        g = groups[
            (groups.group_key == key)
            & (groups.split == "test")
            & (groups.checkpoint == "best")
            & (groups.stress == ("clean" if key == "donor_id" else "real"))
        ]
        table = g.groupby(["arm", "group"])[metric].mean().unstack("arm")
        for arm in config["arms"][1:]:
            delta = (table[arm] - table["A0"]).dropna().to_numpy()
            if not len(delta):
                continue
            boot = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(2000)])
            intervals.append(
                {
                    "arm": arm,
                    "baseline": "A0",
                    "unit": key,
                    "metric": metric,
                    "groups": len(delta),
                    "mean_difference": float(delta.mean()),
                    "ci_low": float(np.quantile(boot, 0.025)),
                    "ci_high": float(np.quantile(boot, 0.975)),
                }
            )
    pd.DataFrame(intervals).to_csv(out / "paired_intervals.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for arm in config["arms"]:
        curves = [pd.read_csv(root / "runs" / f"{arm}_seed{seed}" / "learning_curve.csv") for seed in config["seeds"]]
        for ax, metric in zip(axes, ["reference_recall", "r2_mean"]):
            values = np.array([c[metric] for c in curves])
            ax.plot(np.arange(values.shape[1]), values.mean(0), label=arm)
            ax.fill_between(
                np.arange(values.shape[1]), values.mean(0) - values.std(0), values.mean(0) + values.std(0), alpha=0.12
            )
            ax.set(xlabel="Epoch", ylabel=metric)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "source_learning_curves.png", dpi=180)
    plt.close(fig)
    empirical = pd.read_csv(root / "calibration" / "gene_factors.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(np.log2(empirical.factor), bins=30)
    ax.axvline(0, color="black", linestyle="--")
    ax.set(xlabel="Estimated log2 gene detection factor", ylabel="Input genes")
    fig.tight_layout()
    fig.savefig(out / "gene_detection_factors.png", dpi=180)
    plt.close(fig)
    # One reference-only projection shared by every arm; never refit on queries.
    import umap

    data = root / "data"
    bank_ids = np.load(runs[0] / "reference_indices.npy")
    z = np.load(data / "source_z.npy", mmap_mode="r")[bank_ids]
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=config["split_seed"], n_jobs=1).fit(z)
    np.save(out / "reference_umap.npy", reducer.embedding_)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, arm in zip(axes.flat, config["arms"]):
        p = np.load(root / "runs" / f"{arm}_seed{config['seeds'][0]}" / "spatial_test_predictions.npz")
        coords = reducer.transform(p["pred"])
        ax.scatter(reducer.embedding_[:, 0], reducer.embedding_[:, 1], s=1, c="lightgray", rasterized=True)
        ax.scatter(coords[:, 0], coords[:, 1], s=1, c="#16848c", alpha=0.25, rasterized=True)
        ax.set_title(arm)
        ax.set_xticks([])
        ax.set_yticks([])
        np.save(out / f"{arm}_spatial_test_umap.npy", coords)
    fig.suptitle("Held-out spatial regions against the frozen atlas; overlap is not ground truth")
    fig.tight_layout()
    fig.savefig(out / "spatial_atlas_projection.png", dpi=180)
    plt.close(fig)
    selected = (
        metrics[(metrics.checkpoint == "best") & (metrics.domain == "spatial") & (metrics.split == "val")]
        .groupby("arm")
        .heldout_gene_partial_spearman.mean()
        .sort_values(ascending=False)
    )
    # Ranking is explicitly on validation, with test outcomes reported separately.
    text = [
        "# Lung cancer atlas augmentation study results",
        "",
        "All six arms and three seeds completed. The atlas embedding was frozen; no spatial fine-tuning was performed.",
        "",
        "The empirical calibration uses provisional RNA-based strata and is not a pure assay-effect estimate. The spatial sample is a single tissue; tile intervals do not establish patient generalization.",
        "",
        "Validation ranking by held-out gene partial Spearman correlation (best source checkpoint):",
        "",
        "| Arm | Mean correlation |",
        "|---|---:|",
    ]
    text += [f"| {arm} | {value:.4f} |" for arm, value in selected.items()]
    text += [
        "",
        "Complete metrics are in `summary.csv` and `all_metrics.csv`; group results and paired uncertainty are in `all_group_metrics.csv` and `paired_intervals.csv`.",
        "",
        "Interpret source fidelity, robustness, held-out gene consistency, and contraction jointly. Do not declare success from smaller atlas distances or UMAP overlap alone.",
        "",
        "![Source learning curves](source_learning_curves.png)",
        "",
        "![Detection effects](gene_detection_factors.png)",
        "",
        "![Spatial placement](spatial_atlas_projection.png)",
        "",
    ]
    (out / "report.md").write_text("\n".join(text))
    dump(out / "status.json", {"status": "complete", "runs": len(runs), "validation_ranking": selected.to_dict()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--root", required=True)
    a = p.parse_args()
    report(load(a.config), a.root)
