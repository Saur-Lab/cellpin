"""Compare measured marker expression in fixed and jointly fitted A2 UMAPs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
import umap


def main(root):
    root = Path(root)
    out = root / "report" / "A2_marker_comparison"
    out.mkdir(exist_ok=True)
    data, run = root / "data", root / "runs" / "A2_seed11"
    genes = json.loads((data / "genes.json").read_text())
    config = json.loads((root / "snapshot" / "config.json").read_text())
    bank = np.load(run / "reference_indices.npy")
    prediction = np.load(run / "spatial_test_predictions.npz")
    ids, pred = prediction["index"], prediction["pred"]
    sz = np.load(data / "source_z.npy", mmap_mode="r")[bank]
    sx = np.load(data / "source_x.npy", mmap_mode="r")[bank]
    px = np.load(data / "spatial_x.npy", mmap_mode="r")[ids]
    sh = np.load(data / "source_heldout.npy", mmap_mode="r")[bank]
    ph = np.load(data / "spatial_heldout.npy", mmap_mode="r")[ids]
    fixed = (np.load(root / "report" / "reference_umap.npy"),
             np.load(root / "report" / "A2_spatial_test_umap.npy"))
    assert fixed[0].shape == (len(bank), 2) and fixed[1].shape == (len(ids), 2)
    assert np.array_equal(bank, np.load(root / "runs" / "A0_seed11" / "reference_indices.npy"))
    combined = np.concatenate([sz, pred])
    print(f"Fitting joint UMAP: {len(bank)} atlas + {len(ids)} spatial cells", flush=True)
    joint_path = out / "joint_coordinates.npz"
    if joint_path.exists():
        saved = np.load(joint_path)
        assert np.array_equal(saved["reference_indices"], bank)
        assert np.array_equal(saved["spatial_indices"], ids)
        joint = (saved["atlas"], saved["spatial"])
    else:
        xy = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=config["split_seed"],
                       n_jobs=1).fit_transform(combined)
        joint = (xy[:len(bank)], xy[len(bank):])
        np.savez(joint_path, atlas=joint[0], spatial=joint[1],
                 reference_indices=bank, spatial_indices=ids)
    print("Drawing marker comparisons", flush=True)
    layouts = [fixed, joint]
    limits = []
    for pair in layouts:
        xy = np.concatenate(pair)
        pad = np.ptp(xy, axis=0) * 0.04
        limits.append((xy.min(0) - pad, xy.max(0) + pad))

    def style(ax, layout):
        lo, hi = limits[layout]
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="box")
        for spine in ax.spines.values():
            spine.set_visible(False)

    marker_sets = {"input": ["CD3E", "MS4A1", "EPCAM", "PECAM1"],
                   "heldout": ["CD3D", "PDGFRA", "VSIG4", "KIT"]}
    nn = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(sz).kneighbors(pred, return_distance=False)
    rows = []
    for kind, names in marker_sets.items():
        fig, axes = plt.subplots(len(names), 4, figsize=(16, 14), layout="constrained")
        for i, gene in enumerate(names):
            g = genes[kind].index(gene)
            raw = (sx[:, g], px[:, g]) if kind == "input" else (sh[:, g], ph[:, g])
            values = [np.log1p(100 * v / np.maximum(depth, 1))
                      for v, depth in zip(raw, [sx.sum(1), px.sum(1)])]
            vmax = max(np.quantile(v[v > 0], .99) if np.any(v > 0) else 0 for v in values)
            norm = Normalize(0, max(vmax, .01))
            for method, coords in enumerate(layouts):
                for modality, (xy, v) in enumerate(zip(coords, values)):
                    ax = axes[i, method * 2 + modality]
                    ax.scatter(*xy.T, s=1.5, c="#e2e5e8", linewidths=0, rasterized=True)
                    order = np.flatnonzero(v > 0)
                    order = order[np.argsort(v[order])]
                    artist = ax.scatter(*xy[order].T, c=v[order], s=3, cmap="magma",
                                        norm=norm, linewidths=0, rasterized=True)
                    style(ax, method)
                    ax.text(.02, .98, f"{gene} | detected {100 * np.mean(v > 0):.1f}%",
                            transform=ax.transAxes, va="top", fontsize=10)
                    if i == 0:
                        ax.set_title(f"{'Atlas-fitted' if method == 0 else 'Jointly fitted'} UMAP\n"
                                     f"{'Atlas measured RNA' if modality == 0 else 'Spatial measured RNA'}",
                                     fontsize=12)
            cb = fig.colorbar(artist, ax=axes[i, :], shrink=.7, pad=.01)
            cb.set_label("log1p(count / input-panel total × 100)", fontsize=9)
            expected = values[0][nn].mean(1)
            rows.append({"gene": gene, "gene_role": kind,
                         "atlas_detection_fraction": float(np.mean(raw[0] > 0)),
                         "spatial_detection_fraction": float(np.mean(raw[1] > 0)),
                         "observed_vs_15_atlas_neighbors_spearman_10d": float(spearmanr(values[1], expected).statistic)})
        title_role = "Input genes (used by mapping)" if kind == "input" else "Held-out genes (never used by mapping or calibration)"
        fig.suptitle(f"A2 / binomial thinning — {title_role}\n"
                     "Seed 11, source-selected checkpoint; 12,000 atlas reference and 8,987 spatial test cells",
                     fontsize=15)
        fig.savefig(out / f"{kind}_markers.png", dpi=180)
        fig.savefig(out / f"{kind}_markers.pdf")
        plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "marker_diagnostics.csv", index=False)
    labels = pd.read_csv(data / "source_obs.csv").iloc[bank].label.to_numpy()
    names = sorted(set(labels))
    colors = dict(zip(names, plt.get_cmap("tab20")(np.linspace(0, 1, len(names)))))
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
    for method, pair in enumerate(layouts):
        a, p = pair
        ax = axes[method, 0]
        # Interleave modalities so drawing order does not systematically hide one.
        xy = np.concatenate(pair)
        c = np.array(["#9ba5b4"] * len(a) + ["#008b8b"] * len(p))
        order = np.random.default_rng(42).permutation(len(xy))
        ax.scatter(*xy[order].T, c=c[order], s=2, alpha=.6, linewidths=0, rasterized=True)
        ax.set_title("Modalities: gray = atlas; teal = spatial")
        for name in names:
            m = labels == name
            axes[method, 1].scatter(*a[m].T, color=colors[name], s=2, label=name,
                                    linewidths=0, rasterized=True)
        axes[method, 1].set_title("Atlas only: recorded coarse labels")
        axes[method, 2].scatter(*p.T, c="#008b8b", s=2, linewidths=0, rasterized=True)
        axes[method, 2].set_title("Spatial only: A2 predicted atlas coordinates")
        axes[method, 0].set_ylabel("Atlas-fitted UMAP" if method == 0 else "Jointly fitted UMAP")
        for ax in axes[method]:
            style(ax, method)
    handles, legend_labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", fontsize=9,
               markerscale=3, frameon=False, ncol=6)
    fig.suptitle("A2: same cells and 10D coordinates, two UMAP fitting strategies\n"
                 "Joint fitting changes the visualization; it does not retrain or align the mapping model.", fontsize=15)
    fig.savefig(out / "layout_comparison.png", dpi=180)
    fig.savefig(out / "layout_comparison.pdf")
    plt.close(fig)
    metadata = {"arm": "A2", "seed": 11, "checkpoint": "best", "spatial_split": "test",
                "atlas_cells": len(bank), "spatial_cells": len(ids), "markers": marker_sets,
                "umap": {"n_neighbors": 15, "min_dist": .3, "metric": "euclidean",
                         "random_state": config["split_seed"], "input": "original unscaled 10D atlas and predicted coordinates"},
                "expression": "Measured counts in each modality; log1p(100 * gene / 316-input-gene total). Shared gene color scale, capped at max of the modalities' 99th percentiles among positive values. Zero counts gray.",
                "spatial_split_meaning": "Development regions calibrate A3-A5, validation ranks arms, test regions evaluate. A2 does not use spatial-derived calibration factors. No network training on spatial cells.",
                "interpretation": "Layouts have independent axes. Compare modalities within each layout, not positions between layouts. Input-gene agreement is not independent validation. Expression magnitudes remain assay dependent. One seed and one tissue."}
    (out / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(f"Saved figures to {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    main(parser.parse_args().root)
