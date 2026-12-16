"""Per-run fixed-atlas and jointly fitted UMAP figures for both modalities."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import umap

from common import digest, dump, load
from followup import paths

FIGURE_VERSION = 2


def complete_coordinates(reducer, vectors, fitted_indices, fitted_coordinates):
    """Keep plotted cells fixed and place every remaining evaluation cell."""
    coordinates = np.empty((len(vectors), 2), dtype=np.float32)
    coordinates[fitted_indices] = fitted_coordinates
    remaining = np.ones(len(vectors), dtype=bool)
    remaining[fitted_indices] = False
    if remaining.any():
        coordinates[remaining] = reducer.transform(vectors[remaining])
    return coordinates


def evaluation_directory(record, checkpoint):
    return Path(record["evaluation_base"]) / f"{record['evaluation_model']}_seed{record['seed']}_{checkpoint}"


def available_checkpoints(record):
    result = []
    for checkpoint in record["checkpoints"]:
        directory = evaluation_directory(record, checkpoint)
        if not directory.exists() and checkpoint == "robust" and not (Path(record["run"]) / "robust.pt").exists():
            continue
        if load(directory / "status.json")["status"] != "complete":
            raise RuntimeError(f"Incomplete evaluation {directory}")
        result.append(checkpoint)
    if not result:
        raise RuntimeError(f"No completed checkpoints for {record['id']}")
    return result


def display_cohorts(original, count, seed):
    source = np.load(original / "runs/A0_seed11/source_test_predictions.npz")["index"]
    spatial = np.load(original / "runs/A0_seed11/spatial_test_predictions.npz")["index"]
    rng = np.random.default_rng(seed)
    si = np.sort(rng.choice(len(source), min(count, len(source)), replace=False))
    pi = np.sort(rng.choice(len(spatial), min(count, len(spatial)), replace=False))
    return source, spatial, si, pi


def checkpoint_figures(root, record, checkpoint):
    root, cfg, original = paths(root)
    out = root / "figures" / record["id"] / checkpoint
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        status = load(out / "status.json")
        if status["status"] == "complete" and status.get("figure_version") == FIGURE_VERSION:
            return
    run = evaluation_directory(record, checkpoint)
    data = original / "data"
    with open(root / "control/reference_umap.pkl", "rb") as handle:
        reducer = pickle.load(handle)
    bank_ids = np.load(root / "prepared/reference_indices.npy")
    np.testing.assert_array_equal(bank_ids, np.load(root / "control/reference_indices.npy"))
    z = np.load(data / "source_z.npy", mmap_mode="r")
    obs = pd.read_csv(data / "source_obs.csv")
    source_ids, spatial_ids, si, pi = display_cohorts(original, cfg["figure_cells"], cfg["corruption_seed"])
    # All models and seeds see exactly these same recipient IDs in every layout.
    groups = {"Atlas reference": z[bank_ids], "scRNA true": z[source_ids[si]]}
    errors = {}
    marker_vectors = {}
    condition_names = [("scRNA clean", "test_clean_0_0"), ("scRNA 25% counts", "test_thinning_0.25_0"),
                       ("scRNA 10% counts", "test_thinning_0.1_0")]
    for name, tag in condition_names:
        with np.load(run / f"{tag}.npz") as saved:
            np.testing.assert_array_equal(saved["index"], source_ids)
            groups[name] = saved["prediction"][si]
            if name == "scRNA clean":
                marker_vectors[name] = saved["prediction"]
            errors[name] = saved["local_error"][si]
    with np.load(run / "spatial_test_predictions.npz") as saved:
        np.testing.assert_array_equal(saved["index"], spatial_ids)
        groups["Spatial prediction"] = saved["prediction"][pi]
        marker_vectors["Spatial prediction"] = saved["prediction"]
    if any(not np.isfinite(values).all() for values in [*groups.values(), *marker_vectors.values()]):
        raise ValueError("Nonfinite predictions: quantify failures before attempting UMAP")
    cache = out / "coordinates.npz"
    joint_model = out / "joint_umap.pkl"
    names = list(groups)
    if cache.exists() and joint_model.exists():
        with np.load(cache) as saved:
            np.testing.assert_array_equal(saved["source_ids"], source_ids[si])
            np.testing.assert_array_equal(saved["spatial_ids"], spatial_ids[pi])
            fixed = {name: saved[f"fixed_{i}"] for i, name in enumerate(names)}
            joint = {name: saved[f"joint_{i}"] for i, name in enumerate(names)}
        with open(joint_model, "rb") as handle:
            joint_reducer = pickle.load(handle)
    else:
        fixed = {name: reducer.embedding_.copy() if name == names[0] else reducer.transform(values)
                 for name, values in groups.items()}
        combined = np.concatenate(list(groups.values()))
        print(f"Joint UMAP {record['id']} {checkpoint}: {len(combined)} vectors", flush=True)
        joint_reducer = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=20261002, n_jobs=1).fit(combined)
        with open(joint_model, "wb") as handle:
            pickle.dump(joint_reducer, handle)
        split = np.cumsum([len(values) for values in groups.values()])[:-1]
        joint = dict(zip(names, np.split(joint_reducer.embedding_, split)))
        np.savez_compressed(cache, source_ids=source_ids[si], spatial_ids=spatial_ids[pi], reference_ids=bank_ids,
                            **{f"fixed_{i}": fixed[name] for i, name in enumerate(names)},
                            **{f"joint_{i}": joint[name] for i, name in enumerate(names)})
    labels = sorted(obs.label.astype(str).unique())
    palette = dict(zip(labels, plt.get_cmap("tab20")(np.linspace(0, 1, len(labels)))))
    source_colors = [palette[str(label)] for label in obs.iloc[source_ids[si]].label]
    bank_colors = [palette[str(label)] for label in obs.iloc[bank_ids].label]
    layouts = [("Fixed atlas projection", fixed), ("Joint fit · independent axes", joint)]
    limits = []
    for _, layout in layouts:
        xy = np.concatenate(list(layout.values()))
        lo, hi = xy.min(0), xy.max(0)
        pad = .04*np.maximum(hi-lo, 1)
        limits.append((lo-pad, hi+pad))
    def style(ax, row, bounds=None):
        lo, hi = (limits if bounds is None else bounds)[row]
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
        ax.set_aspect("equal")
        for spine in ax.spines.values(): spine.set_visible(False)
    title = f"{record['model']} · seed {record['seed']} · {checkpoint}"
    fig, axes = plt.subplots(2, 6, figsize=(25, 10), layout="constrained")
    for row, (method, layout) in enumerate(layouts):
        for col, name in enumerate(names):
            ax, xy = axes[row, col], layout[name]
            atlas = layout[names[0]]
            ax.scatter(*atlas.T, c="#dce1e6", s=1, linewidths=0, rasterized=True)
            color = bank_colors if col == 0 else "#008b8b" if name == "Spatial prediction" else source_colors
            ax.scatter(*xy.T, c=color, s=2, alpha=.6, linewidths=0, rasterized=True)
            ax.set_title(name)
            style(ax, row)
        axes[row, 0].set_ylabel(method)
    handles = [Line2D([], [], color=palette[label], marker="o", linestyle="", label=label, markersize=4) for label in labels]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(f"{title}\nIdentical cells and 10D predictions in both layouts; color = recorded scRNA type, teal = spatial.\nJoint fit includes atlas, true source positions, clean/corrupted source predictions, and spatial predictions; overlap is not accuracy.", fontsize=14)
    for ext in ("png", "pdf"): fig.savefig(out / f"layout_comparison.{ext}", dpi=150)
    plt.close(fig)
    # Measured expression, never predictions used as expression truth.
    genes = load(data / "genes.json")
    sx = np.load(data / "source_x.npy", mmap_mode="r")
    px = np.load(data / "spatial_x.npy", mmap_mode="r")
    sh = np.load(data / "source_heldout.npy", mmap_mode="r")
    ph = np.load(data / "spatial_heldout.npy", mmap_mode="r")
    panel_genes = load(Path(record["data"]) / "genes.json")["input"]
    panel_count = len(panel_genes)
    panels = [("Atlas reference", bank_ids, "source"), ("scRNA clean", source_ids, "source"),
              ("Spatial prediction", spatial_ids, "spatial")]
    marker_cache = out / "marker_coordinates.npz"
    marker_layouts = []
    cached_markers = None
    if marker_cache.exists():
        with np.load(marker_cache) as saved:
            np.testing.assert_array_equal(saved["source_ids"], source_ids)
            np.testing.assert_array_equal(saved["spatial_ids"], spatial_ids)
            np.testing.assert_array_equal(saved["reference_ids"], bank_ids)
            cached_markers = dict(saved)
    marker_limits = []
    for layout_index, ((method, layout), model) in enumerate(zip(layouts, (reducer, joint_reducer))):
        full = {"Atlas reference": layout["Atlas reference"]}
        for name, indices in (("scRNA clean", si), ("Spatial prediction", pi)):
            key = f"layout_{layout_index}_{name}"
            full[name] = (cached_markers[key] if cached_markers is not None else
                          complete_coordinates(model, marker_vectors[name], indices, layout[name]))
        marker_layouts.append((method, full))
        xy = np.concatenate(list(full.values()))
        lo, hi = xy.min(0), xy.max(0)
        pad = .04*np.maximum(hi-lo, 1)
        marker_limits.append((lo-pad, hi+pad))
    if cached_markers is None:
        np.savez_compressed(marker_cache, source_ids=source_ids, spatial_ids=spatial_ids, reference_ids=bank_ids,
                            **{f"layout_{i}_{name}": xy for i, (_, layout) in enumerate(marker_layouts)
                               for name, xy in layout.items()})
    sets = {"input": [g for g in ("CD3E", "MS4A1", "EPCAM", "PECAM1") if g in genes["input"]],
            "heldout": [g for g in ("CD3D", "PDGFRA", "VSIG4", "KIT") if g in genes["heldout"]]}
    for kind, markers in sets.items():
        if not markers: continue
        fig, axes = plt.subplots(len(markers), 6, figsize=(24, 4*len(markers)), squeeze=False, layout="constrained")
        for row, gene in enumerate(markers):
            column = genes[kind].index(gene)
            arrays = (sx, px) if kind == "input" else (sh, ph)
            values = []
            for _, indices, domain in panels:
                counts = arrays[0 if domain == "source" else 1][indices, column]
                depth = (sx if domain == "source" else px)[indices].sum(1)
                values.append(np.log1p(100*counts/np.maximum(depth, 1)))
            vmax = max(max(float(np.quantile(v[v > 0], .99)) if (v > 0).any() else .01, .01) for v in values)
            for layout_index, (method, layout) in enumerate(marker_layouts):
                for col, ((name, _, _), value) in enumerate(zip(panels, values)):
                    ax, xy = axes[row, layout_index*3+col], layout[name]
                    order = np.argsort(value, kind="stable")
                    artist = ax.scatter(*xy[order].T, c=value[order], s=2.5, cmap="bwr", vmin=0, vmax=vmax, linewidths=0, rasterized=True)
                    role = "mapper input" if gene in panel_genes else "not a mapper input"
                    ax.set_title(f"{gene} ({role})\n{method.split(' ·')[0]} · {name}\n{len(value):,} cells · {(value == 0).sum():,} zeros", fontsize=9)
                    style(ax, layout_index, marker_limits)
            fig.colorbar(artist, ax=axes[row], shrink=.65, label="Measured log1p(100 × count / original 316-gene total)")
        qualification = "Original held-out genes are INPUTS for the 351-gene model." if panel_count == 351 else "Each gene's mapper-input status is labeled."
        fig.suptitle(f"{title}\nMeasured {kind} markers · all evaluation cells, including zeros (blue); high expression = red.\nShared scales across modalities/layouts. Additional cells transformed into the same layouts. {qualification}")
        for ext in ("png", "pdf"): fig.savefig(out / f"{kind}_markers.{ext}", dpi=145)
        plt.close(fig)
    # Ground-truth geometric errors are only available for scRNA recipients.
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained")
    error_limit = max(float(np.quantile(np.concatenate(list(errors.values())), .95)), .01)
    for row, (method, layout) in enumerate(layouts):
        for col, (name, error) in enumerate(errors.items()):
            ax, xy = axes[row, col], layout[name]
            ax.scatter(*layout[names[0]].T, c="#e1e5e9", s=1, linewidths=0, rasterized=True)
            artist = ax.scatter(*xy.T, c=error, cmap="magma", vmin=0, vmax=error_limit, s=2, linewidths=0, rasterized=True)
            ax.set_title(f"{method.split(' ·')[0]} · {name}")
            style(ax, row)
    fig.colorbar(artist, ax=axes, shrink=.7, label="10D coordinate error / true local atlas radius")
    fig.suptitle(title+" · source coordinate error (computed in 10D, not UMAP)")
    for ext in ("png", "pdf"): fig.savefig(out / f"source_errors.{ext}", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    subset = np.random.default_rng(42).choice(len(si), min(100, len(si)), replace=False)
    for row, (ax, (method, layout)) in enumerate(zip(axes, layouts)):
        truth, prediction = layout["scRNA true"][subset], layout["scRNA clean"][subset]
        ax.scatter(*layout[names[0]].T, c="#dce1e6", s=1)
        ax.quiver(*truth.T, *(prediction-truth).T, angles="xy", scale_units="xy", scale=1, width=.002)
        style(ax, row)
        ax.set_title(method)
    fig.suptitle(title+" · same 100 cells: true → predicted source position")
    for ext in ("png", "pdf"): fig.savefig(out / f"source_displacement.{ext}", dpi=160)
    plt.close(fig)
    dump(out / "status.json", {"status": "complete", "model": record["model"], "seed": record["seed"],
         "figure_version": FIGURE_VERSION,
         "checkpoint": checkpoint, "source_cells_displayed": len(si), "spatial_cells_displayed": len(pi),
         "atlas_cells": len(bank_ids), "joint_groups": list(groups), "source_corruption_draw": 0,
         "full_cohort_metrics": str(run / "metrics.csv"), "panel_genes": panel_count,
         "coordinates_sha256": digest(cache), "reference_transform_sha256": digest(root / "control/reference_umap.pkl"),
         "markers": {"source_cells": len(source_ids), "spatial_cells": len(spatial_ids), "atlas_cells": len(bank_ids),
                     "colormap": "bwr", "zero_expression_included": True, "coordinates_sha256": digest(marker_cache),
                     "placement": "Existing plotted coordinates retained; remaining evaluation cells transformed into each fitted layout."},
         "joint_umap": {"neighbors": 15, "min_dist": .3, "random_state": 20261002},
         "interpretation": "Fixed reference is shared across all models. Each joint fit has independent axes and includes all depicted conditions. Neither 2D layout is used for selection or quantitative accuracy."})


def run_figures(root, task, group):
    root = Path(root)
    records = load(root / "figure_tasks.json")[group]
    record = records[task]
    checkpoints = available_checkpoints(record)
    for checkpoint in checkpoints:
        checkpoint_figures(root, record, checkpoint)
    dump(root / "figures" / record["id"] / "status.json", {"status": "complete", "checkpoints": checkpoints,
        "robust_checkpoint_unavailable": "robust" in record["checkpoints"] and "robust" not in checkpoints})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--task", required=True, type=int)
    p.add_argument("--group", choices=["existing_figures", "new_figures"], required=True)
    a = p.parse_args()
    run_figures(a.root, a.task, a.group)
