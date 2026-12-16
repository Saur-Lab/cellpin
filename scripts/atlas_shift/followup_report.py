"""Aggregate the follow-up experiment and render accuracy and placement panels."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import dump, load
from followup import model_list, paths


def report(root):
    root, cfg, original = paths(root)
    out = root / "report"
    out.mkdir(exist_ok=True)
    expected = []
    for panels in (False, True):
        base = root / ("panel_evaluations" if panels else "evaluations")
        for seed in cfg["seeds"]:
            for name, checkpoint, _, _ in model_list(root, original, seed, panels):
                run = base / f"{name}_seed{seed}_{checkpoint}"
                if load(run / "status.json")["status"] != "complete":
                    raise RuntimeError(f"Incomplete evaluation: {run}")
                expected.append(run)
    metrics = pd.concat([pd.read_csv(r / "metrics.csv") for r in expected], ignore_index=True)
    metrics.to_csv(out / "all_metrics.csv", index=False)
    keys = ["model", "checkpoint", "panel", "split", "stress", "level"]
    measures = ["reference_recall", "recall_retained", "local_error_median", "local_error_p90", "local_drift_median",
                "local_drift_p90", "r2_mean", "spread_ratio", "coarse_agreement", "fine_agreement", "zero_count_fraction", "failure_fraction"]
    per_seed = metrics.groupby(keys+["seed"])[measures].mean()
    per_seed.to_csv(out / "seed_means.csv")
    per_seed.groupby(keys)[measures].agg(["mean", "std"]).to_csv(out / "summary.csv")
    metrics.groupby(keys+["seed"])[measures].std().to_csv(out / "corruption_draw_std.csv")
    spatial = pd.concat([pd.read_csv(r / "spatial_metrics.csv") for r in expected], ignore_index=True)
    spatial.to_csv(out / "spatial_metrics.csv", index=False)
    # Only donor records are needed in memory for uncertainty; full strata stay
    # in the individual run artifacts and are preserved alongside per-cell data.
    donors = []
    for run in expected:
        for chunk in pd.read_csv(run / "groups.csv", chunksize=100000):
            donors.append(chunk[chunk.group_key == "donor_id"])
    donors = pd.concat(donors, ignore_index=True)
    donors.to_csv(out / "donor_metrics.csv", index=False)
    donor_means = donors.groupby(keys+["group"])[measures[:1]+["local_error_median", "local_error_p90", "fine_agreement"]].mean().reset_index()
    intervals = []
    rng = np.random.default_rng(cfg["corruption_seed"])
    baseline = donor_means[(donor_means.model == "A0") & (donor_means.checkpoint == "best")]
    for group, part in donor_means.groupby(keys):
        name, checkpoint, panel, split, stress, level = group
        base = baseline[(baseline.split == split)&(baseline.stress == stress)&(baseline.level == level)]
        paired = part.merge(base, on="group", suffixes=("", "_baseline"))
        for metric in ("reference_recall", "local_error_median", "local_error_p90", "fine_agreement"):
            delta = (paired[metric]-paired[metric+"_baseline"]).to_numpy()
            delta = delta[np.isfinite(delta)]
            if not len(delta): continue
            boot = rng.choice(delta, (cfg["bootstrap_draws"], len(delta)), replace=True).mean(1)
            intervals.append(dict(zip(keys, group)) | {"metric": metric, "donors": len(delta), "difference": delta.mean(),
                "ci_low": np.quantile(boot, .025), "ci_high": np.quantile(boot, .975), "baseline": "A0 best"})
    pd.DataFrame(intervals).to_csv(out / "paired_donor_intervals.csv", index=False)
    display = per_seed.reset_index()
    display = display[(display.split == "test") & (display.checkpoint.isin(["best", "robust", "initial", "selected"]))]
    colors = plt.get_cmap("tab20")
    models = sorted(set(zip(display.model, display.checkpoint)))
    for family in ("thinning", "mask_shared", "mask_cell", "sensitivity", "foreign_same", "foreign_other"):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
        for i, (name, checkpoint) in enumerate(models):
            part = display[(display.model == name)&(display.checkpoint == checkpoint)]
            curve = part[part.stress == family].copy()
            clean = part[part.stress == "clean"].copy()
            clean["level"] = 1. if family == "thinning" else 0.
            curve = pd.concat([clean, curve])
            if not len(curve): continue
            for ax, metric in zip(axes.flat, ("reference_recall", "recall_retained", "local_error_p90", "spread_ratio")):
                points = curve.groupby("level")[metric].agg(["mean", "std"]).fillna(0)
                ax.errorbar(points.index, points["mean"], yerr=points["std"], marker=".", capsize=2,
                            label=f"{name} {checkpoint}", color=colors(i%20), linestyle="--" if checkpoint == "robust" else "-")
                ax.set(xlabel="Retained molecule fraction" if family == "thinning" else "Stress level", ylabel=metric)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=7)
        fig.suptitle(f"{family} · donor-balanced recall, five paired corruption draws\nError bars show training-seed spread; paired donor intervals are in the CSV tables.")
        fig.savefig(out / f"response_{family}.png", dpi=170)
        fig.savefig(out / f"response_{family}.pdf")
        plt.close(fig)
    with open(root / "control/reference_umap.pkl", "rb") as f:
        reducer = pickle.load(f)
    data = original / "data"
    ids = np.load(root / "prepared/test_indices.npy")
    obs = pd.read_csv(data / "source_obs.csv").iloc[ids]
    z = np.load(data / "source_z.npy", mmap_mode="r")[ids]
    true_xy = reducer.transform(z)
    markers = load(data / "genes.json")["input"]
    x = np.load(data / "source_x.npy", mmap_mode="r")[ids]
    chosen = load(root / "selection.json")
    names = [("A0", "best"), ("A2", "best"), (chosen["model"], chosen["checkpoint"]), ("untrained", "initial")]
    for name, checkpoint in dict.fromkeys(names):
        run = root / "evaluations" / f"{name}_seed11_{checkpoint}"
        cases = [("True atlas coordinate", None), ("Clean panel", "test_clean_0_0"),
                 ("50% molecules", "test_thinning_0.5_0"), ("10% molecules", "test_thinning_0.1_0")]
        layouts, errors = [], []
        for _, case in cases:
            if case is None:
                layouts.append(true_xy); errors.append(np.zeros(len(ids)))
            else:
                saved = np.load(run / f"{case}.npz")
                layouts.append(reducer.transform(saved["prediction"]))
                errors.append(saved["local_error"])
        for color_kind in ("label", "fine_label", "EPCAM", "coordinate_error"):
            fig, axes = plt.subplots(1, 4, figsize=(18, 5), layout="constrained")
            if color_kind in ("label", "fine_label"):
                codes, categories = pd.factorize(obs[color_kind], sort=True)
                values = [codes]*4
                cmap, vmax = "tab20" if color_kind == "label" else "turbo", max(len(categories)-1, 1)
            elif color_kind == "EPCAM":
                expression = np.log1p(100*x[:, markers.index("EPCAM")]/np.maximum(x.sum(1), 1))
                values, cmap, vmax = [expression]*4, "bwr", max(float(np.quantile(expression, .99)), .01)
            else:
                values, cmap = errors, "magma"
                vmax = float(np.quantile(np.concatenate(errors[1:]), .95))
            limits = np.concatenate([reducer.embedding_]+layouts)
            lo, hi = limits.min(0), limits.max(0)
            for ax, (title, _), xy, v in zip(axes, cases, layouts, values):
                ax.scatter(*reducer.embedding_.T, c="#d8dde2", s=1, rasterized=True)
                order = np.argsort(v, kind="stable") if color_kind == "EPCAM" else np.arange(len(v))
                artist = ax.scatter(*xy[order].T, c=v[order], s=1.5, cmap=cmap, vmin=0, vmax=vmax, linewidths=0, rasterized=True)
                ax.set(title=title, xticks=[], yticks=[], xlim=(lo[0]-.5, hi[0]+.5), ylim=(lo[1]-.5, hi[1]+.5))
                ax.set_aspect("equal")
            if color_kind not in ("label", "fine_label"):
                fig.colorbar(artist, ax=axes, shrink=.6, label=color_kind)
            else:
                dump(out / f"{color_kind}_color_codes.json", dict(enumerate(categories)))
            fig.suptitle(f"{name} / {checkpoint} / seed 11 · {color_kind} · identical atlas transform")
            fig.savefig(out / f"placement_{name}_{checkpoint}_{color_kind}.png", dpi=170)
            plt.close(fig)
        # Pairwise displacement in the same fixed layout, with fixed cell IDs.
        subset = np.random.default_rng(42).choice(len(ids), min(100, len(ids)), replace=False)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(*reducer.embedding_.T, c="#d8dde2", s=1)
        ax.quiver(*true_xy[subset].T, *(layouts[1][subset]-true_xy[subset]).T, angles="xy", scale_units="xy", scale=1, width=.002)
        ax.set(title=f"True → clean predicted placement · {name} {checkpoint}", xticks=[], yticks=[])
        fig.savefig(out / f"displacement_{name}_{checkpoint}.png", dpi=170)
        plt.close(fig)
    # Spatial predictions for the validation-selected 316 policy and each panel.
    candidates = [(root / "evaluations" / f"{chosen['model']}_seed11_{chosen['checkpoint']}", "316 genes")]
    for size in cfg["panels"]:
        run = root / "panel_evaluations" / f"panel{size}_seed11_robust"
        if not run.exists(): run = root / "panel_evaluations" / f"panel{size}_seed11_best"
        candidates.append((run, f"{size} genes"))
    fig, axes = plt.subplots(1, len(candidates), figsize=(17, 5), layout="constrained")
    for ax, (run, title) in zip(axes, candidates):
        pred = np.load(run / "spatial_test_predictions.npz")["prediction"]
        xy = reducer.transform(pred)
        ax.scatter(*reducer.embedding_.T, c="#d8dde2", s=1)
        ax.scatter(*xy.T, c="#008b8b", s=1, alpha=.4)
        ax.set(title=title, xticks=[], yticks=[])
    fig.suptitle("Spatial placement after source-validation policy selection; overlap is descriptive")
    fig.savefig(out / "panel_spatial_projection.png", dpi=170)
    plt.close(fig)
    text = ["# Atlas follow-up results", "", f"Completed {len(expected)} model/checkpoint evaluations.", "",
            "Validation-selected panel policy: " + str(chosen), "",
            "The previously inspected source test set supports exploratory paired comparisons. Spatial overlap is not ground truth.",
            "The 351-gene model consumes all shared genes and has no independent 35-gene spatial validation endpoint.",
            "", "Seed variation, corruption-draw variation, and paired donor bootstrap intervals are reported separately.",
            "", "![Thinning response](response_thinning.png)", "", "![Panel transfer](panel_spatial_projection.png)"]
    (out / "report.md").write_text("\n".join(text)+"\n")
    dump(out / "status.json", {"status": "complete", "evaluations": len(expected), "metrics_rows": len(metrics)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    report(p.parse_args().root)
