"""Factorial summaries, donor uncertainty, learning curves, and figure index."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import dump, load
from followup import paths
from schedule_figures import available_checkpoints, evaluation_directory
from train import corruption_strength


def plan_figures(root):
    root, cfg, original = paths(root)
    out = root / "plan"
    out.mkdir(exist_ok=True)
    c = load(original / "snapshot/config.json")
    epochs = np.arange(c["epochs"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    rows = []
    for column, warmup in enumerate((.1, .3)):
        for curve in ("linear", "quadratic", "exponential"):
            local = dict(c, corruption_warmup_fraction=warmup, corruption_schedule=curve,
                         corruption_exponent=cfg["corruption_exponent"], augmentation_cap=1.)
            values = [corruption_strength(local, epoch) for epoch in epochs]
            axes[column].plot(epochs+1, values, label=curve)
            rows.append({"warmup": warmup, "curve": curve, "last_strength": values[-1],
                         "mean_strength": float(np.mean(values)), "epochs": c["epochs"]})
        axes[column].set(title=f"Count-corruption warmup: {warmup:.0%}", xlabel="Epoch (one-based)", ylabel="Corruption strength", ylim=(0, 1))
        axes[column].legend()
    for lr in sorted({v["learning_rate"] for v in cfg["variants"]}, reverse=True):
        warmup = min(5, max(1, c["epochs"]-1))
        scale = np.where(epochs < warmup, .1+.9*epochs/warmup,
                        .1+.9*.5*(1+np.cos(np.pi*(epochs-warmup)/max(1, c["epochs"]-warmup))))
        axes[2].plot(epochs+1, lr*scale, label=f"Peak {lr:g}")
    axes[2].set(title="Learning rate: common warmup and decay", xlabel="Epoch (one-based)", ylabel="Learning rate")
    axes[2].legend()
    fig.suptitle("Prespecified schedule sweep · clean + corrupted shared projector · 60 epochs")
    for ext in ("png", "pdf"): fig.savefig(out / f"schedules.{ext}", dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "corruption_exposure.csv", index=False)


def report(root):
    root, cfg, original = paths(root)
    out = root / "report"
    out.mkdir(exist_ok=True)
    records = load(root / "records.json")
    metrics, spatial, donor_parts, selections, learning, inventory = [], [], [], [], [], []
    for record in records:
        figure_status = load(root / "figures" / record["id"] / "status.json")
        if figure_status["status"] != "complete": raise RuntimeError(f"Incomplete figures: {record['id']}")
        checkpoints = available_checkpoints(record)
        curve_path = Path(record["run"]) / "learning_curve.csv"
        if curve_path.exists() and record["group"] == "sweep":
            curve = pd.read_csv(curve_path).assign(model=record["model"], seed=record["seed"])
            learning.append(curve)
        for checkpoint in checkpoints:
            run = evaluation_directory(record, checkpoint)
            local = pd.read_csv(run / "metrics.csv").assign(model=record["model"], experiment_group=record["group"])
            metrics.append(local)
            spatial.append(pd.read_csv(run / "spatial_metrics.csv").assign(model=record["model"], experiment_group=record["group"]))
            if record["group"] == "sweep":
                for chunk in pd.read_csv(run / "groups.csv", chunksize=100000):
                    donor_parts.append(chunk[chunk.group_key == "donor_id"].assign(model=record["model"]))
                selection_file = run / "selection_score.json"
                if not selection_file.exists(): raise FileNotFoundError(selection_file)
                selections.append(load(selection_file) | {"model": record["model"]})
            inventory.append({"id": record["id"], "model": record["model"], "seed": record["seed"], "checkpoint": checkpoint,
                              "group": record["group"], "directory": f"../figures/{record['id']}/{checkpoint}"})
    m, sp = pd.concat(metrics, ignore_index=True), pd.concat(spatial, ignore_index=True)
    m.to_csv(out / "all_metrics.csv", index=False)
    sp.to_csv(out / "all_spatial_metrics.csv", index=False)
    variants = pd.DataFrame(cfg["variants"]).rename(columns={"name": "model"})
    variants.to_csv(out / "variants.csv", index=False)
    keys = ["model", "checkpoint", "split", "stress", "level"]
    measures = ["reference_recall", "recall_retained", "local_error_median", "local_error_p90", "local_drift_median", "local_drift_p90",
                "r2_mean", "spread_ratio", "fine_agreement", "coarse_agreement", "failure_fraction", "zero_count_fraction"]
    sweep = m[m.experiment_group == "sweep"]
    means = sweep.groupby(keys+["seed"])[measures].mean().reset_index()
    means.to_csv(out / "seed_means.csv", index=False)
    means.groupby(keys)[measures].agg(["mean", "std"]).to_csv(out / "summary.csv")
    sweep.groupby(keys+["seed"])[measures].std().to_csv(out / "corruption_draw_std.csv")
    # Average paired seed/draw differences within each donor before bootstrapping
    # donors. Cells and corruption draws are not independent biological units.
    donors = pd.concat(donor_parts, ignore_index=True)
    donors.to_csv(out / "donor_metrics.csv", index=False)
    baseline_name = next(v["name"] for v in cfg["variants"] if v["reuse"])
    baseline = donors[(donors.model == baseline_name)&(donors.checkpoint == "best")]
    baseline = baseline.groupby(["seed", "split", "stress", "level", "group"])["reference_recall"].mean().rename("baseline").reset_index()
    rows, rng = [], np.random.default_rng(cfg["corruption_seed"])
    for key, part in donors.groupby(keys):
        paired = part.groupby(["seed", "split", "stress", "level", "group"])["reference_recall"].mean().reset_index().merge(baseline, on=["seed", "split", "stress", "level", "group"])
        paired["difference"] = paired.reference_recall-paired.baseline
        delta = paired.groupby("group").difference.mean().to_numpy()
        if not len(delta): continue
        boot = rng.choice(delta, (cfg["bootstrap_draws"], len(delta)), replace=True).mean(1)
        rows.append(dict(zip(keys, key)) | {"baseline": baseline_name+" best", "donors": len(delta),
             "difference": delta.mean(), "ci_low": np.quantile(boot, .025), "ci_high": np.quantile(boot, .975)})
    pd.DataFrame(rows).to_csv(out / "paired_donor_intervals.csv", index=False)
    selected = pd.DataFrame(selections)
    selected.to_csv(out / "validation_selection_scores.csv", index=False)
    eligible = []
    for (model, checkpoint), part in selected.groupby(["model", "checkpoint"]):
        if set(part.seed) == set(cfg["seeds"]) and part.clean_gate.all():
            eligible.append({"model": model, "checkpoint": checkpoint, "score": float(part.robustness_score.mean()),
                             "clean_recall": float(part.donor_clean_recall.mean())})
    winner = max(eligible, key=lambda d: (d["score"], d["clean_recall"])) if eligible else None
    dump(out / "validation_selection.json", {"selected": winner, "gate_tolerance": cfg["clean_tolerance"],
         "selection_uses_test_or_spatial": False, "interpretation": "Exploratory source-validation selection; no automatic biological promotion."})
    plot_data = means.merge(variants, on="model")
    curves = {"linear": "#4778b6", "quadratic": "#d67927", "exponential": "#248f7b"}
    for checkpoint in ("best", "robust", "last"):
        for stress in ("thinning", "mask_shared", "mask_cell", "sensitivity", "foreign_same", "foreign_other"):
            fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
            for row, warmup in enumerate((.1, .3)):
                for col, lr in enumerate((.00021, .0001, .00005)):
                    ax = axes[row, col]
                    for curve, color in curves.items():
                        part = plot_data[(plot_data.checkpoint == checkpoint)&(plot_data.split == "test")&
                            (plot_data.warmup == warmup)&(plot_data.curve == curve)&(plot_data.learning_rate == lr)]
                        clean = part[part.stress == "clean"].copy()
                        clean["level"] = 1. if stress == "thinning" else 0.
                        part = pd.concat([part[part.stress == stress], clean])
                        if not len(part): continue
                        values = part.groupby("level").reference_recall.agg(["mean", "std"])
                        ax.errorbar(values.index, values["mean"], yerr=values["std"].fillna(0), marker="o", ms=3, capsize=2, label=curve, color=color)
                    ax.set(title=f"Warmup {warmup:.0%} · peak LR {lr:g}", xlabel="Retained molecule fraction" if stress == "thinning" else "Stress level", ylabel="Donor-balanced recall@15", ylim=(0, .4))
                    ax.legend(fontsize=8)
            fig.suptitle(f"{checkpoint} checkpoint · {stress} · mean and SD across seeds after averaging five corruption draws")
            for ext in ("png", "pdf"): fig.savefig(out / f"response_{checkpoint}_{stress}.{ext}", dpi=160)
            plt.close(fig)
        # Clean source accuracy and real spatial gene consistency shown separately.
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
        clean = means[(means.checkpoint == checkpoint)&(means.split == "test")&(means.stress == "clean")]
        spatial_part = sp[(sp.experiment_group == "sweep")&(sp.checkpoint == checkpoint)&(sp.split == "test")]
        labels = [v["name"] for v in cfg["variants"]]
        for ax, frame, metric in ((axes[0], clean, "reference_recall"), (axes[1], spatial_part, "heldout_partial_spearman")):
            summary = frame.groupby("model")[metric].agg(["mean", "std"]).reindex(labels)
            ax.bar(range(len(labels)), summary["mean"], yerr=summary["std"].fillna(0), color="#4778b6", capsize=2)
            ax.set(xticks=range(len(labels)), xticklabels=[s.removeprefix("A2_") for s in labels], ylabel=metric)
            ax.tick_params(axis="x", rotation=90, labelsize=7)
        fig.suptitle(f"{checkpoint} · left: source geometry; right: secondary spatial expression consistency")
        for ext in ("png", "pdf"): fig.savefig(out / f"source_spatial_{checkpoint}.{ext}", dpi=170)
        plt.close(fig)
    learning = pd.concat(learning, ignore_index=True).merge(variants, on="model")
    learning.to_csv(out / "learning_curves.csv", index=False)
    for metric in ("donor_clean_recall", "robustness_score", "distill", "train_loss", "input_augmentation_strength", "lr"):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
        for row, warmup in enumerate((.1, .3)):
            for col, lr in enumerate((.00021, .0001, .00005)):
                ax = axes[row, col]
                for curve, color in curves.items():
                    part = learning[(learning.warmup == warmup)&(learning.curve == curve)&(learning.learning_rate == lr)]
                    values = part.groupby("epoch")[metric].agg(["mean", "std"])
                    ax.plot(values.index+1, values["mean"], label=curve, color=color)
                    ax.fill_between(values.index+1, values["mean"]-values["std"].fillna(0), values["mean"]+values["std"].fillna(0), alpha=.15, color=color)
                ax.set(title=f"Warmup {warmup:.0%} · LR {lr:g}", xlabel="Epoch", ylabel=metric)
                ax.legend(fontsize=8)
        for ext in ("png", "pdf"): fig.savefig(out / f"learning_{metric}.{ext}", dpi=160)
        plt.close(fig)
    pd.DataFrame(inventory).to_csv(out / "figure_inventory.csv", index=False)
    body = ["<!doctype html><html><meta charset='utf-8'><title>Atlas schedule sweep</title>",
            "<style>body{font:16px system-ui;margin:36px;max-width:1500px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}</style>",
            "<h1>Atlas corruption schedule and learning-rate sweep</h1>",
            "<p>All runs use a shared clean-plus-corrupted projector. Quantitative scores use original 10D atlas coordinates. Joint-fit layouts have independent axes and are visualization diagnostics.</p>",
            "<p>Marker figures show every evaluation cell, including zero expression, with a shared blue–white–red scale per gene (zero = blue). Cells outside the layout sample are transformed into the same fitted layouts. Other diagnostics retain their paired display sample.</p>",
            "<p>Three seeds per configuration; five paired corruption draws. Source donor splits and original atlas are reused: these are exploratory comparisons. Spatial cells come from one tissue; no spatial coordinate ground truth is claimed.</p>",
            f"<p>Validation-selected candidate: {html.escape(str(winner))}</p>",
            "<p><a href='summary.csv'>Summary</a> · <a href='paired_donor_intervals.csv'>Paired donor intervals</a> · <a href='all_spatial_metrics.csv'>Spatial results</a> · <a href='figure_inventory.csv'>Figure inventory</a></p>",
            "<img src='../plan/schedules.png' alt='Prespecified schedules'><img src='response_best_thinning.png' alt='Thinning results'>",
            "<h2>Every seed and available checkpoint</h2><table><tr><th>Model</th><th>Seed</th><th>Checkpoint</th><th>Figures: each includes fixed and joint layouts</th></tr>"]
    for item in inventory:
        directory = item["directory"]
        links = " · ".join(f"<a href='{directory}/{file}.png'>{label}</a> (<a href='{directory}/{file}.pdf'>PDF</a>)" for file, label in
                         (("layout_comparison", "scRNA + spatial"), ("input_markers", "Input markers"), ("heldout_markers", "Held-out markers"), ("source_errors", "Source errors"), ("source_displacement", "Displacement")))
        body.append(f"<tr><td>{html.escape(item['model'])}</td><td>{item['seed']}</td><td>{item['checkpoint']}</td><td>{links}</td></tr>")
    body.append("</table></html>")
    (out / "index.html").write_text("\n".join(body))
    dump(out / "status.json", {"status": "complete", "configurations": len(cfg["variants"]), "sweep_runs": len(cfg["variants"])*len(cfg["seeds"]),
                              "figure_records": len(records), "checkpoint_figure_sets": len(inventory), "selected": winner})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    plan_figures(a.root) if a.plan_only else report(a.root)
