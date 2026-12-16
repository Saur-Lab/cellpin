"""Spatial-noise campaign: train with fitted noise, select by embedding domain AUC.

Primary endpoint: per-type kNN two-sample AUC between mapped spatial cells and
true atlas coordinates of the same provisional type (0.5 = indistinguishable).
Spatial validation tiles select checkpoints/configurations; test tiles are
reported only. The mapper never receives spatial inputs during training.
"""
import argparse
import fcntl
import html
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from common import digest, dump, load
from followup import SelectionSuite, evaluate_model, network, paths, read_data
from noise_calibrate import resolve_policy
from train import predict, train

CHECKPOINTS = ["best", "target", "spatial", "last"]


def knn_domain_auc(query, reference, k=15):
    """Leave-one-out kNN two-sample AUC; label 1 = query. Detects shift and collapse."""
    points = torch.as_tensor(np.r_[query, reference], dtype=torch.float32)
    domain = np.r_[np.ones(len(query)), np.zeros(len(reference))]
    distance = torch.cdist(points, points)
    distance.fill_diagonal_(float("inf"))
    neighbors = distance.topk(k, largest=False).indices.numpy()
    return float(roc_auc_score(domain, domain[neighbors].mean(1)))


class DomainSets:
    """Fixed, type-balanced spatial and atlas cohorts shared by every run and epoch."""

    def __init__(self, root, original, cfg, role):
        data = original / "data"
        labels = np.load(root / "noise/spatial_labels.npz")
        self.names = list(labels["names"])
        _, z, obs = read_data(data)
        bank = np.load(root / "prepared/reference_indices.npy")
        bank_label = obs.iloc[bank].label.map(self.names.index).to_numpy()
        ids = np.load(original / f"runs/A0_seed11/spatial_{role}_predictions.npz")["index"]
        ids = ids[labels["accepted"][ids]]
        rng = np.random.default_rng(cfg["domain_seed"])
        self.groups = []
        for t, name in enumerate(self.names):
            pid, aid = ids[labels["label"][ids] == t], bank[bank_label == t]
            n = min(cfg["domain_cells_per_type"], len(pid), len(aid))
            if n < cfg["domain_min_cells"]:
                continue
            self.groups.append((name, np.sort(rng.choice(pid, n, replace=False)),
                                np.asarray(z[np.sort(rng.choice(aid, n, replace=False))])))
        self.cells = np.concatenate([g[1] for g in self.groups])
        self.k = cfg["domain_k"]

    def score(self, prediction):
        """prediction: atlas-space coordinates for ``self.cells`` in order."""
        rows, start = {}, 0
        for name, pid, atlas in self.groups:
            rows[name] = knn_domain_auc(prediction[start:start + len(pid)], atlas, self.k)
            start += len(pid)
        nonepi = [v for n, v in rows.items() if n != "Epithelial cell"]
        return dict(mean=float(np.mean(list(rows.values()))), nonepithelial=float(np.mean(nonepi)),
                    epithelial=rows.get("Epithelial cell"), by_type=rows)


class Hook:
    """Source clean gate/target selection plus spatial-validation domain AUC."""

    def __init__(self, root, original, cfg, seed, device):
        self.selection = SelectionSuite(original, original / "data", cfg, seed, device)
        self.domain = DomainSets(root, original, cfg, "val")
        self.px = np.load(original / "data/spatial_x.npy", mmap_mode="r")
        self.x = self.px[self.domain.cells]
        self.device, self.best = device, float("inf")

    def __call__(self, net, epoch, clean_pred, ids, bank):
        result = self.selection(net, epoch, clean_pred, ids, bank)
        score = self.domain.score(predict(net, self.x, self.device))
        result.update(spatial_domain_auc=score["mean"], spatial_domain_auc_nonepi=score["nonepithelial"])
        result["save_spatial"] = bool(result["clean_gate"] and score["mean"] < self.best)
        if result["save_spatial"]:
            self.best = score["mean"]
        return result


def run_task(root, task, stage, device="cuda"):
    root, cfg, original = paths(root)
    record = load(root / "tasks.json")[task]
    variant, seed = record["variant"], record["seed"]
    directory = Path(record["run"])
    if stage == "train":
        c = load(original / "snapshot/config.json")
        c.update(view_mode="clean_corrupted", corrupted_views=cfg["corrupted_views"], augmentation_cap=1.,
                 corruption_warmup_fraction=0., corruption_schedule="constant", learning_rate=cfg["learning_rate"],
                 fixed_loss_probes=cfg["fixed_loss_probes"], **cfg["backbone"])
        allowed = {"clean_supervision_weight", "consistency_weight", "epochs", "corrupted_views"}
        overrides = variant.get("training_overrides", {})
        if set(overrides) - allowed:
            raise ValueError(f"Unsupported overrides: {set(overrides) - allowed}")
        c.update(overrides)
        c["noise_policy"] = resolve_policy(variant["noise_policy"], load(root / "noise/tuned.json"))
        c["noise_tables"] = str(root / "noise/noise_tables.npz")
        dump(directory / "training_config.json", c)
        hook = Hook(root, original, cfg, seed, device)
        train(c, original / "data", original / "calibration/calibration.json", directory, "A2", seed,
              device, validation_hook=hook)
        status = load(directory / "status.json")
        status.update(variant=variant, clean_gate_baseline=hook.selection.baseline,
                      checkpoints={ck: (directory / f"{ck}.pt").exists() for ck in CHECKPOINTS})
        dump(directory / "status.json", status)
        return
    if load(directory / "status.json")["status"] != "complete":
        raise RuntimeError(f"Incomplete training: {directory}")
    sets = {role: DomainSets(root, original, cfg, role) for role in ("val", "test")}
    px = np.load(original / "data/spatial_x.npy", mmap_mode="r")
    sx, z, obs = read_data(original / "data")
    for ck in CHECKPOINTS:
        checkpoint = directory / f"{ck}.pt"
        if not checkpoint.exists():
            continue
        evaluate_model(root, record["model"], ck, checkpoint, original / "data", seed, device)
        out = Path(record["evaluation_base"]) / f"{record['evaluation_model']}_seed{seed}_{ck}"
        net, saved = network(checkpoint, device)
        result = dict(model=record["model"], checkpoint=ck, epoch=saved["epoch"])
        for role, domain in sets.items():
            result[role] = domain.score(predict(net, px[domain.cells], device))
            # scRNA reference: predicted source cells of the same split versus the atlas.
            ids = np.load(root / f"prepared/{role}_indices.npy")
            lab = obs.iloc[ids].label.to_numpy()
            pred = predict(net, sx[ids], device)
            reference = {}
            for name, pid, atlas in domain.groups:
                rows = np.flatnonzero(lab == name)[:len(pid)]
                if len(rows) >= cfg["domain_min_cells"]:
                    reference[name] = knn_domain_auc(pred[rows], atlas[:len(rows)], cfg["domain_k"])
            result[role]["source_reference_mean"] = float(np.mean(list(reference.values())))
            result[role]["source_reference_by_type"] = reference
        dump(out / "spatial_domain.json", result)


def full_mapping(root, record, ck, device="cuda"):
    from sklearn.neighbors import NearestNeighbors
    root, cfg, original = paths(root)
    checkpoint = Path(record["run"]) / f"{ck}.pt"
    out = root / "spatial_full" / record["id"]
    out.mkdir(parents=True, exist_ok=True)
    net, _ = network(checkpoint, device)
    data = original / "data"
    x = np.load(data / "spatial_x.npy", mmap_mode="r")
    obs = pd.read_csv(data / "spatial_obs.csv")
    prediction = predict(net, x, device, batch=1024)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite mapping")
    bank = np.load(root / "prepared/reference_indices.npy")
    z = np.load(data / "source_z.npy", mmap_mode="r")
    distance, neighbors = NearestNeighbors(n_neighbors=15).fit(z[bank]).kneighbors(prediction)
    labels = np.load(root / "noise/spatial_labels.npz")
    np.savez_compressed(out / "mapping.npz", index=np.arange(len(x)), prediction_10d=prediction,
                        neighbor_reference_rows=bank[neighbors], neighbor_distances=distance,
                        provisional_label=labels["label"], provisional_accepted=labels["accepted"])
    obs.to_csv(out / "cells.csv", index=False)
    dump(out / "status.json", dict(status="complete", checkpoint=ck, checkpoint_sha256=digest(checkpoint),
                                   cells_mapped=len(x)))


def selected_checkpoint(record):
    for ck in ("spatial", "target", "best"):
        if (Path(record["run"]) / f"{ck}.pt").exists():
            return ck
    raise FileNotFoundError(record["run"])


def summarize_run(root, record):
    root = Path(root)
    entries = []
    for ck in CHECKPOINTS:
        out = Path(record["evaluation_base"]) / f"{record['evaluation_model']}_seed{record['seed']}_{ck}"
        if not (out / "spatial_domain.json").exists():
            continue
        domain = load(out / "spatial_domain.json")
        metrics = pd.read_csv(out / "metrics.csv")
        spatial = pd.read_csv(out / "spatial_metrics.csv")
        selection = load(out / "selection_score.json") if (out / "selection_score.json").exists() else {}
        for split in ("val", "test"):
            frame = metrics[metrics.split == split]
            row = dict(model=record["model"], family=record["variant"]["family"], seed=record["seed"],
                       checkpoint=ck, split=split, epoch=domain["epoch"] + 1,
                       domain_auc=domain[split]["mean"], domain_auc_nonepi=domain[split]["nonepithelial"],
                       domain_auc_epi=domain[split]["epithelial"],
                       source_reference_auc=domain[split]["source_reference_mean"],
                       clean_gate=selection.get("clean_gate"))
            row["domain_gap"] = row["domain_auc"] - row["source_reference_auc"]
            for key, stress, level in [("clean", "clean", 0), ("half", "thinning", .5), ("quarter", "thinning", .25)]:
                row[key] = float(frame[(frame.stress == stress) & (frame.level == level)].reference_recall.mean())
            row["spatial_heldout"] = float(spatial[spatial.split == split].heldout_partial_spearman.iloc[0])
            row["atlas_distance"] = float(spatial[spatial.split == split].atlas_distance_median.iloc[0])
            row.update({f"auc_{k}": v for k, v in domain[split]["by_type"].items()})
            entries.append(row)
    dump(root / "summaries" / f"{record['id']}.json", entries)


def execute(root, task):
    root = Path(root)
    record = load(root / "tasks.json")[task]
    status = root / "run_status" / f"{record['id']}.json"
    started = time.time()
    try:
        dump(status, dict(status="running", stage="training", started=started))
        run_task(root, task, "train")
        dump(status, dict(status="running", stage="evaluation", started=started))
        run_task(root, task, "evaluate")
        summarize_run(root, record)
        dump(status, dict(status="running", stage="whole_spatial_mapping", started=started))
        full_mapping(root, record, selected_checkpoint(record))
        dump(status, dict(status="complete", seconds=time.time() - started))
    except Exception:
        dump(status, dict(status="failed", traceback=traceback.format_exc(), seconds=time.time() - started))
        raise
    finally:
        summarize_run(root, record)
        report(root)


def figures(root, task):
    from schedule_figures import checkpoint_figures
    root, cfg, original = paths(root)
    record = load(root / "tasks.json")[task]
    status = root / "run_status" / f"{record['id']}.json"
    if not status.exists() or load(status)["status"] != "complete":
        dump(root / "figures" / record["id"] / "status.json", dict(status="skipped", reason="Run incomplete"))
        return
    checkpoint_figures(root, record, selected_checkpoint(record))
    report(root)


def report(root, final=False):
    root, cfg, original = paths(root)
    out = root / "report"
    out.mkdir(exist_ok=True)
    with (root / "report.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tasks = load(root / "tasks.json")
        rows = []
        for path in sorted((root / "summaries").glob("*.json")):
            rows.extend(load(path))
        frame = pd.DataFrame(rows)
        states = []
        for r in tasks:
            p = root / "run_status" / f"{r['id']}.json"
            states.append(dict(id=r["id"], family=r["variant"]["family"], **(load(p) if p.exists() else {"status": "queued"})))
        dump(out / "run_status.json", states)
        counts = pd.Series([s["status"] for s in states]).value_counts().to_dict()
        realism = root / "noise/simulator_realism.csv"
        title = html.escape(cfg["report_title"])
        blocks = [f'<!doctype html><meta charset="utf-8"><title>{title}</title>',
                  '<style>body{font:15px system-ui;max-width:1400px;margin:32px auto;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{padding:4px 6px;border-bottom:1px solid #ddd}img{max-width:100%}</style>',
                  f"<h1>{title}</h1>",
                  "<p>Primary endpoint: embedding domain AUC, the per-type leave-one-out kNN two-sample AUC between mapped spatial cells and true atlas coordinates of the same mapper-free provisional type (0.5 = indistinguishable; collapse also raises it). Spatial validation tiles select checkpoints and configurations; test tiles are reported only. Source reference AUC is the same statistic for predicted held-out scRNA cells, the achievable floor for this mapper. Noise generators are fitted on spatial training tiles only; the mapper never receives spatial inputs. One seed (11); differences below about 0.01 should be treated as noise.</p>",
                  f"<p>Status: {html.escape(str(counts))}</p>",
                  '<p><a href="../snapshot/followup.json">Frozen design</a> · <a href="../jobs.json">Slurm jobs</a> · <a href="run_status.json">Status/failures</a> · <a href="../noise/status.json">Noise fit</a> · <a href="../noise/gene_noise.csv">Gene noise table</a> · <a href="../noise/tuning_grid.csv">Tuning grid</a></p>']
        if realism.exists():
            blocks += ["<h2>Simulator realism (input space, validation tiles)</h2><p>Logistic two-sample AUC between simulated scRNA and real spatial counts, type-balanced; identity retention is the per-cell correlation of type-centered log rates before and after simulation (low = within-type identity erased).</p>",
                       pd.read_csv(realism).sort_values("input_domain_auc").to_html(index=False, float_format=lambda v: f"{v:.3f}")]
        selected = None
        if len(frame):
            frame.to_csv(out / "all_endpoints.csv", index=False)
            pivot = frame[frame.checkpoint == "spatial"].pivot_table(index=["model", "family"], columns="split",
                values=["domain_auc", "domain_auc_nonepi", "domain_auc_epi", "domain_gap", "clean", "half", "spatial_heldout"]).reset_index()
            pivot.columns = ["_".join(c for c in col if c) for col in pivot.columns]
            if realism.exists():
                pivot = pivot.merge(pd.read_csv(realism), on="model", how="left")
            pivot = pivot.sort_values("domain_auc_val")
            pivot.to_csv(out / "leaderboard.csv", index=False)
            gated = frame[(frame.checkpoint == "spatial") & (frame.split == "val") & (frame.clean_gate == True)]
            if len(gated):
                selected = gated.sort_values("domain_auc").iloc[0].replace({np.nan: None}).to_dict()
            dump(out / "selection.json", dict(selected=selected, rule="Lowest spatial-validation embedding domain AUC at the spatial checkpoint among runs passing the source clean gate; never test tiles."))
            blocks += ["<h2>Leaderboard (spatial-selected checkpoints)</h2>", f"<p>Validation-selected: {html.escape(str(selected and selected['model']))}</p>",
                       pivot.to_html(index=False, float_format=lambda v: f"{v:.4f}"),
                       '<p><a href="leaderboard.csv">Leaderboard CSV</a> · <a href="all_endpoints.csv">All checkpoints and splits</a></p>']
            if final:
                publication(out, frame, realism)
                blocks.append('<h2>Summary figure</h2><img src="noise_summary.png"><p><a href="noise_summary.pdf">PDF</a> · <a href="noise_summary.svg">SVG</a></p>')
        blocks.append("<h2>Runs</h2><table><tr><th>Run</th><th>Family</th><th>Status</th><th>Artifacts</th></tr>")
        for r, state in zip(tasks, states):
            rid, links = r["id"], []
            for label, path in [("Learning", f"../runs/{rid}/learning_curve.csv"), ("Config", f"../runs/{rid}/training_config.json"),
                                ("Spatial mapping", f"../spatial_full/{rid}/mapping.npz")]:
                if (out / path).exists():
                    links.append(f'<a href="{path}">{label}</a>')
            for ck in CHECKPOINTS:
                path = f"../evaluations/{rid}_{ck}/spatial_domain.json"
                if (out / path).exists():
                    links.append(f'<a href="{path}">{ck}: domain</a>')
                for p in sorted((root / "figures" / rid / ck).glob("*.png")):
                    links.append(f'<a href="../figures/{rid}/{ck}/{p.name}">{ck}: {p.stem}</a>')
            blocks.append(f'<tr><td>{rid}</td><td>{r["variant"]["family"]}</td><td>{state["status"]}</td><td>{" · ".join(links)}</td></tr>')
        blocks.append("</table>")
        temp = out / "index.html.tmp"
        temp.write_text("\n".join(blocks))
        temp.replace(out / "index.html")
        dump(out / "status.json", dict(updated_unix=time.time(), counts=counts, final_pass=final,
                                       all_runs_complete=counts.get("complete", 0) == len(tasks), selected=selected))


def publication(out, frame, realism):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(control="#555555", m="#0072B2", q="#009E73", t="#D55E00", mix="#CC79A7", emphasis="#E69F00")
    data = frame[frame.checkpoint == "spatial"].pivot_table(index=["model", "family"], columns="split",
                                                             values=["domain_auc", "clean"]).reset_index()
    data.columns = ["_".join(c for c in col if c) for col in data.columns]
    if realism.exists():
        data = data.merge(pd.read_csv(realism), on="model", how="left")
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for _, r in data.iterrows():
        c = colors.get(r.family, "#000000")
        axes[0].scatter(r.get("input_domain_auc", np.nan), r.domain_auc_val, color=c, s=18)
        axes[1].scatter(100 * r.clean_val, r.domain_auc_val, color=c, s=18)
        axes[2].scatter(r.domain_auc_val, r.domain_auc_test, color=c, s=18)
    axes[0].set(xlabel="Simulator input domain AUC (val tiles)", ylabel="Embedding domain AUC (val tiles)", title="Does realistic noise give better mapping?")
    axes[1].set(xlabel="Source clean recall@15, val (%)", ylabel="Embedding domain AUC (val tiles)", title="scRNA fit versus spatial mixing")
    lim = [data[["domain_auc_val", "domain_auc_test"]].min().min() - .01, data[["domain_auc_val", "domain_auc_test"]].max().max() + .01]
    axes[2].plot(lim, lim, color="gray", ls="--", lw=.8)
    axes[2].set(xlabel="Embedding domain AUC, val tiles", ylabel="Embedding domain AUC, test tiles", title="Validation-to-test agreement")
    from matplotlib.lines import Line2D
    axes[2].legend(handles=[Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in colors.items()], fontsize=7)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"noise_summary.{ext}", dpi=350, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["run", "figures", "report"])
    p.add_argument("--root", required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    if a.stage == "run":
        execute(a.root, a.task)
    elif a.stage == "figures":
        figures(a.root, a.task)
    else:
        report(a.root, a.final)
