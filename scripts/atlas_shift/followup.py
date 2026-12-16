"""Run the prespecified source robustness, capped-training, and panel studies."""

from __future__ import annotations

import argparse
import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from common import digest, dump, load
from followup_stress import BankScorer, conditions, corrupt, donor_mean, summarize
from train import make_net, predict, train


def paths(root):
    root = Path(root)
    config = load(root / "snapshot/followup.json")
    return root, config, Path(config["original"])


def read_data(data):
    return (np.load(data / "source_x.npy", mmap_mode="r"), np.load(data / "source_z.npy", mmap_mode="r"),
            pd.read_csv(data / "source_obs.csv"))


def candidate_name(config, cap):
    return f"{config.get('candidate_prefix', 'A2cap')}{cap:g}"


def network(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    net = make_net(checkpoint["config"], checkpoint["n_panel"], checkpoint["emb_dim"]).to(device)
    net.load_state_dict(checkpoint["state_dict"])
    return net.eval(), checkpoint


def scorer(z, obs, ids, bank, device):
    return BankScorer(z[bank], z[ids], obs.iloc[bank].label, obs.iloc[ids].label,
                      obs.iloc[bank].fine_label, obs.iloc[ids].fine_label, device)


class SelectionSuite:
    """Fixed 3,000-cell validation suite, five draws, and a same-seed A0 gate."""

    def __init__(self, original, data, config, seed, device):
        self.x, self.z, self.obs = read_data(data)
        self.ids = np.load(original / f"runs/A0_seed{seed}/validation_indices.npy")
        self.bank = np.load(original / f"runs/A0_seed{seed}/reference_indices.npy")
        self.scorer = scorer(self.z, self.obs, self.ids, self.bank, device)
        self.donors = self.obs.iloc[self.ids].donor_id.to_numpy()
        self.device = device
        baseline, _ = network(original / f"runs/A0_seed{seed}/best.pt", device)
        ox = np.load(original / "data/source_x.npy", mmap_mode="r")
        baseline_pred = predict(baseline, ox[self.ids], device)
        self.baseline = donor_mean(self.scorer.score(baseline_pred)["reference_recall"], self.donors)
        self.tolerance = config["clean_tolerance"]
        del baseline
        self.views = {}
        for retention in config["selection_retentions"]:
            self.views[retention] = [corrupt(self.x[self.ids], None, None, None,
                {"stress": "thinning", "level": retention, "draw": draw}, "selection_val", base=config["corruption_seed"])
                for draw in range(config["draws"])]
        self.best = (-float("inf"), -float("inf"))
        self.target_selection = config.get('target_selection',False)
        self.best_target = (-float('inf'),-float('inf'))

    def __call__(self, net, epoch, clean_pred, ids, bank):
        np.testing.assert_array_equal(ids, self.ids)
        np.testing.assert_array_equal(bank, self.bank)
        clean = donor_mean(self.scorer.score(clean_pred)["reference_recall"], self.donors)
        scores = [clean]
        for views in self.views.values():
            scores.append(float(np.mean([donor_mean(self.scorer.score(predict(net, view, self.device))["reference_recall"], self.donors) for view in views])))
        robust = float(np.mean(scores))
        gate = clean >= self.baseline - self.tolerance
        key = (robust, clean)
        save = gate and key > self.best
        if save:
            self.best = key
        result = {"donor_clean_recall": clean, "robustness_score": robust,
                "baseline_clean_recall": self.baseline, "clean_gate": gate, "save_robust": save}
        if self.target_selection:
            half = scores[1+list(self.views).index(.5)]
            key = (min(clean/.4,half/.3),robust)
            save_target = gate and key > self.best_target
            if save_target:
                self.best_target = key
            result.update(donor_half_recall=half,target_score=key[0],save_target=save_target)
        return result


def prepare(root):
    root, cfg, original = paths(root)
    out = root / "prepared"
    out.mkdir(exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("Preparation is immutable")
    x, z, obs = read_data(original / "data")
    for name, expected in load(original / "data/prepared.json")["artifact_sha256"].items():
        if digest(original / "data" / name) != expected:
            raise RuntimeError(f"Original prepared artifact changed: {name}")
    training = np.flatnonzero(obs.split == "train")
    bank = np.load(original / "runs/A0_seed11/reference_indices.npy")
    manifest = {"original": str(original), "source_data_sha256": load(original / "data/prepared.json"),
                "evaluation": {}, "bank_sha256": digest(original / "runs/A0_seed11/reference_indices.npy"),
                "conditions": list(conditions(cfg["draws"])), "corruption_seed": cfg["corruption_seed"],
                "selection_draw_namespace": "selection_val", "evaluation_draw_namespaces": ["val", "test"],
                "selection_cells": 3000, "interpretation": "Exploratory paired comparisons on previously inspected donor splits."}
    for role in ("val", "test"):
        saved = np.load(original / f"runs/A0_seed11/source_{role}_predictions.npz")
        np.save(out / f"{role}_indices.npy", saved["index"])
        manifest["evaluation"][role] = {"cells": len(saved["index"]), "indices_sha256": digest(out / f"{role}_indices.npy")}
    np.save(out / "reference_indices.npy", bank)
    # Deterministic source-training-only ranking; nested reduced panels.
    variance = np.log1p(x[training]).var(0)
    ranking = np.argsort(-variance, kind="stable")
    genes = load(original / "data/genes.json")
    for size in (100, 200, 351):
        directory = out / f"panel{size}"
        directory.mkdir()
        indices = np.sort(ranking[:size]) if size < 316 else np.arange(351)
        for domain in ("source", "spatial"):
            counts = np.load(original / f"data/{domain}_x.npy", mmap_mode="r")
            if size == 351:
                counts = np.concatenate([counts, np.load(original / f"data/{domain}_heldout.npy", mmap_mode="r")], axis=1)
            np.save(directory / f"{domain}_x.npy", counts[:, indices])
        for name in ("source_z.npy", "source_obs.csv", "spatial_obs.csv"):
            (directory / name).symlink_to(original / "data" / name)
        ordered = genes["input"] + (genes["heldout"] if size == 351 else [])
        dump(directory / "genes.json", {"input": [ordered[i] for i in indices], "heldout": [] if size == 351 else genes["heldout"]})
        dump(directory / "panel.json", {"size": size, "parent_indices": indices.tolist(),
             "selection": "Highest source-training log1p variance; nested 100/200 within original 316; 351 appends original held-out genes.",
             "spatial_heldout_validation_available": size != 351})
    manifest["prepared_files_sha256"] = {str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file() and not p.is_symlink()}
    dump(out / "manifest.json", manifest)
    print("Prepared frozen cohorts and nested panels", flush=True)


def ridge(root, device):
    root, cfg, original = paths(root)
    out = root / "ridge"
    out.mkdir(exist_ok=True)
    x, z, obs = read_data(original / "data")
    tr = np.flatnonzero(obs.split == "train")
    vi = np.load(original / "runs/A0_seed11/validation_indices.npy")
    bank = np.load(root / "prepared/reference_indices.npy")
    tx = np.log1p(x[tr])
    mean, std = tx.mean(0), np.maximum(tx.std(0), 1e-6)
    tx = (tx-mean)/std
    vx = (np.log1p(x[vi])-mean)/std
    score = scorer(z, obs, vi, bank, device)
    candidates, best = [], (-float("inf"), None)
    for alpha in cfg["ridge_alphas"]:
        model = Ridge(alpha=alpha).fit(tx, z[tr])
        recall = donor_mean(score.score(model.predict(vx))["reference_recall"], obs.iloc[vi].donor_id)
        candidates.append({"alpha": alpha, "donor_clean_recall": recall})
        if recall > best[0]:
            best = (recall, model)
    with open(out / "model.pkl", "wb") as f:
        pickle.dump({"model": best[1], "mean": mean, "std": std}, f)
    dump(out / "status.json", {"status": "complete", "selected_alpha": best[1].alpha, "validation": candidates})
    print("Ridge", load(out / "status.json"), flush=True)


def train_task(root, task, device, panels=False):
    root, cfg, original = paths(root)
    if panels:
        size, seed = cfg["panels"][task//len(cfg["seeds"])], cfg["seeds"][task%len(cfg["seeds"])]
        policy = load(root / "selection.json")
        cap, arm = policy["augmentation_cap"], policy["arm"]
        name, data = f"panel{size}_seed{seed}", root / f"prepared/panel{size}"
    else:
        cap, seed = cfg["caps"][task//len(cfg["seeds"])], cfg["seeds"][task%len(cfg["seeds"])]
        arm, name, data = "A2", f"{candidate_name(cfg, cap)}_seed{seed}", original / "data"
    c = load(original / "snapshot/config.json")
    c["augmentation_cap"] = cap
    c["view_mode"] = cfg.get("view_mode", "clean_corrupted")
    out = root / "runs" / name
    hook = SelectionSuite(original, data, cfg, seed, device)
    train(c, data, original / "calibration/calibration.json", out, arm, seed, device, validation_hook=hook)
    status = load(out / "status.json")
    status.update(robust_checkpoint_available=(out / "robust.pt").exists(),
                  clean_gate_baseline=hook.baseline, augmentation_cap=cap)
    dump(out / "status.json", status)


def model_list(root, original, seed, panels):
    cfg = load(root / "snapshot/followup.json")
    if panels:
        for size in cfg["panels"]:
            for checkpoint in ("best", "robust", "last"):
                path = root / f"runs/panel{size}_seed{seed}/{checkpoint}.pt"
                if path.exists():
                    yield f"panel{size}", checkpoint, path, root / f"prepared/panel{size}"
        return
    for arm in ("A0", "A1", "A2", "A3", "A4", "A5"):
        for checkpoint in ("best", "last"):
            yield arm, checkpoint, original / f"runs/{arm}_seed{seed}/{checkpoint}.pt", original / "data"
    for cap in cfg["caps"]:
        name = candidate_name(cfg, cap)
        for checkpoint in ("best", "robust", "last"):
            path = root / f"runs/{name}_seed{seed}/{checkpoint}.pt"
            if path.exists():
                yield name, checkpoint, path, original / "data"
    yield "untrained", "initial", root / f"control/untrained_seed{seed}.pt", original / "data"
    if seed == 11:
        yield "ridge", "selected", root / "ridge/model.pkl", original / "data"


def evaluate_model(root, model_name, which, path, data, seed, device, panels=False):
    root, cfg, original = paths(root)
    out = root / ("panel_evaluations" if panels else "evaluations") / f"{model_name}_seed{seed}_{which}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists() and load(out / "status.json")["status"] == "complete":
        print("Already complete", out.name, flush=True)
        return
    dump(out / "status.json", {"status": "running", "checkpoint_sha256": digest(path)})
    if model_name == "ridge":
        with open(path, "rb") as f:
            fitted = pickle.load(f)
        infer = lambda values: fitted["model"].predict((np.log1p(values)-fitted["mean"])/fitted["std"])
        epoch = None
    else:
        net, ckpt = network(path, device)
        infer = lambda values: predict(net, values, device)
        epoch = ckpt["epoch"]
    x, z, obs = read_data(data)
    training = np.flatnonzero(obs.split == "train")
    tx, tl = x[training], obs.iloc[training].label.to_numpy()
    bank = np.load(root / "prepared/reference_indices.npy")
    calibration = load(original / "calibration/calibration.json")
    base = {"model": model_name, "seed": seed, "checkpoint": which, "epoch": epoch, "panel": x.shape[1],
            "view_mode": "not_applicable" if model_name in ("ridge", "untrained") else ckpt["config"].get("view_mode", "two_corrupted")}
    records, groups = [], []
    # Save the exact source-validation selection score for comparable old and new models.
    if not panels and model_name in ["A0", "A2"]+[candidate_name(cfg, cap) for cap in cfg["caps"]]+cfg.get("selection_models", []):
        suite = SelectionSuite(original, data, cfg, seed, device)
        selected = suite(net, epoch, infer(x[suite.ids]), suite.ids, suite.bank)
        selected.pop("save_robust")
        selected.pop('save_target',None)
        dump(out / "selection_score.json", {**base, **selected})
        del suite
    for role in ("val", "test"):
        ids = np.load(root / f"prepared/{role}_indices.npy")
        selected_obs = obs.iloc[ids]
        target, clean = z[ids], np.asarray(x[ids])
        clean_pred = infer(clean)
        score = scorer(z, obs, ids, bank, device)
        donors = selected_obs.donor_id.to_numpy()
        labels = selected_obs.label.to_numpy()
        quartiles = np.asarray(pd.qcut(np.load(original / "data/source_x.npy", mmap_mode="r")[ids].sum(1), 4, labels=False, duplicates="drop"))
        clean_recall = donor_mean(score.score(clean_pred)["reference_recall"], donors)
        all_conditions = list(conditions(cfg["draws"]))
        if panels:
            # A5 calibration is defined on the original 316 genes only.
            all_conditions = [c for c in all_conditions if c["stress"] != "matched_A5"]
        for number, condition in enumerate(all_conditions):
            tag = f"{role}_{condition['stress']}_{condition['level']:g}_{condition['draw']}"
            artifact = out / f"{tag}.npz"
            if artifact.exists():
                saved = np.load(artifact)
                pred, values_zero = saved["prediction"], saved["zero_count"]
                cells = {key: saved[key] for key in ("reference_recall", "local_error", "local_drift", "coarse_agreement", "fine_agreement", "failed", "atlas_distance")}
            else:
                values = corrupt(clean, labels, tx, tl, condition, role, calibration, cfg["corruption_seed"])
                pred = clean_pred if condition["stress"] == "clean" else infer(values)
                values_zero = values.sum(1) == 0
                cells = score.score(pred, clean_pred)
                np.savez_compressed(artifact, index=ids, prediction=pred, zero_count=values_zero, **cells)
            row = {**base, "split": role, **condition, **summarize(cells, pred, target, donors),
                   "zero_count_fraction": float(values_zero.mean())}
            row["recall_retained"] = row["reference_recall"]/clean_recall if clean_recall else float("nan")
            records.append(row)
            strata = {"donor_id": donors, "label": labels, "fine_label": selected_obs.fine_label.to_numpy(),
                      "study": selected_obs.study.to_numpy(), "depth_quartile": quartiles.astype(str)}
            for key, column in strata.items():
                for value in np.unique(column):
                    mask = column == value
                    groups.append({**base, "split": role, **condition, "group_key": key, "group": value,
                        **summarize({k: v[mask] for k, v in cells.items()}, pred[mask], target[mask], donors[mask]),
                        "zero_count_fraction": float(values_zero[mask].mean())})
            if number % 10 == 0:
                pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
                dump(out / "status.json", {"status": "running", "split": role, "condition": number+1, "conditions_per_split": len(all_conditions)})
                print(out.name, role, number+1, "/", len(all_conditions), flush=True)
        del score
    pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(groups).to_csv(out / "groups.csv", index=False)
    # Real spatial evaluation is secondary and never used for model selection.
    from evaluate import gene_scores
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(z[bank])
    px = np.load(data / "spatial_x.npy", mmap_mode="r")
    spatial_records = []
    for role in ("val", "test"):
        ids = np.load(original / f"runs/A0_seed11/spatial_{role}_predictions.npz")["index"]
        pred = infer(px[ids])
        distance, neighbors = nn.kneighbors(pred)
        row = {**base, "split": role, "atlas_distance_median": float(np.median(distance[:, 0])), "n": len(ids)}
        if x.shape[1] != 351:
            sx0 = np.load(original / "data/source_x.npy", mmap_mode="r")
            px0 = np.load(original / "data/spatial_x.npy", mmap_mode="r")
            sh = np.load(original / "data/source_heldout.npy", mmap_mode="r")[bank]
            ph = np.load(original / "data/spatial_heldout.npy", mmap_mode="r")[ids]
            expected = np.log1p(100*sh/np.maximum(sx0[bank].sum(1, keepdims=True), 1))[neighbors].mean(1)
            observed = np.log1p(100*ph/np.maximum(px0[ids].sum(1, keepdims=True), 1))
            gs = gene_scores(observed, expected, px0[ids].sum(1))
            row["heldout_partial_spearman"] = float(np.nanmedian([s[2] for s in gs]))
            pd.DataFrame(gs, columns=["gene_index", "spearman", "partial_spearman"]).to_csv(out / f"spatial_{role}_genes.csv", index=False)
        spatial_records.append(row)
        np.savez_compressed(out / f"spatial_{role}_predictions.npz", index=ids, prediction=pred)
    pd.DataFrame(spatial_records).to_csv(out / "spatial_metrics.csv", index=False)
    dump(out / "status.json", {"status": "complete", "checkpoint_sha256": digest(path), "conditions": len(records),
                              "no_spatial_ground_truth_claimed": True, "panel": x.shape[1]})


def evaluate_task(root, task, device, panels=False):
    root, cfg, original = paths(root)
    seed = cfg["seeds"][task]
    for name, which, path, data in model_list(root, original, seed, panels):
        evaluate_model(root, name, which, path, data, seed, device, panels)


def select(root):
    root, cfg, original = paths(root)
    scores = pd.DataFrame([load(p) for p in (root / "evaluations").glob("*/selection_score.json")])
    scores.to_csv(root / "selection_candidates.csv", index=False)
    candidates = []
    for (model, checkpoint), rows in scores.groupby(["model", "checkpoint"]):
        if cfg.get("view_mode") == "clean_corrupted" and model not in ["A0"]+[candidate_name(cfg, cap) for cap in cfg["caps"]]:
            continue  # Historical two-corrupted arms remain comparisons, not the new panel policy.
        if len(rows) == len(cfg["seeds"]) and rows.clean_gate.all():
            candidates.append({"model": model, "checkpoint": checkpoint, "score": float(rows.robustness_score.mean()),
                               "clean": float(rows.donor_clean_recall.mean())})
    if not candidates:
        raise RuntimeError("No model passed the frozen clean gate; investigate without relaxing it")
    winner = max(candidates, key=lambda x: (x["score"], x["clean"]))
    model = winner["model"]
    cap = next((cap for cap in cfg["caps"] if candidate_name(cfg, cap) == model), 1.)
    dump(root / "selection.json", {**winner, "arm": "A0" if model == "A0" else "A2", "augmentation_cap": cap,
         "selection_split": "source validation only", "gate": cfg["clean_tolerance"],
         "view_mode": cfg.get("view_mode", "clean_corrupted"),
         "scope": "Validation-selected policy for panel experiment; not a confirmatory biological promotion."})
    print("Selected panel training policy", winner, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "ridge", "evaluate_existing", "train", "evaluate", "select", "panel_train", "panel_evaluate"])
    p.add_argument("--root", required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.stage == "prepare": prepare(args.root)
    elif args.stage == "ridge": ridge(args.root, args.device)
    elif args.stage == "select": select(args.root)
    elif args.stage in ("train", "panel_train"): train_task(args.root, args.task, args.device, args.stage == "panel_train")
    else: evaluate_task(args.root, args.task, args.device, args.stage == "panel_evaluate")
