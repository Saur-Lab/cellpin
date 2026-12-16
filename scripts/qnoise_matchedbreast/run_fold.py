"""CellPin with and without spatial quantile-map noise on one MatchedBreast fold.

Reuses the prepared gene-holdout folds and the CellPin configuration of
``run_5_fold_extended.py`` so the only difference between arms is the panel
noise. Noise maps are fitted from scRNA panel counts and spatial panel
(training-gene) counts only; held-out genes are never read before evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import pytorch_lightning as pl
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from torch.utils.data import DataLoader

import cellpin
import cellpin.pp
from cellpin.models import CellPin
from cellpin.models.spatial_noise import _features, fit_quantile_noise

sys.path.insert(0, "/home/philipp.putze/github_repos/cellpin_reproducibility_clean/benchmark/scripts")
from run_cellpin_holdout import compute_metrics  # noqa: E402

BENCH = Path("/data/philipp/cellpin_5fold/experiments/MatchedBreast_5fold")
ARMS = {"baseline": None, "q_global": 0, "q_cluster": 12}

# Identical to run_cellpin_fold() in run_5_fold_extended.py (n_latent=192, encoder_layers=16).
CONFIG = {
    "n_latent": 192, "latent_distribution": "normal", "n_hidden": 1024, "encoder_layers": 16,
    "encoder_dropout": 0.2, "drop_path_rate": 0.15, "ffn_expansion": 2, "layer_scale_init": 0.0014,
    "decoder_layers": 2, "reconstruction_loss": "nb", "dispersion": "gene", "log_variational": True,
    "use_panel_only": True, "encoder_noise_std": 0.1, "panel_mixup_alpha": 0.1,
    "poisson_resample_rate": 0.1, "lambda_recon": 1.17, "kl_weight": 0.08, "kl_warmup_epochs": 20,
    "lambda_inv": 20, "lambda_snn": 0.085, "lambda_pearson": 0.05, "reconstruct_panel": True,
    "distillation_mode": "mse", "snn_temperature_init": 0.173, "exclude_panel": False,
    "gradient_clip_val": 0.5, "lr": 0.00021, "weight_decay": 1.3e-06,
}


def counts(adata, genes):
    x = adata[:, genes].layers["counts"]
    return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float32)


def realism_auc(sim, spatial, seed, n=4000):
    """Balanced 5-fold logistic AUC, simulated scRNA vs spatial panel (0.5 = indistinguishable)."""
    rng = np.random.default_rng(seed)
    a = sim[rng.choice(len(sim), min(n, len(sim)), replace=False)]
    b = spatial[rng.choice(len(spatial), min(n, len(spatial)), replace=False)]
    x = np.concatenate([_features(a), _features(b)])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    clf = LogisticRegression(C=0.1, max_iter=2000)
    return float(cross_val_score(clf, x, y, cv=5, scoring="roc_auc").mean())


def main(args):
    out = Path(args.out) / args.arm / f"fold_{args.fold:02d}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics_per_gene.csv").exists():
        print(f"Done already: {out}")
        return
    d = BENCH / f"fold_{args.fold:02d}" / "prepared_input"
    test_genes = [g for g in (d / "test_genes.txt").read_text().splitlines() if g.strip()]
    adata_sc = ad.read_h5ad(d / "adata_sc_prepared.h5ad")
    adata_sp = ad.read_h5ad(d / "adata_sp_prepared.h5ad")
    adata_st = ad.read_h5ad(d / "adata_st_panel_train_genes.h5ad")
    if set(test_genes) & set(adata_sp.var_names):
        raise RuntimeError("Held-out genes present in spatial input")

    sc_dataset, _ = cellpin.pp.setup_data(sc_adata=adata_sc, st_adata=adata_st, gene_symbols=None, layer="counts")
    panel = list(sc_dataset.panel_genes)
    if set(panel) & set(test_genes):
        raise RuntimeError("Held-out genes in training panel")
    source, spatial = counts(adata_sc, panel), counts(adata_sp, panel)

    info = dict(fold=args.fold, arm=args.arm, seed=args.seed, panel_genes=len(panel), test_genes=len(test_genes),
                realism_auc_clean=realism_auc(source, spatial, args.seed))
    k = ARMS[args.arm]
    pl.seed_everything(args.seed, workers=True)
    model = CellPin(sc_dataset=sc_dataset, config=CONFIG)
    if k is not None:
        noise = fit_quantile_noise(source, spatial, n_clusters=k, seed=args.seed)
        sim = np.concatenate([noise(torch.from_numpy(source[i:i + 4096])).numpy() for i in range(0, len(source), 4096)])
        info.update(noise=noise.report, realism_auc_noised=realism_auc(sim, spatial, args.seed))
        model.set_panel_noise(noise)
    print(json.dumps(info, indent=1))

    start = time.time()
    model.fit(sc_dataset, pretrain_epochs=50, train_epochs=60)
    info["train_seconds"] = time.time() - start

    infer_dataset, _ = cellpin.pp.setup_data(sc_adata=adata_sp, st_adata=adata_sp, gene_symbols=None, layer="counts")
    if list(infer_dataset.panel_genes) != panel:
        raise RuntimeError("Inference panel order differs from training panel")
    dl = DataLoader(infer_dataset, batch_size=512, shuffle=False, num_workers=args.workers)
    imputed = model.impute(dl, obs_adata=adata_sp)
    x = imputed.layers["imputed"]
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    idx = {g: i for i, g in enumerate(imputed.var_names)}
    pred = pd.DataFrame({g: x[:, idx[g]] for g in test_genes if g in idx})
    pred.to_csv(out / "CellPin_impute.csv")

    truth = pd.read_csv(d / "Spatial_test_spots_x_genes.tsv", sep="\t")
    genes = [g for g in test_genes if g in truth.columns and g in pred.columns]
    n = min(len(truth), len(pred))
    metrics = compute_metrics(truth[genes].iloc[:n], pred[genes].iloc[:n])
    metrics = metrics.assign(fold=args.fold, arm=args.arm, seed=args.seed)
    info["mean_pearson"] = float(metrics.Pearson.mean())
    (out / "info.json").write_text(json.dumps(info, indent=1))
    metrics.to_csv(out / "metrics_per_gene.csv", index=False)
    print(f"[{args.arm} fold {args.fold}] mean Pearson {info['mean_pearson']:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--arm", choices=list(ARMS), required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="/data/philipp/match_emb/cellpin-qnoise-matchedbreast-20261006")
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args())
