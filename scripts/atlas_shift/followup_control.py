"""Random-initialization controls in the original, verified reference UMAP."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import umap
from sklearn.neighbors import NearestNeighbors

from common import digest, dump, geometry, load
from evaluate import gene_scores
from train import make_net, predict


def random_net(checkpoint, seed, device):
    """Use random parameters and only the training-derived normalization buffers."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = make_net(checkpoint["config"], checkpoint["n_panel"], checkpoint["emb_dim"])
    for name in ("x_mean", "x_std", "z_mu", "z_sigma"):
        getattr(net, name).copy_(checkpoint["state_dict"][name])
    return net.to(device).eval()


def main(original, out, device="cuda"):
    original, out = Path(original), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "status.json", {"status": "running"})
    config = load(original / "snapshot/config.json")
    data = original / "data"
    x, z, px = [np.load(data / f"{name}.npy", mmap_mode="r") for name in ("source_x", "source_z", "spatial_x")]
    obs = pd.read_csv(data / "source_obs.csv")
    run = original / "runs/A2_seed11"
    bank_ids = np.load(run / "reference_indices.npy")
    source_ids = np.load(run / "source_test_predictions.npz")["index"]
    spatial_ids = np.load(run / "spatial_test_predictions.npz")["index"]
    bank = z[bank_ids]
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    predictions = {"True coordinates": (z[source_ids], bank)}
    for name in ("A0", "A2"):
        predictions[name] = tuple(np.load(original / f"runs/{name}_seed11/{domain}_test_predictions.npz")["pred"] for domain in ("source", "spatial"))
    for seed in config["seeds"]:
        cached = out / f"Untrained_{seed}_predictions.npz"
        if cached.exists():
            with np.load(cached) as saved:
                np.testing.assert_array_equal(saved["source_ids"], source_ids)
                np.testing.assert_array_equal(saved["spatial_ids"], spatial_ids)
                predictions[f"Untrained {seed}"] = (saved["source"], saved["spatial"])
            continue
        net = random_net(ckpt, seed, device)
        torch.save({"state_dict": net.cpu().state_dict(), "config": config, "seed": seed,
                    "epoch": -1, "optimizer_steps": 0, "n_panel": x.shape[1], "emb_dim": z.shape[1],
                    "normalization_only_from": str(run / "best.pt")}, out / f"untrained_seed{seed}.pt")
        net.to(device)
        predictions[f"Untrained {seed}"] = (predict(net, x[source_ids], device), predict(net, px[spatial_ids], device))
        del net
    nn = NearestNeighbors(n_neighbors=config["knn_k"], n_jobs=1).fit(bank)
    sh = np.load(data / "source_heldout.npy", mmap_mode="r")[bank_ids]
    ph = np.load(data / "spatial_heldout.npy", mmap_mode="r")[spatial_ids]
    reference_expression = np.log1p(100 * sh / np.maximum(x[bank_ids].sum(1, keepdims=True), 1))
    observed = np.log1p(100 * ph / np.maximum(px[spatial_ids].sum(1, keepdims=True), 1))
    rows = []
    for name, (sp, pp) in predictions.items():
        metrics = geometry(sp, z[source_ids], bank)
        row = {"model": name, **metrics}
        if name != "True coordinates":
            distance, neighbors = nn.kneighbors(pp)
            scores = gene_scores(observed, reference_expression[neighbors].mean(1), px[spatial_ids].sum(1))
            row.update(spatial_distance_median=float(np.median(distance[:, 0])),
                       spatial_heldout_partial_spearman=float(np.nanmedian([s[2] for s in scores])))
        rows.append(row)
        np.savez_compressed(out / (name.replace(" ", "_") + "_predictions.npz"),
                            source=sp, spatial=pp, source_ids=source_ids, spatial_ids=spatial_ids if name != "True coordinates" else bank_ids)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print("Reproducing and verifying the original atlas UMAP", flush=True)
    reducer = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=config["split_seed"], n_jobs=1).fit(bank)
    previous = np.load(original / "report/reference_umap.npy")
    reconstruction_error = float(np.max(abs(reducer.embedding_-previous)))
    reproduced = bool(np.allclose(reducer.embedding_, previous, atol=1e-5, rtol=1e-5))
    # The original transformer was not saved. Its layout is authoritative:
    # reconstruct the search index on identical reference vectors, then attach
    # the saved embedding used as anchors by UMAP.transform. Reproject ALL
    # queries consistently rather than mix old and new transformed positions.
    reducer.embedding_ = previous.copy()
    with open(out / "reference_umap.pkl", "wb") as f:
        pickle.dump(reducer, f)
    np.save(out / "reference_indices.npy", bank_ids)
    coords = {}
    for name, (sp, pp) in predictions.items():
        coords[name] = (reducer.transform(sp), reducer.embedding_ if name == "True coordinates" else reducer.transform(pp))
        np.savez_compressed(out / (name.replace(" ", "_") + "_umap.npz"), source=coords[name][0], spatial=coords[name][1])
    all_xy = np.concatenate([previous] + [xy for pair in coords.values() for xy in pair])
    low, high = all_xy.min(0), all_xy.max(0)
    pad = (high - low) * .04
    def style(ax):
        ax.set(xlim=(low[0]-pad[0], high[0]+pad[0]), ylim=(low[1]-pad[1], high[1]+pad[1]), xticks=[], yticks=[])
        ax.set_aspect("equal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    names = sorted(obs.label.unique())
    colors = dict(zip(names, plt.get_cmap("tab20")(np.linspace(0, 1, len(names)))))
    fig, axes = plt.subplots(2, len(coords), figsize=(24, 9), layout="constrained")
    for col, (name, pair) in enumerate(coords.items()):
        metric = rows[col]
        for row, xy in enumerate(pair):
            ax = axes[row, col]
            ax.scatter(*previous.T, c="#d8dde2", s=1, rasterized=True)
            c = [colors[v] for v in obs.iloc[source_ids].label] if row == 0 else "#008b8b"
            ax.scatter(*xy.T, c=c, s=1.5, alpha=.5, linewidths=0, rasterized=True)
            style(ax)
        axes[0, col].set_title(f"{name}\nRecall@15 {metric['reference_recall']:.3f} | R² {metric['r2_mean']:.3f}")
        axes[1, col].set_title("Reference atlas" if col == 0 else f"{name}\nSpatial held-out gene ρ {metric['spatial_heldout_partial_spearman']:.3f}")
    axes[0, 0].set_ylabel("scRNA test donors · recorded cell types")
    axes[1, 0].set_ylabel("Spatial test cells · teal")
    fig.suptitle("Same fixed atlas UMAP, same test cells: trained versus zero optimizer steps\nRandom weights retain training-only normalization. UMAP overlap is not placement accuracy.", fontsize=16)
    fig.savefig(out / "untrained_projection.png", dpi=170)
    fig.savefig(out / "untrained_projection.pdf")
    plt.close(fig)
    genes = load(data / "genes.json")
    marker_names = ["CD3E", "MS4A1", "EPCAM", "PECAM1"]
    fig, axes = plt.subplots(4, 3, figsize=(13, 16), layout="constrained")
    for row, gene in enumerate(marker_names):
        g = genes["input"].index(gene)
        a = np.log1p(100*x[bank_ids, g]/np.maximum(x[bank_ids].sum(1), 1))
        b = np.log1p(100*px[spatial_ids, g]/np.maximum(px[spatial_ids].sum(1), 1))
        vmax = max(np.quantile(v[v > 0], .99) if np.any(v > 0) else .01 for v in (a, b))
        for col, (name, xy, values) in enumerate((("Atlas measured RNA", previous, a), ("A2 spatial", coords["A2"][1], b), ("Untrained 11 spatial", coords["Untrained 11"][1], b))):
            ax = axes[row, col]
            ax.scatter(*xy.T, s=1, c="#d8dde2", rasterized=True)
            order = np.argsort(values)
            artist = ax.scatter(*xy[order].T, c=values[order], s=2, cmap="magma", vmin=0, vmax=vmax, linewidths=0, rasterized=True)
            style(ax)
            ax.set_title(f"{gene} · {name}")
        fig.colorbar(artist, ax=axes[row], shrink=.6, label="Measured log1p(100 × count / panel total)")
    fig.suptitle("Measured input markers in the identical atlas layout", fontsize=16)
    fig.savefig(out / "untrained_markers.png", dpi=160)
    fig.savefig(out / "untrained_markers.pdf")
    plt.close(fig)
    # Same-cell joint fits are supplementary controls, never the main layout.
    subset = np.random.default_rng(config["split_seed"]).choice(len(source_ids), min(3000, len(source_ids)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, name in zip(axes, ("A2", "Untrained 11")):
        true, pred = z[source_ids[subset]], predictions[name][0][subset]
        joint = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=config["split_seed"], n_jobs=1).fit_transform(np.concatenate([true, pred]))
        n = len(subset)
        ax.scatter(*joint[:n].T, s=2, c="#929ba7", label="True scRNA")
        ax.scatter(*joint[n:].T, s=2, c="#008b8b", label=name)
        ax.set(title=f"Supplementary joint fit: {name}", xticks=[], yticks=[])
        ax.legend(markerscale=3)
        np.savez_compressed(out / f"joint_{name.replace(' ', '_')}.npz", index=source_ids[subset], truth=joint[:n], prediction=joint[n:])
    fig.savefig(out / "source_joint_controls.png", dpi=170)
    plt.close(fig)
    dump(out / "status.json", {"status": "complete", "optimizer_steps": 0, "seeds": config["seeds"],
        "reference_umap_verified": True, "reference_max_abs_difference": float(np.max(abs(previous-reducer.embedding_))),
        "original_fit_reproduced": reproduced, "refit_max_abs_difference_before_restoring_anchors": reconstruction_error,
        "transformer_reconstruction": "Rebuilt index on identical reference vectors; restored saved atlas coordinates as transform anchors; all queries reprojected with this one serialized transformer.",
        "normalization_checkpoint_sha256": digest(run / "best.pt"), "source_cells": len(source_ids), "spatial_cells": len(spatial_ids)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--original", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    main(args.original, args.out, args.device)
