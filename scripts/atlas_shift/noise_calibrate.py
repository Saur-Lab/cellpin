"""Fit spatial noise tables on spatial training tiles; score simulator realism.

Spatial validation tiles are touched only by the final simulator diagnostic,
never by any fitted parameter. Test tiles are only annotated (mapper-free
prototype labels) for the final embedding domain metric.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from calibrate import annotate
from common import dump, features, load
from noise_models import PER, RealisticAugmenter, sinkhorn


def spatial_labels(px, calibration, margin, chunk=20000):
    prototypes = np.asarray(calibration["prototypes"])
    labels, accepted = [], []
    for start in range(0, len(px), chunk):
        label, ok, _ = annotate(np.asarray(px[start:start + chunk]), prototypes, margin)
        labels.append(label)
        accepted.append(ok)
    return np.concatenate(labels), np.concatenate(accepted)


def rates(x):
    return x / np.maximum(x.sum(1, keepdims=True), 1) * PER


def sorted_reference(values, size, rng):
    take = rng.choice(len(values), size, replace=len(values) < size)
    return np.sort(values[take], axis=0).T.astype(np.float32)  # genes x size


def fit_tables(original, cfg, out):
    data = original / "data"
    calibration = load(original / "calibration/calibration.json")
    base = load(original / "snapshot/config.json")
    rng = np.random.default_rng(cfg["noise_seed"])
    sx, px = np.load(data / "source_x.npy", mmap_mode="r"), np.load(data / "spatial_x.npy", mmap_mode="r")
    so, po = pd.read_csv(data / "source_obs.csv"), pd.read_csv(data / "spatial_obs.csv")
    xy = np.load(data / "spatial_xy.npy", mmap_mode="r")
    names = calibration["labels"]
    L, G = len(names), px.shape[1]
    excluded = {names.index(n) for n in base["calibration_exclude"]}
    label, accepted = spatial_labels(px, calibration, base["annotation_margin"])
    # The mapper-free annotation must reproduce the frozen provisional table.
    frozen = pd.read_csv(original / "calibration/provisional_assignments.csv")
    np.testing.assert_array_equal(label[frozen["index"]], [names.index(n) for n in frozen.label])
    np.testing.assert_array_equal(accepted[frozen["index"]], frozen.accepted.to_numpy())
    np.savez_compressed(out / "spatial_labels.npz", label=label, accepted=accepted, names=np.array(names))
    source_label = so.label.map({n: i for i, n in enumerate(names)}).to_numpy()
    train_tiles = (po.split == "train").to_numpy()
    fit = train_tiles & accepted
    tr = np.flatnonzero(so.split == "train")
    min_cells = cfg["min_type_cells"]
    support = [t for t in range(L) if (fit & (label == t)).sum() >= min_cells]
    nonepi = [t for t in support if t not in excluded]
    report = {"supported_types": [names[t] for t in support], "fit_types": [names[t] for t in nonepi]}

    # Depth: per-type input-panel depth of spatial training cells.
    pooled = np.asarray(px[np.flatnonzero(fit & np.isin(label, nonepi))]).sum(1)
    grid = np.linspace(0, 1, 201)
    depth = np.tile(np.quantile(pooled, grid), (L, 1))
    for t in support:
        depth[t] = np.quantile(np.asarray(px[np.flatnonzero(fit & (label == t))]).sum(1), grid)

    # Gene capture: frozen A4 global factors; type factors on the same convention.
    profiles = np.asarray(calibration["source_profiles"])
    gene_global = np.asarray(calibration["gene_factors"])
    gene_type = np.tile(gene_global, (L, 1))
    gene_type_epi = gene_type.copy()
    for t in support:
        spatial_profile = rates(np.asarray(px[np.flatnonzero(fit & (label == t))])).mean(0) / PER
        ratio = np.log((spatial_profile + 1e-5) / (profiles[t] + 1e-5))
        factor = np.clip(np.exp(ratio - ratio.mean()), *cfg["gene_factor_bounds"])
        gene_type_epi[t] = factor
        if t in nonepi:
            gene_type[t] = factor

    # Source profile bank and spatial adjacency for spillover/merge partners.
    bank = np.zeros((L, cfg["bank_cells"], G), np.float32)
    for t in range(L):
        ids = tr[source_label[tr] == t]
        if len(ids):
            take = rng.choice(ids, cfg["bank_cells"], replace=len(ids) < cfg["bank_cells"])
            bank[t] = rates(np.asarray(sx[np.sort(take)])) / PER
        else:
            bank[t] = profiles[t]
    adjacency = np.zeros((L, L))
    neighbor_profile = np.zeros((len(po), G), np.float32)
    corrected = profiles * gene_global[None]
    corrected /= corrected.sum(1, keepdims=True)
    for tile in sorted(po.loc[train_tiles, "tile"].unique()):
        ids = np.flatnonzero(train_tiles & (po.tile == tile).to_numpy())
        if len(ids) < 8:
            continue
        nbr = NearestNeighbors(n_neighbors=7).fit(xy[ids]).kneighbors(xy[ids], return_distance=False)[:, 1:]
        np.add.at(adjacency, (np.repeat(label[ids], 6), label[ids][nbr].ravel()), 1)
        neighbor_profile[ids] = corrected[label[ids][nbr]].mean(1)
    composition = adjacency.sum(0) / adjacency.sum()
    for t in range(L):
        adjacency[t] = adjacency[t] / adjacency[t].sum() if adjacency[t].sum() >= 50 else composition

    # Background and spillover from genes absent in the cell's own type.
    ambient_profile = rates(np.asarray(px[np.flatnonzero(train_tiles)])).mean(0) / PER
    own, amb, nb, observed = [], [], [], []
    for t in nonepi:
        absent = profiles[t] < cfg["absent_fraction"] * profiles.max(0)
        if absent.sum() < 5:
            continue
        ids = np.flatnonzero(fit & (label == t))
        y = np.asarray(px[ids]).astype(float)
        d = y.sum(1)
        q = profiles[t] * gene_type[t]
        q /= q.sum()
        observed.append(y[:, absent].sum(1))
        own.append(d * q[absent].sum())
        amb.append(d * ambient_profile[absent].sum())
        nb.append(d * neighbor_profile[ids][:, absent].sum(1))
    own, amb, nb, observed = map(np.concatenate, (own, amb, nb, observed))
    (ambient_rate, spill_rate), _ = nnls(np.column_stack([amb, nb]), np.maximum(observed - own, 0))
    residual = np.maximum(observed - own - ambient_rate * amb, 0) / np.maximum(nb, 1e-6)
    heavy = (nb > 1) & (residual > max(3 * spill_rate, .15))
    merge_rate = float(np.clip(heavy.mean(), .01, .2))
    report.update(ambient_rate=float(ambient_rate), spill_rate=float(spill_rate), merge_rate=merge_rate,
                  absent_signal_cells=int(len(observed)))

    tables = dict(labels=np.array(names), depth_quantiles=depth.astype(np.float32),
                  gene_global=gene_global.astype(np.float32), gene_type=gene_type.astype(np.float32),
                  gene_type_epi=gene_type_epi.astype(np.float32), profile_bank=bank,
                  adjacency=adjacency.astype(np.float32), ambient_profile=ambient_profile.astype(np.float32),
                  ambient_rate=np.float32(ambient_rate), spill_rate=np.float32(spill_rate),
                  merge_rate=np.float32(merge_rate), overdispersion=np.zeros(G, np.float32),
                  dropout=np.zeros(G, np.float32))

    # Overdispersion then extra dropout, each matched against simulation by type.
    def simulate(policy, t, n=2000):
        ids = tr[source_label[tr] == t]
        ids = np.sort(rng.choice(ids, min(n, len(ids)), replace=False))
        aug = RealisticAugmenter(policy, Tables(tables), calibration)
        torch.manual_seed(cfg["noise_seed"] + t)
        x = torch.as_tensor(np.asarray(sx[ids]), dtype=torch.float32)
        return aug(x, 1., torch.full((len(ids),), t, dtype=torch.long)).numpy()

    weights = np.array([(fit & (label == t)).sum() for t in nonepi], float)
    cv2s, drops = [], []
    for t in nonepi:
        sim = rates(simulate(dict(family="m", gene="type"), t))
        real = rates(np.asarray(px[np.flatnonzero(fit & (label == t))]))
        mean = real.mean(0)
        excess = real.var(0) - sim.var(0)
        cv2s.append(np.where(mean > .5, np.clip(excess / np.maximum(mean, 1e-6) ** 2, 0, 10), 0))
    tables["overdispersion"] = np.average(cv2s, axis=0, weights=weights).astype(np.float32)
    for t in nonepi:
        sim = simulate(dict(family="m", gene="type", od=1), t)
        real = np.asarray(px[np.flatnonzero(fit & (label == t))])
        detected = (sim > 0).mean(0)
        drops.append(np.where(detected > .02, np.clip(1 - (real > 0).mean(0) / np.maximum(detected, 1e-6), 0, .8), 0))
    tables["dropout"] = np.average(drops, axis=0, weights=weights).astype(np.float32)

    # 1D optimal transport per gene: sorted references of depth-normalized rates.
    size = cfg["quantile_cells"]
    for kind, epi in (("type", False), ("type_epi", True)):
        src, dst = np.zeros((L, G, size), np.float32), np.zeros((L, G, size), np.float32)
        tables[f"quantile_source_{kind}"], tables[f"quantile_spatial_{kind}"] = src, dst
    balanced_source, balanced_spatial = [], []
    per_type = max(size // len(nonepi), 50)
    for t in support:
        s = rates(np.asarray(sx[np.sort(tr[source_label[tr] == t])]))
        p = rates(np.asarray(px[np.flatnonzero(fit & (label == t))]))
        if t in nonepi:
            balanced_source.append(s[rng.choice(len(s), per_type, replace=len(s) < per_type)])
            balanced_spatial.append(p[rng.choice(len(p), per_type, replace=len(p) < per_type)])
        for kind in ("type", "type_epi"):
            if kind == "type" and t not in nonepi:
                continue
            tables[f"quantile_source_{kind}"][t] = sorted_reference(s, size, rng)
            tables[f"quantile_spatial_{kind}"][t] = sorted_reference(p, size, rng)
    tables["quantile_source_global"] = sorted_reference(np.concatenate(balanced_source), size, rng)
    tables["quantile_spatial_global"] = sorted_reference(np.concatenate(balanced_spatial), size, rng)
    for kind in ("type", "type_epi"):
        for t in range(L):
            if not tables[f"quantile_source_{kind}"][t].any():
                tables[f"quantile_source_{kind}"][t] = tables["quantile_source_global"]
                tables[f"quantile_spatial_{kind}"][t] = tables["quantile_spatial_global"]

    # Entropic OT coupling within type; affine rate maps and residual dispersion.
    order = np.random.default_rng(cfg["noise_seed"] + 1).permutation(G)
    halves = (np.sort(order[: G // 2]), np.sort(order[G // 2:]))
    coupling_stats = {}
    for crossfit in (True, False):
        suffix = "type" if crossfit else "type_nocf"
        slope, intercept, cv2 = np.ones((L, G)), np.zeros((L, G)), np.zeros((L, G))
        pooled_moments = []
        for t in nonepi:
            s_ids = tr[source_label[tr] == t]
            s_ids = np.sort(rng.choice(s_ids, min(cfg["ot_cells"], len(s_ids)), replace=False))
            p_ids = np.flatnonzero(fit & (label == t))
            p_ids = np.sort(rng.choice(p_ids, min(cfg["ot_cells"], len(p_ids)), replace=False))
            sr, pr = rates(np.asarray(sx[s_ids])), rates(np.asarray(px[p_ids]))
            sl, pl = np.log1p(sr), np.log1p(pr)
            mu, sd = np.r_[sl, pl].mean(0), np.maximum(np.r_[sl, pl].std(0), 1e-3)
            sl, pl = (sl - mu) / sd, (pl - mu) / sd
            depth_p = np.asarray(px[p_ids]).sum(1)
            plans = []
            for cost_genes, est_genes in ((halves[0], halves[1]), (halves[1], halves[0])) if crossfit else ((np.arange(G), np.arange(G)),):
                cost = torch.cdist(torch.as_tensor(sl[:, cost_genes]), torch.as_tensor(pl[:, cost_genes])) ** 2
                plans.append((sinkhorn(cost.double(), cfg["ot_epsilon"]).numpy(), est_genes))
            moments = np.zeros((6, G))
            for plan, genes in plans:
                plan = plan / plan.sum()
                wx, wy = plan.sum(1), plan.sum(0)
                x, y = sr[:, genes], pr[:, genes]
                moments[0, genes] = wx @ x
                moments[1, genes] = wy @ y
                moments[2, genes] = wx @ x ** 2
                moments[3, genes] = wy @ y ** 2
                moments[4, genes] = ((plan @ y) * x).sum(0)
                moments[5, genes] = wy @ (y / depth_p[:, None] * PER)  # Poisson part, per-1000 units
            pooled_moments.append(moments)
            slope[t], intercept[t], cv2[t] = affine(moments)
            coupling_stats[f"{suffix}:{names[t]}"] = dict(cells_source=len(s_ids), cells_spatial=len(p_ids),
                                                         median_slope=float(np.median(slope[t])))
        glob = affine(np.average(pooled_moments, axis=0, weights=weights))
        for t in range(L):
            if t not in nonepi:
                slope[t], intercept[t], cv2[t] = glob
        tables[f"ot_slope_{suffix}"], tables[f"ot_intercept_{suffix}"] = slope.astype(np.float32), intercept.astype(np.float32)
        tables[f"ot_cv2_{suffix}"] = cv2.astype(np.float32)
        if crossfit:
            tables["ot_slope_global"] = np.tile(glob[0], (L, 1)).astype(np.float32)
            tables["ot_intercept_global"] = np.tile(glob[1], (L, 1)).astype(np.float32)
            tables["ot_cv2_global"] = np.tile(glob[2], (L, 1)).astype(np.float32)
    report["coupling"] = coupling_stats
    np.savez_compressed(out / "noise_tables.npz", **tables)
    pd.DataFrame(dict(gene=load(data / "genes.json")["input"], gene_global=gene_global,
                      overdispersion_cv2=tables["overdispersion"], extra_dropout=tables["dropout"],
                      ambient_profile=ambient_profile)).to_csv(out / "gene_noise.csv", index=False)
    return Tables(tables), report, (label, accepted, source_label)


def affine(m):
    """Coupled-pair regression of spatial rate on scRNA rate, per gene."""
    ex, ey, exx, eyy, exy, poisson = m
    var = np.maximum(exx - ex ** 2, 1e-8)
    slope = np.clip((exy - ex * ey) / var, .05, 20)
    intercept = np.maximum(ey - slope * ex, 0)
    residual = eyy - 2 * slope * exy - 2 * intercept * ey + slope ** 2 * exx + 2 * slope * intercept * ex + intercept ** 2
    excess = np.maximum(residual - poisson, 0)
    cv2 = np.where(ey > .5, np.clip(excess / np.maximum(ey, 1e-6) ** 2, 0, 10), 0)
    return slope, intercept, cv2


class Tables(dict):
    """Dict view with the ``files`` attribute that ``np.load`` archives expose."""

    @property
    def files(self):
        return list(self)


def domain_auc(policy, tables, calibration, cfg, labels, sources, spatial_sets, seed):
    """Type-balanced logistic two-sample AUC: simulated scRNA versus spatial.

    ``spatial_sets`` is a pair of (fit, evaluate) spatial index sets.
    """
    sx, so, px, label = sources
    source_label = so.label.map({n: i for i, n in enumerate(labels)}).to_numpy()
    aug = RealisticAugmenter(policy, tables, calibration)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    f = lambda z: np.column_stack([features(z), np.log1p(z.sum(1)), (z > 0).mean(1)])
    designs, per_type, retention = [], [], {}
    for role, (source_split, spatial_ids) in enumerate(spatial_sets):
        xs, ys, ts = [], [], []
        for t in range(len(labels)):
            pid = spatial_ids[label[spatial_ids] == t]
            sid = np.flatnonzero((so.split == source_split).to_numpy() & (source_label == t))
            n = min(cfg["auc_cells_per_type"], len(pid), len(sid))
            if n < 30:
                continue
            s = np.asarray(sx[np.sort(rng.choice(sid, n, replace=False))]).astype(np.float32)
            sim = aug(torch.as_tensor(s), 1., torch.full((n,), t, dtype=torch.long)).numpy()
            real = np.asarray(px[np.sort(rng.choice(pid, n, replace=False))])
            if role == 1:
                # Identity retained: per-cell correlation of type-centered log rates.
                a, b = np.log1p(rates(s)), np.log1p(rates(sim))
                a, b = a - a.mean(0), b - b.mean(0)
                a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
                r = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8)
                retention[t] = float(np.mean(r))
            xs += [f(sim), f(real)]
            ys += [np.zeros(n), np.ones(n)]
            ts += [np.full(2 * n, t)]
        designs.append((np.concatenate(xs), np.concatenate(ys), np.concatenate(ts)))
    (xa, ya, _), (xb, yb, tb) = designs
    scaler = StandardScaler().fit(xa)
    clf = LogisticRegression(max_iter=1000, C=.1, random_state=seed).fit(scaler.transform(xa), ya)
    score = clf.predict_proba(scaler.transform(xb))[:, 1]
    for t in np.unique(tb):
        mask = tb == t
        per_type.append(dict(type=labels[t], auc=float(roc_auc_score(yb[mask], score[mask])), cells=int(mask.sum()),
                             identity_retention=retention.get(t)))
    return float(roc_auc_score(yb, score)), per_type


def run(root):
    root = Path(root)
    cfg = load(root / "snapshot/followup.json")
    original = Path(cfg["original"])
    out = root / "noise"
    out.mkdir(exist_ok=True)
    if (out / "status.json").exists() and load(out / "status.json")["status"] == "complete":
        print("Noise tables already complete", flush=True)
        return
    dump(out / "status.json", {"status": "running"})
    tables, report, (label, accepted, _) = fit_tables(original, cfg, out)
    data = original / "data"
    calibration = load(original / "calibration/calibration.json")
    sources = (np.load(data / "source_x.npy", mmap_mode="r"), pd.read_csv(data / "source_obs.csv"),
               np.load(data / "spatial_x.npy", mmap_mode="r"), label)
    po = pd.read_csv(data / "spatial_obs.csv")
    names = list(tables["labels"])
    train_tiles = np.flatnonzero((po.split == "train").to_numpy() & accepted)
    # Tuning uses two disjoint groups of spatial training tiles, never validation.
    tiles = sorted(po.iloc[train_tiles].tile.unique())
    group = po.iloc[train_tiles].tile.isin(tiles[::2]).to_numpy()
    tuning_sets = [("train", train_tiles[group]), ("train", train_tiles[~group])]
    grid = []
    for od, ambient, spill in itertools.product(*[cfg["tuning_grid"]] * 3):
        policy = dict(family="m", gene="type", od=od, zi=1, ambient=ambient, spill=spill, merge=1)
        auc, _ = domain_auc(policy, tables, calibration, cfg, names, sources, tuning_sets, cfg["noise_seed"])
        grid.append(dict(od=od, ambient=ambient, spill=spill, train_tile_auc=auc))
        print("tuning", grid[-1], flush=True)
    grid = pd.DataFrame(grid)
    grid.to_csv(out / "tuning_grid.csv", index=False)
    best = grid.sort_values("train_tile_auc").iloc[0]
    tuned = dict(od=float(best.od), ambient=float(best.ambient), spill=float(best.spill))
    dump(out / "tuned.json", tuned)
    # Final realism diagnostic: fit on training tiles, score on validation tiles.
    val_tiles = np.flatnonzero((po.split == "val").to_numpy() & accepted)
    rows, type_rows = [], []
    for variant in cfg["variants"]:
        policy = resolve_policy(variant["noise_policy"], tuned)
        auc, per_type = domain_auc(policy, tables, calibration, cfg, names, sources,
                                   [("train", train_tiles), ("val", val_tiles)], cfg["noise_seed"])
        rows.append(dict(model=variant["name"], input_domain_auc=auc,
                         identity_retention=float(np.mean([r["identity_retention"] for r in per_type]))))
        type_rows += [dict(model=variant["name"], **r) for r in per_type]
        print("simulator", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "simulator_realism.csv", index=False)
    pd.DataFrame(type_rows).to_csv(out / "simulator_realism_by_type.csv", index=False)
    dump(out / "status.json", {"status": "complete", **report, "tuned": tuned,
                               "fit_split": "spatial train tiles only", "validation_use": "realism diagnostic only",
                               "test_use": "mapper-free provisional labels only"})


def resolve_policy(policy, tuned):
    """Replace the literal 'tuned' marker with the frozen tuning result."""
    policy = dict(policy)
    if policy.pop("tuned", False):
        policy.update(tuned)
    if "members" in policy:
        policy["members"] = [resolve_policy(p, tuned) for p in policy["members"]]
    return policy


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    run(p.parse_args().root)
