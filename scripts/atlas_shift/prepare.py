"""Freeze raw-count inputs, gene holdout, donor splits, and spatial blocks."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import balanced_cap, check_counts, digest, dump, genes, group_split, load, observations, read_rows, strings


def spatial_split(xy, grid, border_fraction, rng):
    span = np.maximum(np.ptp(xy, axis=0), 1)
    position = (xy - xy.min(0)) / span * grid
    tile_xy = np.minimum(position.astype(int), grid - 1)
    tiles = np.array([f"{a}_{b}" for a, b in tile_xy])
    mapping = group_split(tiles, rng)
    split = np.array([mapping[t] for t in tiles], dtype=object)
    fractional = position - np.floor(position)
    # Remove borders of all tiles: no nearest-neighbor graph crosses a split.
    border = ((fractional < border_fraction) | (fractional > 1 - border_fraction)).any(1)
    split[border] = "buffer"
    return tiles, split, mapping


def prepare(config, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "prepared.json").exists():
        raise FileExistsError("Prepared data already exist; use a fresh run directory")
    rng = np.random.default_rng(config["split_seed"])
    with h5py.File(config["source"]) as sf, h5py.File(config["spatial"]) as pf:
        source_genes = strings(sf["var"][config["source_gene_key"]])
        spatial_genes = genes(pf)
        if len(set(source_genes)) != len(source_genes) or len(set(spatial_genes)) != len(spatial_genes):
            raise ValueError("Duplicate gene symbols must be resolved explicitly")
        shared = np.array([g for g in source_genes if g in set(spatial_genes)])
        nheld = max(1, round(len(shared) * config["heldout_gene_fraction"]))
        holdout = set(rng.choice(shared, nheld, replace=False))
        panel = [g for g in shared if g not in holdout]
        ordered = panel + [g for g in shared if g in holdout]
        dump(
            out / "genes.json",
            {
                "input": panel,
                "heldout": ordered[len(panel) :],
                "spatial_missing_from_atlas": sorted(set(spatial_genes) - set(shared)),
            },
        )
        smap, pmap = {g: i for i, g in enumerate(source_genes)}, {g: i for i, g in enumerate(spatial_genes)}
        keys = ["donor_id", "sample", "study", "assay", "disease", config["source_label"], config["source_fine_label"]]
        obs = observations(sf, keys).rename(
            columns={config["source_label"]: "label", config["source_fine_label"]: "fine_label"}
        )
        obs["cell_id"] = strings(sf["obs"][sf["obs"].attrs.get("_index", "_index")])
        obs["row"] = np.arange(len(obs))
        eligible = obs[obs.assay.str.startswith(config["source_assay_prefix"])].copy()
        eligible = eligible[~eligible.donor_id.isin(["nan", "unknown", ""])]
        # Stratify donor assignment by study and predominant disease; no cell labels
        # or expression outcomes are consulted for assigning a donor.
        donors = eligible.groupby("donor_id", observed=True).agg(
            study=("study", "first"), disease=("disease", lambda x: x.mode().iloc[0])
        )
        split_map = {}
        for _, part in donors.groupby(["study", "disease"], observed=True, sort=True):
            if len(part) >= 5:
                split_map.update(group_split(part.index, rng))
        leftovers = set(donors.index) - set(split_map)
        if leftovers:
            split_map.update(group_split(leftovers, rng))
        selected = balanced_cap(eligible, "donor_id", config["source_cells_per_donor"], rng)
        if len(selected) > config["source_max_cells"]:
            selected = np.sort(rng.choice(selected, config["source_max_cells"], replace=False))
        source_x = read_rows(sf["layers"][config["source_layer"]], selected, [smap[g] for g in ordered])
        source_z = sf["obsm"][config["atlas_key"]][selected]
        source_obs = obs.loc[selected].copy().reset_index(drop=True)
        source_obs["split"] = source_obs.donor_id.map(split_map)
        npanel = len(panel)
        check_counts(source_x)
        good = (source_x[:, :npanel].sum(1) >= config["min_counts"]) & (
            (source_x[:, :npanel] > 0).sum(1) >= config["min_detected_genes"]
        )
        if not np.isfinite(source_z).all():
            raise ValueError("Non-finite atlas embedding")
        source_x, source_z, source_obs = source_x[good], source_z[good], source_obs[good].reset_index(drop=True)
        np.save(out / "source_x.npy", source_x[:, :npanel])
        np.save(out / "source_heldout.npy", source_x[:, npanel:])
        np.save(out / "source_z.npy", source_z.astype(np.float32))
        source_obs.to_csv(out / "source_obs.csv", index=False)
        nsp = pf["obsm/spatial"].shape[0]
        sp_rows = np.sort(rng.choice(nsp, min(nsp, config["spatial_max_cells"]), replace=False))
        spatial_x = read_rows(pf["layers"][config["spatial_layer"]], sp_rows, [pmap[g] for g in ordered])
        xy = pf["obsm/spatial"][sp_rows, :2].astype(np.float32)
        check_counts(spatial_x)
        tiles, spatial_roles, tile_map = spatial_split(
            xy, config["spatial_grid"], config["spatial_border_fraction"], rng
        )
        sp_obs = pd.DataFrame(
            {
                "row": sp_rows,
                "cell_id": strings(pf["obs"][pf["obs"].attrs.get("_index", "_index")])[sp_rows],
                "tile": tiles,
                "split": spatial_roles,
            }
        )
        for k in ["cell_area", "nucleus_area", "control_probe_counts", "control_codeword_counts"]:
            if k in pf["obs"]:
                sp_obs[k] = np.asarray(pf["obs"][k])[sp_rows]
        good_sp = (spatial_x[:, :npanel].sum(1) >= config["min_counts"]) & (
            (spatial_x[:, :npanel] > 0).sum(1) >= config["min_detected_genes"]
        )
        sp_obs.loc[~good_sp, "split"] = "qc_excluded"
        np.save(out / "spatial_x.npy", spatial_x[:, :npanel])
        np.save(out / "spatial_heldout.npy", spatial_x[:, npanel:])
        np.save(out / "spatial_xy.npy", xy)
        sp_obs.to_csv(out / "spatial_obs.csv", index=False)
        for role in ["train", "val", "test"]:
            if (source_obs.split == role).sum() < 100 or (sp_obs.split == role).sum() < 100:
                raise ValueError(f"Insufficient {role} cells")
        dump(out / "split_manifest.json", {"donors": split_map, "spatial_tiles": tile_map})
        input_info = {
            name: {
                "path": config[name],
                "size": Path(config[name]).stat().st_size,
                "mtime_ns": Path(config[name]).stat().st_mtime_ns,
            }
            for name in ["source", "spatial"]
        }
        dump(
            out / "prepared.json",
            {
                "source_cells": len(source_obs),
                "source_split_counts": source_obs.split.value_counts().to_dict(),
                "spatial_split_counts": sp_obs.split.value_counts().to_dict(),
                "input_genes": npanel,
                "heldout_genes": nheld,
                "embedding_dimensions": source_z.shape[1],
                "inputs": input_info,
                "config": config,
                "python": platform.python_version(),
                "artifact_sha256": {p.name: digest(p) for p in out.glob("*") if p.is_file()},
            },
        )
        print(load(out / "prepared.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    prepare(load(args.config), args.out)
