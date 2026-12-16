"""Small end-to-end synthetic smoke test; outputs are not scientific results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate import fit_calibration
from common import dump, load
from evaluate import evaluate
from report import report
from train import train


def smoke(config, root, device):
    root = Path(root)
    data = root / "data"
    data.mkdir(parents=True)
    rng = np.random.default_rng(9)
    c = dict(config)
    c.update(
        hidden=32,
        blocks=1,
        epochs=2,
        batch_size=64,
        reference_cells=100,
        validation_cells=60,
        evaluation_cells=90,
        min_stratum_cells=5,
        min_calibration_strata=3,
        annotation_margin=0.005,
        seeds=[11],
        arms=["A0", "A1", "A2", "A3", "A4", "A5"],
    )
    labels = ["B cell", "Endothelial cell", "Stromal"]
    profiles = np.ones((3, 60)) * 0.2
    for k in range(3):
        profiles[k, k * 20 : (k + 1) * 20] += 6
    source_type = np.arange(900) % 3
    sx = rng.poisson(profiles[source_type]).astype("float32")
    sz = (rng.normal(size=(900, 5)) + np.eye(3, 5)[source_type] * 4).astype("float32")
    role = np.repeat(["train", "val", "test"], [540, 180, 180])
    obs = pd.DataFrame(
        {
            "split": role,
            "donor_id": [f"{r}_{i // 30}" for i, r in enumerate(role)],
            "label": np.array(labels)[source_type],
            "fine_label": np.array(labels)[source_type],
            "study": "synthetic",
        }
    )
    ptype = np.arange(900) % 3
    px = rng.poisson(profiles[ptype] * np.linspace(0.7, 1.4, 60)).astype("float32")
    po = pd.DataFrame({"split": role, "tile": [f"{r}_{i // 90}" for i, r in enumerate(role)]})
    for name, array in [
        ("source_x", sx),
        ("source_z", sz),
        ("spatial_x", px),
        ("source_heldout", rng.poisson(3, (900, 6)).astype("float32")),
        ("spatial_heldout", rng.poisson(3, (900, 6)).astype("float32")),
        ("spatial_xy", rng.uniform(0, 100, (900, 2)).astype("float32")),
    ]:
        np.save(data / f"{name}.npy", array)
    obs.to_csv(data / "source_obs.csv", index=False)
    po.to_csv(data / "spatial_obs.csv", index=False)
    dump(data / "genes.json", {"input": [f"G{i}" for i in range(60)], "heldout": [f"H{i}" for i in range(6)]})
    fit_calibration(data, c, root / "calibration")
    cal = root / "calibration/calibration.json"
    for arm in c["arms"]:
        run = root / "runs" / f"{arm}_seed11"
        train(c, data, cal, run, arm, 11, device)
        evaluate(c, data, cal, run, device)
    report(c, root)
    dump(root / "smoke_status.json", {"status": "complete", "device": device, "synthetic_only": True})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    smoke(load(a.config), a.out, a.device)
