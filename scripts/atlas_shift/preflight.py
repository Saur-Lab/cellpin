"""Verify shared paths, source count encoding, and GPU before dependent jobs."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from common import check_counts, dump, load


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    c = load(a.config)
    result = {}
    for kind in ["source", "spatial"]:
        path = Path(c[kind])
        with h5py.File(path) as f:
            layer = f["layers"][c[kind + "_layer"]]
            check_counts(layer["data"][:100000])
            result[kind] = {
                "path": str(path),
                "shape": list(map(int, layer.attrs["shape"])),
                "size": path.stat().st_size,
            }
            if kind == "source":
                result["embedding_shape"] = list(f["obsm"][c["atlas_key"]].shape)
                assert np.isfinite(f["obsm"][c["atlas_key"]][:100]).all()
                assert "donor_id" in f["obs"]
                assert c["source_gene_key"] in f["var"]
            else:
                assert "spatial" in f["obsm"]
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device allocated")
    # Exercise the exact GPU sampling operations used by the study.
    x = torch.full((64, 8), 10.0, device="cuda")
    assert torch.isfinite(torch.binomial(x, torch.full_like(x, 0.5)) + torch.poisson(x)).all()
    result.update(status="complete", gpu=torch.cuda.get_device_name(), torch=torch.__version__)
    dump(a.out, result)
    print(result, flush=True)
