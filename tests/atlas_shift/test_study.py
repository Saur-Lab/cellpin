"""Scientific contracts that must hold before expensive queued experiments."""

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "atlas_shift"))
from augment import Augmenter
from common import check_counts, fixed_neighbors, group_split, read_rows
from prepare import spatial_split


def calibration():
    return {
        "depth_samples": [0.4, 0.8, 1.2],
        "gene_factors": [0.5, 1, 2],
        "contamination_samples": [0, 0.1],
        "profiles": [[0.2, 0.3, 0.5]],
    }


def test_absolute_metric_detects_translation():
    rng = np.random.default_rng(4)
    bank = rng.normal(size=(300, 5)).astype("float32")
    target = rng.normal(size=(20, 5)).astype("float32")
    exact, error = fixed_neighbors(target, target, bank)
    shifted, shifted_error = fixed_neighbors(target + 100, target, bank)
    assert exact.mean() == 1 and error.max() == 0
    assert shifted.mean() < 0.5 and shifted_error.mean() > 10


def test_donor_and_tile_splits_do_not_overlap():
    mapping = group_split(["a", "a", "b", "c", "d", "e", "f"], np.random.default_rng(0))
    assert set(mapping.values()) == {"train", "val", "test"}
    xy = np.random.default_rng(0).uniform(0, 1000, (3000, 2))
    tile, split, _ = spatial_split(xy, 6, 0.025, np.random.default_rng(0))
    for t in np.unique(tile):
        assert len(set(split[(tile == t) & (split != "buffer")])) <= 1
    assert (split == "buffer").any()


def test_all_arms_have_identity_at_zero():
    x = torch.full((500, 3), 10.0)
    for arm in ["A0", "A1", "A2", "A3", "A4", "A5"]:
        assert torch.equal(Augmenter(arm, calibration())(x, 0), x)


def test_continuous_thinning_and_calibrated_mean():
    torch.manual_seed(7)
    x = torch.full((30000, 3), 10.0)
    aug = Augmenter("A2", calibration())
    y = aug(x, 1e-6)
    assert (y != x).float().mean() < 0.001
    assert (aug(x, 1) <= x).all()
    params = calibration()
    params["depth_samples"] = [1.0]
    y = Augmenter("A4", params)(x, 1)
    np.testing.assert_allclose(y.mean(0).numpy(), [5, 10, 20], atol=0.15)
    assert torch.equal(y, y.round()) and (y >= 0).all()


def test_legacy_noise_discontinuity_is_preserved_as_control():
    torch.manual_seed(2)
    x = torch.full((30000, 3), 10.0)
    y = Augmenter("A1", calibration())(x, 1e-6)
    assert 18 < y.var().item() < 22


def test_count_validation_and_ordered_csr_read(tmp_path):
    from scipy.sparse import csr_matrix

    x = np.array([[1, 0, 3], [0, 2, 0], [9, 8, 7]], dtype=np.float32)
    csr = csr_matrix(x)
    with h5py.File(tmp_path / "test.h5", "w") as f:
        g = f.create_group("counts")
        g.attrs["shape"] = x.shape
        g.attrs["encoding-type"] = "csr_matrix"
        for name in ["data", "indices", "indptr"]:
            g.create_dataset(name, data=getattr(csr, name))
        np.testing.assert_array_equal(read_rows(g, [0, 2], [2, 0], chunk=2), x[[0, 2]][:, [2, 0]])
        with pytest.raises(ValueError):
            read_rows(g, [2, 0])
    check_counts(x)
    with pytest.raises(ValueError):
        check_counts(np.log1p(x))
