"""Invariants for spatial-calibrated noise, OT helpers, and the domain endpoint."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/atlas_shift"))
from common import dump, load
from noise_calibrate import Tables, affine, resolve_policy
from noise_campaign import knn_domain_auc
from noise_models import RealisticAugmenter, sinkhorn
from train import train

REPO = Path(__file__).resolve().parents[2]
G, L = 12, 3


def tables(identity=False):
    rng = np.random.default_rng(0)
    ref = np.sort(rng.gamma(1, 50, (L, G, 200)).astype(np.float32), axis=2)
    spatial = ref if identity else np.sort(rng.gamma(2, 30, (L, G, 200)).astype(np.float32), axis=2)
    t = dict(labels=np.array(["a", "b", "c"]), depth_quantiles=np.tile(np.linspace(80, 200, 201), (L, 1)).astype(np.float32),
             gene_global=np.linspace(.5, 2, G).astype(np.float32), gene_type=np.ones((L, G), np.float32),
             gene_type_epi=np.ones((L, G), np.float32),
             profile_bank=np.full((L, 8, G), 1 / G, np.float32), adjacency=np.full((L, L), 1 / L, np.float32),
             ambient_profile=np.full(G, 1 / G, np.float32), ambient_rate=np.float32(.05), spill_rate=np.float32(.05),
             merge_rate=np.float32(.1), overdispersion=np.full(G, .3, np.float32), dropout=np.full(G, .1, np.float32))
    for kind in ("type", "type_epi"):
        t[f"quantile_source_{kind}"], t[f"quantile_spatial_{kind}"] = ref, spatial
    t["quantile_source_global"], t["quantile_spatial_global"] = ref[0], spatial[0]
    for kind in ("type", "global", "type_nocf"):
        t[f"ot_slope_{kind}"] = np.full((L, G), .8, np.float32)
        t[f"ot_intercept_{kind}"] = np.full((L, G), .5, np.float32)
        t[f"ot_cv2_{kind}"] = np.full((L, G), .2, np.float32)
    return Tables(t)


def calibration():
    return dict(depth_samples=[.5, 1, 1.5], gene_factors=[.7] * G, contamination_samples=[0, .05], profiles=[[1 / G] * G])


POLICIES = [dict(family="none"), dict(family="a2"), dict(family="a5"), dict(family="m"),
            dict(family="m", gene="type", od=1, zi=1, ambient=1, spill=1, merge=1),
            dict(family="q", maps="type"), dict(family="q", maps="global", spill=1, mask=.1),
            dict(family="q", maps="type_epi", jitter=[.3, 1.]), dict(family="t", maps="type"),
            dict(family="mix", members=[dict(family="q", maps="type"), dict(family="a2")])]


@pytest.mark.parametrize("policy", POLICIES)
def test_noise_returns_counts_and_leaves_clean_anchor(policy):
    torch.manual_seed(0)
    x = torch.poisson(torch.full((64, G), 8.))
    saved = x.clone()
    aug = RealisticAugmenter(policy, tables(), calibration())
    labels = torch.randint(L, (64,))
    assert torch.equal(aug(x, 0, labels), x)
    y = aug(x, 1., labels)
    assert torch.equal(saved, x)
    assert torch.isfinite(y).all() and (y >= 0).all() and torch.equal(y, y.round())
    if policy["family"] != "none":
        assert not torch.equal(y, x)


def test_identity_quantile_map_preserves_rates():
    torch.manual_seed(1)
    x = torch.poisson(torch.full((2000, G), 20.))
    y = RealisticAugmenter(dict(family="q", maps="type"), tables(identity=True), calibration())(x, 1., torch.zeros(2000, dtype=torch.long))
    rx, ry = x / x.sum(1, keepdim=True), y / y.sum(1, keepdim=True)
    torch.testing.assert_close(rx.mean(0), ry.mean(0), atol=.01, rtol=.05)


def test_sinkhorn_has_uniform_marginals_and_prefers_cheap_pairs():
    a = torch.randn(40, 3, dtype=torch.double)
    plan = sinkhorn(torch.cdist(a, a) ** 2, .01)
    torch.testing.assert_close(plan.sum(1), torch.full((40,), 1 / 40, dtype=torch.double), atol=1e-6, rtol=1e-4)
    assert (plan.diagonal() > .5 / 40).float().mean() > .9


def test_affine_recovers_known_slope_from_exact_pairs():
    rng = np.random.default_rng(0)
    x = rng.gamma(2, 10, (500, 4))
    y = 3 + .5 * x
    w = np.full(500, 1 / 500)
    m = np.stack([w @ x, w @ y, w @ x ** 2, w @ y ** 2, w @ (x * y), np.zeros(4)])
    slope, intercept, cv2 = affine(m)
    np.testing.assert_allclose(slope, .5, rtol=1e-6)
    np.testing.assert_allclose(intercept, 3, rtol=1e-6)
    np.testing.assert_allclose(cv2, 0, atol=1e-6)


def test_domain_auc_detects_shift_and_collapse():
    rng = np.random.default_rng(0)
    atlas = rng.normal(size=(400, 10))
    assert abs(knn_domain_auc(rng.normal(size=(400, 10)), atlas) - .5) < .08
    assert knn_domain_auc(rng.normal(3, 1, (400, 10)), atlas) > .95
    assert knn_domain_auc(rng.normal(0, .1, (400, 10)), atlas) > .8


def test_training_with_noise_policy_writes_spatial_checkpoint(tmp_path):
    rng = np.random.default_rng(12)
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "source_x.npy", rng.poisson(5, (120, G)).astype("float32"))
    np.save(data / "source_z.npy", rng.normal(size=(120, 3)).astype("float32"))
    pd.DataFrame({"split": ["train"] * 80 + ["val"] * 20 + ["test"] * 20,
                  "label": rng.choice(["a", "b", "c"], 120)}).to_csv(data / "source_obs.csv", index=False)
    dump(tmp_path / "calibration.json", calibration())
    np.savez(tmp_path / "noise.npz", **tables())
    cfg = load(REPO / "results/atlas-shift-lung-cancer-20261002/snapshot/config.json")
    cfg.update(epochs=3, hidden=16, blocks=2, batch_size=32, reference_cells=40, validation_cells=20,
               corrupted_views=3, corruption_schedule="constant", clean_supervision_weight=.5,
               noise_policy=POLICIES[-1], noise_tables=str(tmp_path / "noise.npz"))
    out = tmp_path / "run"
    train(cfg, data, tmp_path / "calibration.json", out, "A2", 11, "cpu",
          validation_hook=lambda net, epoch, pred, vi, bi: dict(save_spatial=epoch == 1, save_target=False))
    assert load(out / "status.json")["reload_verified"]
    assert torch.load(out / "spatial.pt", weights_only=False)["epoch"] == 1
    assert not (out / "target.pt").exists()


def test_frozen_design_has_thirty_resolvable_configurations():
    cfg = load(REPO / "configs/studies/atlas_noise_campaign_lung.json")
    assert len(cfg["variants"]) == 30 and cfg["seeds"] == [11]
    assert len({v["name"] for v in cfg["variants"]}) == 30
    assert cfg["original"].startswith("/data/") and cfg["baseline_root"].startswith("/data/")
    tuned = dict(od=1., ambient=.5, spill=2.)
    for v in cfg["variants"]:
        policy = resolve_policy(v["noise_policy"], tuned)
        assert "tuned" not in str(policy)
        RealisticAugmenter(policy, tables(), calibration())
