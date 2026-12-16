"""Tests for independent corruptions, frozen-bank metrics, and initialization."""

import sys
from pathlib import Path

import numpy as np
import torch
import pytest
from types import SimpleNamespace

from cellpin.models.atlas_match import atlas_input_views
from cellpin.models.cellpin_model import CellPin

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/atlas_shift"))
from common import fixed_neighbors
from followup_control import random_net
from followup_stress import BankScorer, condition_seed, conditions, corrupt
from train import make_net
from common import dump, load
from followup import select


def test_corruptions_are_paired_and_keep_integer_counts():
    x = np.full((200, 20), 10., dtype=np.float32)
    labels = np.array(["a"]*100+["b"]*100)
    for condition in conditions(2):
        if condition["stress"] in ("legacy_A1", "matched_A5"):
            continue
        a = corrupt(x, labels, x, labels, condition, "val")
        b = corrupt(x, labels, x, labels, condition, "val")
        np.testing.assert_array_equal(a, b)
        assert a.shape == x.shape and (a >= 0).all() and np.isfinite(a).all()
        np.testing.assert_array_equal(a, a.round())
        assert condition_seed("val", condition) != condition_seed("test", condition)
        if condition["stress"] == "thinning":
            assert (a <= x).all()
        if condition["stress"].startswith("foreign_"):
            assert (a >= x).all()


def test_foreign_profiles_respect_training_type_and_retain_recipient():
    x = np.tile([20., 0., 0.], (3000, 1)).astype(np.float32)
    tx = np.array([[0., 10., 0.], [0., 0., 10.]], np.float32)
    labels, tl = np.full(len(x), "a"), np.array(["a", "b"])
    same = corrupt(x, labels, tx, tl, {"stress": "foreign_same", "level": .2, "draw": 0}, "test")
    other = corrupt(x, labels, tx, tl, {"stress": "foreign_other", "level": .2, "draw": 0}, "test")
    assert (same[:, 0] == 20).all() and (other[:, 0] == 20).all()
    assert same[:, 2].sum() == 0 and other[:, 1].sum() == 0
    assert abs(same[:, 1].mean()-5) < .2 and abs(other[:, 2].mean()-5) < .2


def test_fixed_bank_scorer_matches_original_and_penalizes_failures():
    rng = np.random.default_rng(4)
    bank, target = rng.normal(size=(80, 10)).astype(np.float32), rng.normal(size=(30, 10)).astype(np.float32)
    labels, query_labels = np.repeat(["a", "b"], 40), np.repeat(["a", "b"], 15)
    scorer = BankScorer(bank, target, labels, query_labels, labels, query_labels, "cpu")
    pred = target + .1
    cells = scorer.score(pred, target)
    recall, error = fixed_neighbors(pred, target, bank)
    np.testing.assert_allclose(cells["reference_recall"], recall)
    np.testing.assert_allclose(cells["local_error"], error, rtol=1e-5)
    assert scorer.score(target)["reference_recall"].mean() == 1
    broken = pred.copy(); broken[0] = np.nan
    bad = scorer.score(broken, target)
    assert bad["failed"][0] and bad["reference_recall"][0] == 0 and np.isinf(bad["local_error"][0])


def test_random_control_preserves_only_normalization():
    config = {"hidden": 16, "blocks": 2, "expansion": 2., "dropout": .1, "drop_path": .1}
    trained = make_net(config, 20, 10)
    with torch.no_grad():
        for p in trained.parameters(): p.fill_(12.)
    trained.set_input_stats(torch.ones(20)*2, torch.ones(20)*3)
    trained.set_target_stats(torch.ones(10)*4, torch.ones(10)*5)
    ckpt = {"config": config, "n_panel": 20, "emb_dim": 10, "state_dict": trained.state_dict()}
    a, b, c = random_net(ckpt, 11, "cpu"), random_net(ckpt, 11, "cpu"), random_net(ckpt, 22, "cpu")
    for name in ("x_mean", "x_std", "z_mu", "z_sigma"):
        assert torch.equal(getattr(a, name), getattr(trained, name))
    assert torch.equal(a.head.weight, b.head.weight)
    assert not torch.equal(a.head.weight, trained.head.weight)
    assert not torch.equal(a.head.weight, c.head.weight)


def test_shared_and_independent_masks_are_distinct():
    x = np.full((200, 20), 10., dtype=np.float32)
    shared = corrupt(x, None, None, None, {"stress": "mask_shared", "level": .25, "draw": 0}, "test")
    cell = corrupt(x, None, None, None, {"stress": "mask_cell", "level": .25, "draw": 0}, "test")
    assert ((shared == 0).sum(1) == 5).all() and ((cell == 0).sum(1) == 5).all()
    assert (shared == shared[0]).all() and not (cell == cell[0]).all()


def test_clean_anchor_is_preserved_even_for_inplace_augmentation():
    x = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    original = x.clone()
    calls = []
    def augment(value):
        calls.append(value.clone())
        return value.zero_()
    clean, noisy = atlas_input_views(x, augment)
    assert len(calls) == 1
    assert torch.equal(clean, original) and torch.equal(x, original)
    assert torch.count_nonzero(noisy) == 0
    first, second = atlas_input_views(x, augment, "two_corrupted")
    assert len(calls) == 3 and first.sum() == 0 and second.sum() == 0
    assert torch.equal(x, original)
    with pytest.raises(ValueError, match="view mode"):
        atlas_input_views(x, augment, "unknown")


def test_library_atlas_loss_supervises_clean_and_corrupted_branches():
    class Capture(torch.nn.Linear):
        def __init__(self):
            super().__init__(4, 3)
            self.inputs, self.outputs = [], []
        def forward(self, x):
            self.inputs.append(x.clone())
            result = super().forward(x)
            result.retain_grad()
            self.outputs.append(result)
            return result
    net = Capture()
    target = torch.arange(18, dtype=torch.float32).reshape(6, 3)/10
    model = SimpleNamespace(atlas_net=net, _atlas_emb=target, _atlas_emb_std=target, _aug_strength=1.,
        _poisson_resample_panel=lambda x: x.add_(1),
        _spatial_resample_panel=lambda x: x.mul_(2), _mixup_panel=lambda x: x)
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    original = x.clone()
    result = CellPin.compute_losses_emb(model, {"panel_expr": x, "cell_idx": torch.arange(6)})
    assert torch.equal(net.inputs[0], original)
    assert torch.equal(net.inputs[1], (original+1)*2)
    assert torch.equal(x, original)
    expected = .5*(torch.nn.functional.mse_loss(net.outputs[0], target)+torch.nn.functional.mse_loss(net.outputs[1], target))
    torch.testing.assert_close(result["distill_loss"], expected)
    result["loss"].backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0 for v in net.outputs)


def test_clean_view_panel_selection_cannot_revert_to_legacy_augmentation(tmp_path):
    config = {"original": str(tmp_path / "original"), "seeds": [11, 22, 33],
              "view_mode": "clean_corrupted", "candidate_prefix": "A2clean_cap",
              "caps": [1., .25, .5], "clean_tolerance": .005}
    dump(tmp_path / "snapshot/followup.json", config)
    for model, score in (("A0", .2), ("A2", .9), ("A2clean_cap0.5", .3)):
        for seed in config["seeds"]:
            dump(tmp_path / f"evaluations/{model}_seed{seed}_best/selection_score.json",
                 {"model": model, "seed": seed, "checkpoint": "best", "clean_gate": True,
                  "robustness_score": score, "donor_clean_recall": .25})
    select(tmp_path)
    selected = load(tmp_path / "selection.json")
    assert selected["model"] == "A2clean_cap0.5"
    assert selected["augmentation_cap"] == .5 and selected["view_mode"] == "clean_corrupted"
