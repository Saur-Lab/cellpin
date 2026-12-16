"""Contracts for slower corruption ramps, isolation, and the complete sweep."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/atlas_shift"))
from common import load
from schedule_submit import build_records
from train import corruption_strength


def test_default_ramp_exactly_preserves_historical_schedule():
    for cap in (1., .25, .5):
        config = {"epochs": 60, "warmup_fraction": .1, "augmentation_cap": cap}
        actual = [corruption_strength(config, epoch) for epoch in range(60)]
        expected = [min(cap, max(0., (epoch/60-.1)/.9)) for epoch in range(60)]
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("curve", ["linear", "quadratic", "exponential"])
def test_schedule_is_bounded_monotone_and_zero_during_warmup(curve):
    config = {"epochs": 60, "warmup_fraction": .1, "corruption_warmup_fraction": .3,
              "corruption_schedule": curve, "corruption_exponent": 3.}
    values = np.array([corruption_strength(config, epoch) for epoch in range(61)])
    assert (values[:19] == 0).all()
    assert (np.diff(values) >= 0).all() and values.min() == 0 and values[-1] == 1
    assert values[59] < 1
    # The independent loss warmup was not changed by reading the count ramp.
    assert config["warmup_fraction"] == .1


def test_convex_ramps_introduce_less_early_corruption_than_linear():
    config = {"epochs": 100, "warmup_fraction": 0., "corruption_exponent": 3.}
    linear = corruption_strength(dict(config, corruption_schedule="linear"), 50)
    quadratic = corruption_strength(dict(config, corruption_schedule="quadratic"), 50)
    exponential = corruption_strength(dict(config, corruption_schedule="exponential"), 50)
    assert linear == .5 and quadratic == .25 and 0 < exponential < quadratic
    np.testing.assert_allclose(exponential, np.expm1(1.5)/np.expm1(3.))


@pytest.mark.parametrize("override", [
    {"corruption_warmup_fraction": 1.}, {"corruption_warmup_fraction": -.1},
    {"corruption_schedule": "unknown"}, {"augmentation_cap": 2.},
    {"corruption_schedule": "exponential", "corruption_exponent": 0.},
])
def test_invalid_schedule_fails_before_training(override):
    with pytest.raises(ValueError):
        corruption_strength({"epochs": 60, "warmup_fraction": .1, **override}, 0)


def test_sweep_is_full_factorial_and_reuses_only_matching_baseline(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    config = load(repo / "configs/studies/atlas_schedule_sweep_lung.json")
    variants = config["variants"]
    assert len(variants) == 18
    assert len({(v["warmup"], v["curve"], v["learning_rate"]) for v in variants}) == 18
    reused = [v for v in variants if v["reuse"]]
    assert len(reused) == 1
    assert (reused[0]["warmup"], reused[0]["curve"], reused[0]["learning_rate"]) == (.1, "linear", .00021)
    records = build_records(config, tmp_path)
    assert len(records) == 91 and len({r["id"] for r in records}) == 91
    assert sum(r["group"] == "sweep" for r in records) == 54
    assert sum(not r["reused"] for r in records) == 51
    assert all(r["checkpoints"] == ["best", "robust", "last"] for r in records if r["group"] == "sweep")


def test_constant_corruption_starts_at_full_strength_and_leaves_loss_warmup_alone():
    config = {'epochs':60, 'warmup_fraction':.1, 'corruption_warmup_fraction':0.,
              'corruption_schedule':'constant', 'augmentation_cap':1.}
    assert [corruption_strength(config,e) for e in range(60)] == [1.]*60
    assert config['warmup_fraction'] == .1
    assert corruption_strength(dict(config, augmentation_cap=.5),0) == .5
