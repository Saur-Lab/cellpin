"""Train/evaluate the factorial corruption-timing and learning-rate experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import dump, load
from followup import SelectionSuite, evaluate_model, paths
from train import train


def run_task(root, task, stage, device="cuda"):
    root, cfg, original = paths(root)
    record = load(root / "tasks.json")[task]
    variant, seed = record["variant"], record["seed"]
    directory = Path(record["run"])
    if stage == "train":
        c = load(original / "snapshot/config.json")
        c.update(view_mode="clean_corrupted", corrupted_views=cfg.get("corrupted_views", 1), augmentation_cap=1.,
                 corruption_warmup_fraction=variant["warmup"], corruption_schedule=variant["curve"],
                 corruption_exponent=cfg["corruption_exponent"], learning_rate=variant["learning_rate"])
        c["fixed_loss_probes"] = cfg.get("fixed_loss_probes", False)
        allowed = {'clean_supervision_weight','consistency_weight','consistency_ramp_cap','cosine_weight',
                   'corruption_policy','neighborhood_weight','hidden','blocks','dropout','drop_path',
                   'weight_decay','epochs','input_encoding'}
        overrides = variant.get('training_overrides',{})
        if set(overrides)-allowed:
            raise ValueError(f'Unsupported overrides: {set(overrides)-allowed}')
        c.update(overrides)
        dump(directory / 'training_config.json',c)
        # warmup_fraction remains .1 for the loss weights. The LR schedule also
        # retains its original five-epoch warmup; only its peak is varied.
        hook = SelectionSuite(original, original / "data", cfg, seed, device)
        train(c, original / "data", original / "calibration/calibration.json", directory, "A2", seed,
              device, validation_hook=hook)
        status = load(directory / "status.json")
        status.update(variant=variant, robust_checkpoint_available=(directory / "robust.pt").exists(),
                      clean_gate_baseline=hook.baseline)
        dump(directory / "status.json", status)
    else:
        if load(directory / "status.json")["status"] != "complete":
            raise RuntimeError(f"Incomplete training: {directory}")
        for which in record.get('checkpoints', ['best','robust','last']):
            checkpoint = directory / f"{which}.pt"
            if not checkpoint.exists():
                if which not in ('robust','target'): raise FileNotFoundError(checkpoint)
                continue
            evaluate_model(root, record["model"], which, checkpoint, original / "data", seed, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["train", "evaluate"])
    p.add_argument("--root", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run_task(a.root, a.task, a.stage, a.device)
