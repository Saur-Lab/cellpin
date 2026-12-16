"""Train AtlasMatchNet with identical architecture and objectives across six arms."""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from cellpin.models.atlas_match import AtlasMatchNet, atlas_input_views

from augment import Augmenter
from common import dump, geometry, load


def training_views(x, augment, mode, corrupted_views=1):
    """Independent corruptions of the original counts, never chained."""
    if not isinstance(corrupted_views, int) or corrupted_views < 1:
        raise ValueError("corrupted_views must be a positive integer")
    if corrupted_views == 1:
        return atlas_input_views(x, augment, mode)
    if mode != "clean_corrupted":
        raise ValueError("Multiple corrupted views require a clean anchor")
    return (x,) + tuple(augment(x) for _ in range(corrupted_views))


def view_losses(predictions, target, clean_weight=None):
    """Equal supervision per view and mean consistency over unordered pairs."""
    predictions = [p.float() for p in predictions]
    if clean_weight is None or clean_weight == 1/len(predictions):
        distill = torch.stack([F.mse_loss(p, target) for p in predictions]).mean()
        consistency = torch.stack([F.mse_loss(a,b) for a,b in combinations(predictions,2)]).mean()
        cosine = 1-torch.stack([F.cosine_similarity(p,target).mean() for p in predictions]).mean()
        return distill,consistency,cosine
    weights = [1/len(predictions)]*len(predictions) if clean_weight is None else [clean_weight]+[(1-clean_weight)/(len(predictions)-1)]*(len(predictions)-1)
    if any(w < 0 or w > 1 for w in weights):
        raise ValueError('Invalid clean supervision weight')
    distill = sum(w*F.mse_loss(p, target) for w,p in zip(weights,predictions))
    consistency = torch.stack([F.mse_loss(a, b) for a, b in combinations(predictions, 2)]).mean()
    cosine = 1 - sum(w*F.cosine_similarity(p, target).mean() for w,p in zip(weights,predictions))
    return distill, consistency, cosine


def corruption_strength(config, epoch):
    """Count corruption ramp, independent of the consistency/cosine weights.

    Preserve the historical zero-indexed epoch/epochs convention. A convex
    exponential starts gently and rises late; unlike 1-exp(-x), it does not
    front-load noise. Curves approach one at the end of the training budget.
    """
    warmup = config.get("corruption_warmup_fraction", config["warmup_fraction"])
    if not 0 <= warmup < 1:
        raise ValueError("Corruption warmup must be in [0, 1)")
    progress = min(1., max(0., (epoch/max(config["epochs"], 1)-warmup)/(1-warmup)))
    curve = config.get("corruption_schedule", "linear")
    if curve == "constant":
        # No corruption warmup or ramp: sample the full A2 distribution from
        # the first optimization step. This is independent of LR/loss warmups.
        value = 1.
    elif curve == "linear":
        value = progress
    elif curve == "quadratic":
        value = progress**2
    elif curve == "exponential":
        exponent = config.get("corruption_exponent", 3.)
        if not 0 < exponent <= 20:
            raise ValueError("Corruption exponent must be in (0, 20]")
        value = math.expm1(exponent*progress)/math.expm1(exponent)
    else:
        raise ValueError(f"Unknown corruption schedule: {curve}")
    cap = config.get("augmentation_cap", 1.)
    if not 0 <= cap <= 1:
        raise ValueError("Augmentation cap must be in [0, 1]")
    return min(value, cap)


def make_net(config, panel, dim):
    encoding = config.get('input_encoding', 'log1p')
    if encoding not in ('log1p', 'rank'):
        raise ValueError(f'Unknown input encoding: {encoding}')
    from input_encoding import RankAtlasMatchNet
    cls = RankAtlasMatchNet if encoding == 'rank' else AtlasMatchNet
    return cls(
        panel,
        dim,
        n_hidden=config["hidden"],
        n_blocks=config["blocks"],
        expansion=config["expansion"],
        dropout=config["dropout"],
        drop_path_rate=config["drop_path"],
    )


@torch.no_grad()
def predict(net, x, device, batch=2048):
    net.eval()
    values = []
    for start in range(0, len(x), batch):
        values.append(
            net.predict(torch.as_tensor(np.array(x[start : start + batch]), device=device)).float().cpu().numpy()
        )
    return np.concatenate(values)


def train(config, data, calibration, out, arm, seed, device="cuda", validation_hook=None):
    config = dict(config)
    config.setdefault("view_mode", "clean_corrupted")
    if config["view_mode"] not in ("clean_corrupted", "two_corrupted"):
        raise ValueError(f"Unknown atlas view mode: {config['view_mode']}")
    corruption_strength(config, 0)  # Validate before creating a run or training.
    count = config.get("corrupted_views", 1)
    if not isinstance(count, int) or count < 1 or (count != 1 and config["view_mode"] != "clean_corrupted"):
        raise ValueError("Invalid corrupted_views for view_mode")
    out, data = Path(out), Path(data)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "status.json").exists():
        raise FileExistsError("Run status already exists; use a fresh run directory")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU job has no CUDA device")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    x = np.load(data / "source_x.npy", mmap_mode="r")
    z = np.load(data / "source_z.npy", mmap_mode="r")
    obs = pd.read_csv(data / "source_obs.csv")
    tr, va = np.flatnonzero(obs.split == "train"), np.flatnonzero(obs.split == "val")
    rng = np.random.default_rng(config["split_seed"])
    vi = np.sort(rng.choice(va, min(len(va), config["validation_cells"]), replace=False))
    bi = np.sort(rng.choice(tr, min(len(tr), config["reference_cells"]), replace=False))
    np.save(out / "validation_indices.npy", vi)
    np.save(out / "reference_indices.npy", bi)
    # Only mapper-training cells set normalization, even though the atlas itself
    # predates this experiment and was trained on the full reference collection.
    tx, tz = np.asarray(x[tr]), np.asarray(z[tr])
    if config.get('input_encoding', 'log1p') == 'rank':
        from input_encoding import positive_ranks
        # Chunk on CPU; fit statistics on clean mapper-training cells only.
        encoded = np.concatenate([positive_ranks(torch.from_numpy(tx[i:i+2048])).numpy()
                                  for i in range(0, len(tx), 2048)])
        xm, xs = encoded.mean(0), np.maximum(encoded.std(0), 1e-6)
        del encoded
    else:
        xm, xs = np.log1p(tx).mean(0), np.maximum(np.log1p(tx).std(0), 1e-6)
    zm, zs = tz.mean(0), np.maximum(tz.std(0), 1e-6)
    net = make_net(config, x.shape[1], z.shape[1]).to(device)
    net.set_input_stats(torch.from_numpy(xm), torch.from_numpy(xs))
    net.set_target_stats(torch.from_numpy(zm), torch.from_numpy(zs))
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    tensors = [torch.from_numpy(tx), torch.from_numpy((tz - zm) / zs)]
    if config.get("noise_policy"):
        # Spatial-calibrated noise is conditioned on the scRNA cell's coarse label.
        from noise_models import RealisticAugmenter
        tables = np.load(config["noise_tables"])
        names = list(tables["labels"])
        tensors.append(torch.as_tensor(obs.iloc[tr].label.map(names.index).to_numpy(), dtype=torch.long))
    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=device == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    aug = Augmenter(arm, load(calibration), device)
    train_aug = aug
    if config.get('corruption_policy', 'a2') != 'a2':
        from experiment_objectives import DiverseAugmenter
        train_aug = DiverseAugmenter(config['corruption_policy'], load(calibration), device)
    if config.get("noise_policy"):
        train_aug = RealisticAugmenter(config["noise_policy"], tables, load(calibration), device)
    local_bank = None
    if config.get('neighborhood_weight', 0) > 0:
        from experiment_objectives import neighborhood_kl
        # Independent RNG, source-training-only anchors; no held-out target leakage.
        local_ids = np.sort(np.random.default_rng(config['split_seed']+906).choice(tr, min(2048,len(tr)), replace=False))
        np.save(out/'neighborhood_bank_indices.npy',local_ids)
        local_bank = torch.as_tensor((np.array(z[local_ids])-zm)/zs, device=device)
        local_std = torch.as_tensor(zs,device=device)
    probe_views = {}
    if config.get("fixed_loss_probes", False):
        probe_rng = np.random.default_rng(config["split_seed"] + 904)
        probe_train = np.sort(probe_rng.choice(tr, min(len(tr), len(vi)), replace=False))
        np.save(out / "probe_train_indices.npy", probe_train)
        # Restore the training RNG after constructing fixed diagnostic draws.
        devices = [torch.cuda.current_device()] if device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(config["split_seed"] + 905)
            for role, ids in (("train", probe_train), ("val", vi)):
                clean = np.array(x[ids])
                corrupted = aug(torch.as_tensor(clean, device=device), 1.).cpu().numpy()
                probe_views[role] = (ids, clean, corrupted)
                np.savez_compressed(out / f"probe_{role}.npz", index=ids, corrupted=corrupted)
    best, records = -math.inf, []
    started = time.monotonic()
    dump(out / "status.json", {"status": "running", "arm": arm, "seed": seed, "view_mode": config["view_mode"]})
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    def checkpoint(epoch, metrics, name):
        torch.save(
            {
                "state_dict": {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()},
                "config": config,
                "arm": arm,
                "seed": seed,
                "epoch": epoch,
                "metrics": metrics,
                "n_panel": x.shape[1],
                "emb_dim": z.shape[1],
            },
            out / name,
        )

    for epoch in range(config["epochs"]):
        progress = epoch / max(config["epochs"], 1)
        strength = max(0.0, (progress - config["warmup_fraction"]) / (1 - config["warmup_fraction"]))
        consistency_scale = min(strength, config.get('consistency_ramp_cap',1.))
        input_strength = corruption_strength(config, epoch)
        warmup = min(5, max(1, config["epochs"] - 1))
        lrscale = (
            0.1 + 0.9 * epoch / warmup
            if epoch < warmup
            else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, config["epochs"] - warmup)))
        )
        for group in optimizer.param_groups:
            group["lr"] = config["learning_rate"] * lrscale
        net.train()
        totals = np.zeros(5)
        n = 0
        for xb, target, *labels in loader:
            xb, target = xb.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # Counts stay float32 for discrete sampling; only neural computation
            # uses autocast. Loss arithmetic uses float32 in every arm.
            if labels:
                lb = labels[0].to(device, non_blocking=True)
                corrupt = lambda values: train_aug(values, input_strength, lb)
            else:
                corrupt = lambda values: train_aug(values, input_strength)
            views = training_views(xb, corrupt, config["view_mode"], count)
            with torch.autocast(
                device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=use_bf16
            ):
                predictions = [net(view) for view in views]
            distill, consistency, cosine = view_losses(predictions, target, config.get('clean_supervision_weight'))
            local = target.new_zeros(())
            if local_bank is not None:
                cw = config.get('clean_supervision_weight',1/len(predictions))
                weights = [cw]+[(1-cw)/(len(predictions)-1)]*(len(predictions)-1)
                local = sum(w*neighborhood_kl(p,target,local_bank,local_std) for w,p in zip(weights,predictions))
            loss = distill + consistency_scale*config['consistency_weight']*consistency + strength*config['cosine_weight']*cosine + config.get('neighborhood_weight',0)*local
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {arm} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config["gradient_clip"])
            optimizer.step()
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), net.parameters(), strict=True):
                    ep.mul_(config["ema_decay"]).add_(p, alpha=1 - config["ema_decay"])
            totals += np.array([loss.item(), distill.item(), consistency.item(), cosine.item(), local.item()]) * len(xb)
            n += len(xb)
        pred = predict(ema, x[vi], device)
        metrics = geometry(pred, z[vi], z[bi], config["knn_k"])
        for role, (ids, clean, corrupted) in probe_views.items():
            for condition, values in (("clean", clean), ("corrupted", corrupted)):
                probe_pred = pred if role == "val" and condition == "clean" else predict(ema, values, device)
                metrics[f"probe_{role}_{condition}_mse"] = float(np.mean(((probe_pred-z[ids])/zs)**2))
        if validation_hook is not None:
            metrics.update(validation_hook(ema, epoch, pred, vi, bi))
            # Each save_<name> flag from the hook writes <name>.pt (robust, target, spatial).
            for key in [k for k in metrics if k.startswith("save_")]:
                if metrics.pop(key):
                    checkpoint(epoch, metrics, f"{key[5:]}.pt")
        row = {
            "epoch": epoch,
            "augmentation_strength": strength,
            "input_augmentation_strength": input_strength,
            "view_mode": config["view_mode"],
            "corrupted_views": count,
            "clean_supervision_weight": config.get('clean_supervision_weight',1/(count+1)),
            "consistency_coefficient": consistency_scale*config['consistency_weight'],
            "cosine_coefficient": strength*config['cosine_weight'],
            "neighborhood_coefficient": config.get('neighborhood_weight',0),
            "lr": optimizer.param_groups[0]["lr"],
            **metrics,
            **dict(zip(["train_loss", "distill", "consistency", "cosine", "neighborhood"], totals / n)),
            "elapsed_seconds": time.monotonic() - started,
        }
        records.append(row)
        pd.DataFrame(records).to_csv(out / "learning_curve.csv", index=False)
        if metrics["reference_recall"] > best:
            best = metrics["reference_recall"]
            checkpoint(epoch, metrics, "best.pt")
        checkpoint(epoch, metrics, "last.pt")
        print({"arm": arm, "seed": seed, **row}, flush=True)
    # Standalone reload check on real validation inputs.
    ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    reloaded = make_net(config, x.shape[1], z.shape[1]).to(device)
    reloaded.load_state_dict(ckpt["state_dict"])
    np.testing.assert_allclose(
        predict(reloaded, x[vi[:32]], device), predict(ema, x[vi[:32]], device), rtol=1e-5, atol=1e-5
    )
    dump(
        out / "status.json",
        {
            "status": "complete",
            "arm": arm,
            "seed": seed,
            "best_reference_recall": best,
            "view_mode": config["view_mode"],
            "epochs": config["epochs"],
            "seconds": time.monotonic() - started,
            "reload_verified": True,
            "corrupted_views": count,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "bf16": use_bf16,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    c = load(a.config)
    arm, seed = c["arms"][a.task // len(c["seeds"])], c["seeds"][a.task % len(c["seeds"])]
    train(c, a.data, a.calibration, Path(a.out) / f"{arm}_seed{seed}", arm, seed, a.device)
