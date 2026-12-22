"""Batch correction of the cellpin latent by scVI-style fine-tuning of the encoder heads.

The pretrained panel-encoder body stays frozen. Copies of its mean/variance heads are
trained together with a new decoder that reconstructs the panel counts from
``(z, batch)``. Because the decoder is told the batch, and every nat in ``z`` is
penalised by the KL term, the heads learn to drop batch information from ``z``.
The model's own heads are never modified.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.utils.data import DataLoader, Dataset

from cellpin.models.distributions import log_nb_positive


class BatchDecoder(nn.Module):
    """NB decoder over panel genes with the batch one-hot injected into every layer."""

    def __init__(self, n_latent: int, n_genes: int, n_batch: int, n_hidden: int = 256):
        super().__init__()
        self.n_batch = n_batch
        self.l1 = nn.Linear(n_latent + n_batch, n_hidden)
        self.l2 = nn.Linear(n_hidden + n_batch, n_hidden)
        self.n1 = nn.LayerNorm(n_hidden)
        self.n2 = nn.LayerNorm(n_hidden)
        self.scale = nn.Linear(n_hidden + n_batch, n_genes)
        self.log_theta = nn.Parameter(torch.zeros(n_genes))

    def forward(self, z: torch.Tensor, batch: torch.Tensor, log_library: torch.Tensor) -> torch.Tensor:
        """Return the NB mean ``(cells, genes)``."""
        oh = F.one_hot(batch, self.n_batch).float()
        h = F.relu(self.n1(self.l1(torch.cat([z, oh], 1))))
        h = F.relu(self.n2(self.l2(torch.cat([h, oh], 1))))
        return log_library.exp() * F.softmax(self.scale(torch.cat([h, oh], 1)), dim=-1)


class _PanelWithBatch(Dataset):
    def __init__(self, dataset, batch_codes: np.ndarray, panel_from_batch):
        self.dataset = dataset
        self.batch_codes = torch.tensor(np.asarray(batch_codes, dtype=np.int64))
        self.panel_from_batch = panel_from_batch

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int):
        return self.panel_from_batch(self.dataset[i]), self.batch_codes[i]


class _HeadEncoder(nn.Module):
    """Frozen encoder body + trainable copies of the mean/variance heads."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.body = encoder.encoder_body
        self.input_noise_std = encoder.input_noise_std
        self.mean_encoder = copy.deepcopy(encoder.mean_encoder)
        self.var_encoder = copy.deepcopy(encoder.var_encoder)

    def forward(self, x: torch.Tensor, body_train: bool) -> tuple[torch.Tensor, torch.Tensor]:
        # The body runs in train mode (dropout, drop-path, input noise) during joint training,
        # as stochastic augmentation; it never receives gradients.
        self.body.train(body_train)
        with torch.no_grad():
            if body_train and self.input_noise_std > 0.0:
                x = x + torch.randn_like(x) * self.input_noise_std
            h = self.body(x)
        q_m = self.mean_encoder(h)
        q_v = F.softplus(self.var_encoder(h)) + 1e-4
        return q_m, q_v


def _epoch_cells(batch_orders: list[np.ndarray], max_train_cells: int | None, epoch: int) -> np.ndarray:
    """Training cells of one epoch: at most ``max_train_cells``, split evenly across batches.

    ``batch_orders`` holds the shuffled cell indices of each batch. Every epoch continues where the
    previous one stopped (wrapping around), so all cells are used after enough epochs. Batches
    smaller than their share contribute all of their cells every epoch.
    """
    if max_train_cells is None:
        return np.sort(np.concatenate(batch_orders))
    share = int(np.ceil(max_train_cells / len(batch_orders)))
    cells = [
        order if len(order) <= share else np.take(order, np.arange(epoch * share, (epoch + 1) * share), mode="wrap")
        for order in batch_orders
    ]
    return np.sort(np.concatenate(cells))


def fit_batch_correction(
    encoder: nn.Module,
    dataset,
    batch_codes: np.ndarray,
    panel_from_batch,
    log_variational: bool,
    device: torch.device,
    n_epochs: int = 12,
    n_warmup_epochs: int = 2,
    kl_weight: float = 2.0,
    max_train_cells: int | None = 250_000,
    batch_size: int = 512,
    lr_heads: float = 1e-4,
    lr_decoder: float = 1e-3,
    n_hidden: int = 256,
    random_state: int = 0,
    num_workers: int = 0,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Train corrected heads and return the corrected embedding of every cell.

    Returns:
    -------
        ``(embedding, history)``: posterior means ``(n_cells, n_latent)`` from the corrected
        heads, and per-epoch mean ``loss`` / ``reconst_loss`` / ``kl_loss``.
    """
    rng = np.random.default_rng(random_state)
    torch.manual_seed(random_state)
    n_batch = int(batch_codes.max()) + 1

    batch_orders = [rng.permutation(np.flatnonzero(batch_codes == b)) for b in range(n_batch)]
    full = _PanelWithBatch(dataset, batch_codes, panel_from_batch)
    shuffle_generator = torch.Generator().manual_seed(random_state)

    enc = _HeadEncoder(encoder).to(device)
    n_latent = enc.mean_encoder.out_features
    n_genes = enc.body.input_dim
    dec = BatchDecoder(n_latent, n_genes, n_batch, n_hidden=n_hidden).to(device)
    heads = [*enc.mean_encoder.parameters(), *enc.var_encoder.parameters()]
    opt = torch.optim.AdamW(
        [{"params": heads, "lr": lr_heads}, {"params": dec.parameters(), "lr": lr_decoder}], weight_decay=1e-6
    )

    history = []
    for epoch in range(n_epochs):
        joint = epoch >= n_warmup_epochs  # warm-up: decoder only, heads fixed
        for p in heads:
            p.requires_grad = joint
        dec.train()
        loader = DataLoader(
            torch.utils.data.Subset(full, _epoch_cells(batch_orders, max_train_cells, epoch).tolist()),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=shuffle_generator,
        )
        sums = np.zeros(3)
        n_seen = 0
        for x, b in loader:
            x, b = x.to(device), b.to(device)
            x_in = torch.log1p(x) if log_variational else x
            q_m, q_v = enc(x_in, body_train=joint)
            z = Normal(q_m, q_v.sqrt()).rsample()
            log_library = torch.log(x.sum(1, keepdim=True).clamp(min=1.0))
            mu = dec(z, b, log_library)
            rec = -log_nb_positive(x, mu, dec.log_theta.exp()).sum(1)
            kl = 0.5 * (q_m**2 + q_v - 1 - q_v.log()).sum(1)
            loss = (rec + kl_weight * kl).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += np.array([loss.item(), rec.mean().item(), kl.mean().item()]) * len(x)
            n_seen += len(x)
        loss_m, rec_m, kl_m = sums / max(n_seen, 1)
        history.append({"epoch": epoch + 1, "loss": loss_m, "reconst_loss": rec_m, "kl_loss": kl_m})

    enc.eval()
    embs = []
    with torch.no_grad():
        for x, _ in DataLoader(full, batch_size=4096, shuffle=False, num_workers=num_workers):
            x = x.to(device)
            q_m, _ = enc(torch.log1p(x) if log_variational else x, body_train=False)
            embs.append(q_m.cpu())
    encoder.eval()  # leave the shared body in eval mode
    return torch.cat(embs).numpy(), history
