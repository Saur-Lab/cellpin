"""Spatial-calibrated count noise: fitted on spatial training tiles only.

Three generator families map clean scRNA counts to Xenium-like counts:

* ``m``: mechanistic. Type-specific spatial depth, gene capture, gamma
  overdispersion, extra dropout, ambient background, neighbor spillover and
  segmentation merges.
* ``q``: per-gene 1D optimal transport (quantile maps) of depth-normalized
  expression, within provisional cell type, plus spatial depth.
* ``t``: entropic OT coupling between scRNA and spatial cells of one type;
  per-gene affine rate maps and residual overdispersion read off the coupling.

The mapper itself never receives spatial inputs; spatial cells only set
generator parameters. Validation and test tiles are never used for fitting.
"""

from __future__ import annotations

import numpy as np
import torch

from augment import Augmenter


PER = 1e3  # Depth-normalized rate unit: counts per 1,000 panel molecules.


def sinkhorn(cost, epsilon=0.05, iterations=300):
    """Balanced entropic OT with uniform marginals, in the log domain."""
    cost = cost / cost.median().clamp_min(1e-8)
    n, m = cost.shape
    log_a = torch.full((n,), -np.log(n), dtype=cost.dtype, device=cost.device)
    log_b = torch.full((m,), -np.log(m), dtype=cost.dtype, device=cost.device)
    f, g = torch.zeros_like(log_a), torch.zeros_like(log_b)
    kernel = -cost / epsilon
    for _ in range(iterations):
        f = log_a - torch.logsumexp(kernel + g[None, :], 1)
        g = log_b - torch.logsumexp(kernel + f[:, None], 0)
    return (kernel + f[:, None] + g[None, :]).exp()


def gamma_noise(shape_like, cv2):
    """Mean-one gamma multipliers with squared coefficient of variation cv2."""
    cv2 = cv2.expand(shape_like.shape)
    active = cv2 > 1e-6
    shape = (1 / cv2.clamp_min(1e-6)).clamp(max=1e4)
    draw = torch._standard_gamma(shape) / shape
    return torch.where(active, draw, torch.ones_like(draw))


def stochastic_round(values):
    floor = values.floor()
    return floor + (torch.rand_like(values) < values - floor).float()


class RealisticAugmenter:
    """Apply a frozen, named noise policy; ``labels`` index ``tables['labels']``."""

    families = {"none", "a2", "a5", "m", "q", "t", "mix"}

    def __init__(self, policy, tables, calibration, device="cpu"):
        if policy["family"] not in self.families:
            raise ValueError(f"Unknown noise family: {policy['family']}")
        self.policy, self.device = policy, device
        self.t = {k: torch.as_tensor(np.asarray(tables[k]), dtype=torch.float32, device=device)
                  for k in tables.files if k != "labels"}
        self.a2 = Augmenter("A2", calibration, device)
        self.a5 = Augmenter("A5", calibration, device)
        self.members = [RealisticAugmenter(p, tables, calibration, device) for p in policy.get("members", [])]

    def __call__(self, x, strength, labels):
        p = self.policy
        if strength <= 0 or p["family"] == "none":
            return x
        if p["family"] == "mix":
            member = self.members[int(torch.randint(len(self.members), ()))]
            return member(x, strength, labels)
        if p["family"] == "a2":
            y = self.a2(x, strength)
        elif p["family"] == "a5":
            y = self.a5(x, strength * p.get("scale", 1.))
        else:
            scale = strength * p.get("scale", 1.) * self.jitter(len(x), p.get("jitter"))
            depth = self.depth(labels)
            y = {"m": self.mechanistic, "q": self.quantile, "t": self.coupled}[p["family"]](x, labels, depth, scale)
            if p.get("spill", 0) > 0 and p["family"] != "m":
                y = y + self.spillover(labels, depth, p["spill"] * scale * self.t["spill_rate"])
        if p.get("mask", 0) > 0:
            y = y * (torch.rand(1, x.shape[1], device=x.device) >= p["mask"] * strength)
        return y

    def jitter(self, n, bounds):
        if bounds is None:
            return torch.ones(n, 1, device=self.device)
        low, high = bounds
        return low + (high - low) * torch.rand(n, 1, device=self.device)

    def depth(self, labels):
        """Draw input-panel depth from the provisional type's spatial training cells."""
        table = self.t["depth_quantiles"][labels]
        position = torch.rand(len(labels), device=self.device) * (table.shape[1] - 1)
        low = position.floor().long().clamp(max=table.shape[1] - 2)
        weight = (position - low)[:, None]
        rows = torch.arange(len(labels), device=self.device)
        return ((1 - weight[:, 0]) * table[rows, low] + weight[:, 0] * table[rows, low + 1])[:, None]

    def neighbor_profiles(self, labels):
        types = torch.multinomial(self.t["adjacency"][labels], 1)[:, 0]
        bank = self.t["profile_bank"]
        pick = torch.randint(bank.shape[1], (len(labels),), device=self.device)
        return bank[types, pick]

    def spillover(self, labels, depth, amount):
        rate = amount * torch._standard_gamma(torch.full_like(depth, 2.)) / 2
        return torch.poisson(rate * depth * self.neighbor_profiles(labels))

    def mechanistic(self, x, labels, depth, scale):
        p = self.policy
        proportions = x / x.sum(1, keepdim=True).clamp_min(1)
        gene = p.get("gene", "none")
        if gene != "none":
            factor = {"global": self.t["gene_global"][None, :], "type": self.t["gene_type"][labels],
                      "type_epi": self.t["gene_type_epi"][labels]}[gene]
            proportions = proportions * factor.pow(scale)
            proportions = proportions / proportions.sum(1, keepdim=True).clamp_min(1e-12)
        mu = depth * proportions
        if p.get("od", 0) > 0:
            mu = mu * gamma_noise(mu, p["od"] * scale * self.t["overdispersion"][None, :])
        y = torch.poisson(mu)
        if p.get("zi", 0) > 0:
            drop = (p["zi"] * scale * self.t["dropout"][None, :]).clamp(max=.95)
            y = y * (torch.rand_like(y) >= drop)
        if p.get("ambient", 0) > 0:
            rate = p["ambient"] * scale * self.t["ambient_rate"] * torch._standard_gamma(torch.full_like(depth, 2.)) / 2
            y = y + torch.poisson(rate * depth * self.t["ambient_profile"][None, :])
        if p.get("spill", 0) > 0:
            y = y + self.spillover(labels, depth, p["spill"] * scale * self.t["spill_rate"])
        if p.get("merge", 0) > 0:
            merged = torch.rand(len(x), 1, device=x.device) < (p["merge"] * scale * self.t["merge_rate"]).clamp(max=.5)
            beta = .2 + .3 * torch.rand(len(x), 1, device=x.device)
            y = y + merged * torch.poisson(beta / (1 - beta) * depth * self.neighbor_profiles(labels))
        return y

    def quantile(self, x, labels, depth, scale):
        """Rank-preserving per-gene transport; ties are randomized within their mass."""
        kind = self.policy.get("maps", "type")
        rates = x / x.sum(1, keepdim=True).clamp_min(1) * PER
        out = torch.empty_like(rates)
        source, target = self.t[f"quantile_source_{kind}"], self.t[f"quantile_spatial_{kind}"]
        for label in labels.unique():
            rows = torch.nonzero(labels == label)[:, 0]
            values = rates[rows].T.contiguous()
            src = (source[label] if source.dim() == 3 else source).contiguous()
            dst = (target[label] if target.dim() == 3 else target).contiguous()
            left = torch.searchsorted(src, values, right=False)
            right = torch.searchsorted(src, values, right=True)
            u = (left + torch.rand_like(values) * (right - left)) / src.shape[1]
            index = (u * dst.shape[1]).long().clamp(0, dst.shape[1] - 1)
            mapped = torch.gather(dst, 1, index).T
            # strength/scale interpolates between the identity and the full transport.
            mix = scale[rows].clamp(max=1)
            out[rows] = (1 - mix) * values.T + mix * mapped
        return stochastic_round(out * depth / PER)

    def coupled(self, x, labels, depth, scale):
        kind = self.policy.get("maps", "type")
        rates = x / x.sum(1, keepdim=True).clamp_min(1) * PER
        slope, intercept = self.t[f"ot_slope_{kind}"][labels], self.t[f"ot_intercept_{kind}"][labels]
        mix = scale.clamp(max=1)
        mapped = (1 - mix) * rates + mix * (intercept + slope * rates)
        mu = mapped * depth / PER
        mu = mu * gamma_noise(mu, scale * self.t[f"ot_cv2_{kind}"][labels])
        return torch.poisson(mu)
