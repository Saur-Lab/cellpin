"""Six prespecified augmentation arms for the fixed-atlas study."""

from __future__ import annotations

import torch


class Augmenter:
    def __init__(self, arm, calibration, device="cpu"):
        self.arm = arm
        self.depth = torch.as_tensor(calibration["depth_samples"], dtype=torch.float32, device=device)
        self.gene = torch.as_tensor(calibration["gene_factors"], dtype=torch.float32, device=device)
        self.contamination = torch.as_tensor(calibration["contamination_samples"], dtype=torch.float32, device=device)
        self.profiles = torch.as_tensor(calibration["profiles"], dtype=torch.float32, device=device)

    def __call__(self, x, strength):
        if self.arm == "A0" or strength <= 0:
            return x
        if self.arm == "A1":
            # Exact ordering and rates in CellPin.compute_losses_emb.
            x = torch.poisson(x * (1 - torch.rand(1, device=x.device) * 0.4 * strength))
            x = torch.poisson(x * (1 - torch.rand(len(x), 1, device=x.device) * 0.85 * strength))
            alpha = torch.rand(len(x), 1, device=x.device) * 0.3 * strength
            return (1 - alpha) * x + alpha * x[torch.randperm(len(x), device=x.device)]
        if self.arm == "A2":
            eff = 1 - torch.rand(1, device=x.device) * 0.4 * strength
            eff = eff * (1 - torch.rand(len(x), 1, device=x.device) * 0.85 * strength)
            return torch.binomial(x, eff.expand_as(x))
        # Continuous identity limit: downsample by binomial; increases add Poisson
        # increments. This explicitly does not create source-zero signal genes.
        depth = self.depth[torch.randint(len(self.depth), (len(x), 1), device=x.device)]
        factor = depth if self.arm == "A3" else depth * self.gene[None, :]
        factor = 1 + strength * (factor - 1)
        y = torch.binomial(x, factor.clamp(max=1).expand_as(x))
        y = y + torch.poisson(x * (factor - 1).clamp(min=0))
        if self.arm == "A5":
            rho = self.contamination[torch.randint(len(self.contamination), (len(x), 1), device=x.device)] * strength
            profile = self.profiles[torch.randint(len(self.profiles), (len(x),), device=x.device)]
            # rho denotes fraction of the expected final molecules from neighbors.
            y = y + torch.poisson(y.sum(1, keepdim=True) * rho / (1 - rho).clamp_min(0.5) * profile)
        return y
