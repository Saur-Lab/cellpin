"""Training-only augmentation diversity and local atlas geometry objectives."""
import torch
import torch.nn.functional as F
from augment import Augmenter


class DiverseAugmenter:
    policies = {'a2', 'balanced_depth', 'gene_capture', 'mild_mix', 'diverse_mix',
                'stratified', 'calibrated_mild', 'calibrated_full'}

    def __init__(self, policy, calibration, device='cpu'):
        if policy not in self.policies:
            raise ValueError(policy)
        self.policy = policy
        self.a2 = Augmenter('A2', calibration, device)
        self.a5 = Augmenter('A5', calibration, device)
        self.calls = 0

    def __call__(self, x, strength):
        if strength <= 0:
            return x
        policy = self.policy
        if policy == 'a2':
            return self.a2(x, strength)
        if policy.startswith('calibrated_'):
            return self.a5(x, strength * (.3 if policy == 'calibrated_mild' else 1.))
        if policy == 'stratified':
            kind = ('depth', 'gene', 'contamination')[self.calls % 3]
            self.calls += 1
        elif policy in ('mild_mix', 'diverse_mix'):
            kind = ('depth', 'gene', 'mask', 'contamination')[int(torch.randint(4, (), device=x.device))]
        else:
            kind = 'gene' if policy == 'gene_capture' else 'depth'
        mild = policy == 'mild_mix'
        # Every view starts from original counts; cell retention is redrawn each call.
        low = .5 if mild else .2
        retention = low + (1-low)*torch.rand(len(x), 1, device=x.device)
        if kind == 'gene':
            # Shared gene-wise capture efficiency is redrawn for each view/batch.
            retention = retention * (.6 + .4*torch.rand(1, x.shape[1], device=x.device)
                                     if mild else .2 + .8*torch.rand(1, x.shape[1], device=x.device))
        probability = 1-strength*(1-retention)
        y = torch.binomial(x, probability.expand_as(x))
        if kind == 'mask':
            rate = (.1 if mild else .25)*strength
            y = y * (torch.rand(1, x.shape[1], device=x.device) >= rate)
        if kind == 'contamination':
            # Mild cell mixing; donor molecules never come from validation/spatial cells.
            donor = x[torch.randperm(len(x), device=x.device)]
            profile = donor / donor.sum(1, keepdim=True).clamp_min(1)
            rho = torch.rand(len(x), 1, device=x.device) * (.05 if mild else .15)*strength
            y = y + torch.poisson(y.sum(1, keepdim=True)*rho/(1-rho)*profile)
        return y


def neighborhood_kl(prediction, target, bank, target_std, temperature=.1):
    """Match soft train-atlas neighbors in original, unstandardized geometry.

    All inputs except target_std are standardized. A fixed train-only bank is
    shared between runs. Self/coincident anchors are excluded from both sides.
    The target's 15th-neighbor squared distance sets a detached per-cell scale.
    """
    target, bank = target.detach().float(), bank.detach().float()
    with torch.no_grad():
        distances = torch.cdist(target*target_std, bank*target_std).square()
        excluded = distances < 1e-6
        distances = distances.masked_fill(excluded, float('inf'))
        scale = distances.kthvalue(min(15, len(bank)-1), dim=1).values.clamp_min(1e-4)*temperature
        qlog = (-distances/scale[:, None]).log_softmax(1)
        q = qlog.exp()
    logits = -torch.cdist(prediction.float()*target_std, bank*target_std).square()/scale[:, None]
    plog = logits.masked_fill(excluded, float('-inf')).log_softmax(1)
    # Avoid zero times infinity for excluded anchors.
    return (q*(qlog.masked_fill(excluded, 0)-plog.masked_fill(excluded, 0))).sum(1).mean()
