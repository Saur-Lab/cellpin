"""Experiment-only input encodings, applied after raw-count augmentation."""
import torch
from cellpin.models.atlas_match import AtlasMatchNet


def positive_ranks(counts):
    """Ascending average ranks among detected genes, divided by their number.

    Zeros remain zero; ties are never broken by panel order. All-zero cells
    remain finite zeros. Any positive scalar multiplication of a cell leaves
    its encoding unchanged. This does not remove sampling or gene-specific noise.
    """
    x = counts.float()
    values, order = x.sort(dim=1)
    positions = torch.arange(1, x.shape[1]+1, device=x.device).expand_as(values)
    starts = torch.ones_like(values, dtype=torch.bool)
    ends = torch.ones_like(starts)
    starts[:, 1:] = values[:, 1:] != values[:, :-1]
    ends[:, :-1] = values[:, :-1] != values[:, 1:]
    first = torch.where(starts, positions, 0).cummax(dim=1).values
    last = torch.where(ends, positions, x.shape[1]+1).flip([1]).cummin(dim=1).values.flip([1])
    zeros = (values == 0).sum(1, keepdim=True)
    rank = ((first.float()+last.float())/2-zeros)/(x.shape[1]-zeros).clamp_min(1)
    rank = torch.where(values > 0, rank, 0.)
    return torch.zeros_like(x).scatter(1, order, rank)


class RankAtlasMatchNet(AtlasMatchNet):
    """Accept raw counts everywhere, including evaluation and checkpoint reload."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, log_input=False, **kwargs)

    def forward(self, x_panel):
        return super().forward(positive_ranks(x_panel))
