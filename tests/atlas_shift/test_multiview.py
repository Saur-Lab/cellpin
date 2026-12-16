"""Independent views, normalized objectives, and gradient contracts."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/atlas_shift'))
from train import training_views, view_losses
from augment import Augmenter


def test_four_views_are_independent_draws_of_original_counts():
    x = torch.full((200, 10), 20.)
    calls = []
    aug = Augmenter('A2', {'depth_samples':[1.], 'gene_factors':[1.]*10, 'contamination_samples':[0.], 'profiles':[[.1]*10]})
    def draw(v):
        assert v is x
        calls.append(v)
        return aug(v, .8)
    torch.manual_seed(11)
    views = training_views(x, draw, 'clean_corrupted', 3)
    assert len(calls) == 3 and views[0] is x
    assert torch.equal(x, torch.full_like(x, 20))
    assert all(not torch.equal(views[i], views[j]) for i in range(4) for j in range(i+1,4))
    assert all(torch.all((v >= 0) & (v <= x)) for v in views)


def test_two_view_objective_is_preserved_and_all_four_get_gradients():
    target = torch.randn(5, 3)
    a, b = torch.randn(5,3), torch.randn(5,3)
    actual = view_losses([a,b], target)
    expected = (.5*(F.mse_loss(a,target)+F.mse_loss(b,target)), F.mse_loss(a,b),
                1-.5*(F.cosine_similarity(a,target).mean()+F.cosine_similarity(b,target).mean()))
    for x,y in zip(actual,expected): torch.testing.assert_close(x,y)
    predictions = [torch.randn(5,3,requires_grad=True) for _ in range(4)]
    sum(view_losses(predictions,target)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in predictions)


def test_four_view_loss_scale_is_average_not_sum():
    target = torch.zeros(1,2)
    predictions = [torch.full((1,2),float(i)) for i in range(4)]
    distill, consistency, _ = view_losses(predictions,target)
    torch.testing.assert_close(distill, torch.tensor(3.5))
    torch.testing.assert_close(consistency, torch.tensor(20/6))
