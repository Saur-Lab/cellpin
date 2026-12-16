"""Rank semantics, count-before-rank ordering, and saved-model consistency."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts/atlas_shift'))
from input_encoding import positive_ranks
from train import make_net, predict, train, training_views
from followup import network
from common import dump, load


def test_ranks_ties_zeros_scale_and_gene_order():
    x = torch.tensor([[0., 2., 2., 8.], [0., 0., 0., 0.], [3., 3., 3., 3.], [0., 0., 5., 0.]])
    expected = torch.tensor([[0., .5, .5, 1.], [0., 0., 0., 0.], [.625]*4, [0., 0., 1., 0.]])
    torch.testing.assert_close(positive_ranks(x), expected)
    torch.testing.assert_close(positive_ranks(x*torch.tensor([[.1],[2.],[10.],[3.]])), expected)
    perm = torch.tensor([3, 1, 0, 2])
    torch.testing.assert_close(positive_ranks(x[:,perm]), expected[:,perm])
    rng = np.random.default_rng(17)
    counts = rng.poisson(2, (100, 316)).astype('float32')
    oracle = np.zeros_like(counts)
    for row, dest in zip(counts, oracle):
        nonzero = row > 0
        dest[nonzero] = rankdata(row[nonzero], method='average')/nonzero.sum()
    np.testing.assert_allclose(positive_ranks(torch.from_numpy(counts)).numpy(), oracle)


def test_raw_counts_are_corrupted_before_each_view_is_ranked():
    x = torch.tensor([[0., 2., 2., 8.]])
    seen = []
    def corrupt(raw):
        assert raw is x
        seen.append(raw.clone())
        return raw*torch.tensor([[1., 1., 0., .25]])
    views = training_views(x, corrupt, 'clean_corrupted', 3)
    assert len(seen) == 3
    torch.testing.assert_close(positive_ranks(views[1]), torch.tensor([[0., .75, 0., .75]]))
    assert not torch.equal(positive_ranks(views[1]), positive_ranks(x))


@pytest.mark.parametrize('encoding', ['log1p', 'rank'])
def test_training_reload_and_train_only_input_stats(tmp_path, encoding):
    rng = np.random.default_rng(12)
    data = tmp_path/'data'; data.mkdir()
    x = rng.poisson(3, (120, 10)).astype('float32')
    x[80:, 0] = 1000  # Held-out statistics must not affect normalization.
    z = rng.normal(size=(120, 3)).astype('float32')
    np.save(data/'source_x.npy', x); np.save(data/'source_z.npy', z)
    pd.DataFrame({'split':['train']*80+['val']*20+['test']*20}).to_csv(data/'source_obs.csv', index=False)
    dump(tmp_path/'calibration.json', dict(depth_samples=[.5,1,1.5],gene_factors=[.7]*10,
        contamination_samples=[0,.05],profiles=[[.1]*10]))
    cfg = load(Path(__file__).resolve().parents[2]/'results/atlas-shift-lung-cancer-20261002/snapshot/config.json')
    cfg.update(epochs=3,hidden=16,blocks=2,batch_size=32,reference_cells=40,validation_cells=20,
        corrupted_views=3,corruption_schedule='constant',clean_supervision_weight=.25,
        consistency_weight=.3,corruption_policy='diverse_mix',fixed_loss_probes=True,input_encoding=encoding)
    out = tmp_path/'run'
    train(cfg,data,tmp_path/'calibration.json',out,'A2',11,'cpu',
          validation_hook=lambda *args:dict(save_target=True,target_score=.5))
    assert load(out/'status.json')['reload_verified']
    net, checkpoint = network(out/'target.pt', 'cpu')
    transformed = positive_ranks(torch.from_numpy(x[:80])).numpy() if encoding=='rank' else np.log1p(x[:80])
    np.testing.assert_allclose(net.x_mean.numpy(), transformed.mean(0))
    np.testing.assert_allclose(net.x_std.numpy(), np.maximum(transformed.std(0),1e-6))
    assert checkpoint['config']['input_encoding'] == encoding
    output = predict(net, x[80:], 'cpu', batch=7)
    assert np.isfinite(output).all()
    if encoding=='rank':
        np.testing.assert_allclose(output, predict(net, x[80:]*7, 'cpu', batch=7), atol=1e-6)
    torch.manual_seed(10); baseline = make_net({**cfg, 'input_encoding':'log1p'},10,3)
    assert sum(p.numel() for p in net.parameters()) == sum(p.numel() for p in baseline.parameters())


def test_rank_design_has_matched_log_controls():
    cfg = load(Path(__file__).resolve().parents[2]/'configs/studies/atlas_rank_inputs_lung.json')
    assert cfg['seeds'] == [11,22,33] and len(cfg['variants']) == 4
    overrides = [v['training_overrides'] for v in cfg['variants']]
    assert {(v['input_encoding'],v['corruption_policy']) for v in overrides} == {
        (encoding,policy) for encoding in ('rank','log1p') for policy in ('a2','diverse_mix')}
    assert all(v['clean_supervision_weight']==.25 and v['consistency_weight']==.3 for v in overrides)
