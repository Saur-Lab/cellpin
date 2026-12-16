"""Scientific invariants for weighted views, diverse corruptions, and local loss."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/atlas_shift'))
from experiment_objectives import DiverseAugmenter,neighborhood_kl
from train import training_views,view_losses,train
from common import dump,load


def calibration(n):
    return dict(depth_samples=[.5,1,1.5],gene_factors=[.7]*n,contamination_samples=[0,.05],profiles=[[1/n]*n])


@pytest.mark.parametrize('policy',sorted(DiverseAugmenter.policies))
def test_corruptions_redraw_without_mutating_clean_anchor(policy):
    x=torch.full((256,10),20.); x[:,0]=0; saved=x.clone()
    aug=DiverseAugmenter(policy,calibration(10))
    assert torch.equal(aug(x,0),x)
    views=training_views(x,lambda a:aug(a,1),'clean_corrupted',3)
    assert views[0] is x and torch.equal(saved,x)
    assert all(torch.isfinite(v).all() and (v>=0).all() and torch.equal(v,v.round()) for v in views)
    assert all(not torch.equal(views[i],views[j]) for i in range(4) for j in range(i+1,4))


def test_clean_weight_is_exact_and_consistency_stays_symmetric():
    target=torch.ones(1,2)
    ps=[torch.full((1,2),float(i),requires_grad=True) for i in range(4)]
    d,c,_=view_losses(ps,target,.5)
    assert float(d.detach())==pytest.approx(.5*1+(0+1+4)/6)
    torch.testing.assert_close(c,view_losses(ps,target,.25)[1])
    d.backward()
    assert ps[0].grad.abs().sum()>0 and ps[-1].grad.abs().sum()>0


def test_local_loss_matches_original_geometry_and_has_finite_gradient():
    torch.manual_seed(1)
    target=torch.randn(8,3); bank=torch.cat([target,torch.randn(50,3)])
    scale=torch.tensor([1.,3.,.2])
    exact=neighborhood_kl(target,target,bank,scale)
    assert abs(float(exact))<1e-5
    p=(target+1).requires_grad_(); loss=neighborhood_kl(p,target,bank,scale)
    assert loss>exact
    loss.backward(); assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    torch.testing.assert_close(loss.detach(),neighborhood_kl(p.detach()*scale,target*scale,bank*scale,torch.ones(3)))


def test_campaign_training_target_checkpoint_probes_and_training_only_bank(tmp_path):
    rng=np.random.default_rng(12); data=tmp_path/'data'; data.mkdir()
    x=rng.poisson(5,(120,10)).astype('float32'); z=rng.normal(size=(120,3)).astype('float32')
    np.save(data/'source_x.npy',x); np.save(data/'source_z.npy',z)
    pd.DataFrame({'split':['train']*80+['val']*20+['test']*20}).to_csv(data/'source_obs.csv',index=False)
    dump(tmp_path/'calibration.json',calibration(10))
    cfg=load(Path(__file__).resolve().parents[2]/'results/atlas-shift-lung-cancer-20261002/snapshot/config.json')
    cfg.update(epochs=3,hidden=16,blocks=2,batch_size=32,reference_cells=40,validation_cells=20,
        corrupted_views=3,corruption_schedule='constant',clean_supervision_weight=.5,
        corruption_policy='stratified',neighborhood_weight=.1,fixed_loss_probes=True,
        consistency_ramp_cap=.3)
    def hook(net,epoch,pred,vi,bi):
        return dict(save_target=True,target_score=.5)
    out=tmp_path/'run'
    train(cfg,data,tmp_path/'calibration.json',out,'A2',11,'cpu',validation_hook=hook)
    assert load(out/'status.json')['reload_verified']
    assert (out/'target.pt').exists()
    assert (np.load(out/'neighborhood_bank_indices.npy')<80).all()
    curve=pd.read_csv(out/'learning_curve.csv')
    assert (curve.input_augmentation_strength==1).all()
    assert (curve.consistency_coefficient<=.3).all()
    assert np.isfinite(curve.probe_val_clean_mse).all()
    assert (curve.neighborhood>0).all()


def test_frozen_design_has_controls_and_three_seeds_per_arm():
    cfg=load(Path(__file__).resolve().parents[2]/'configs/studies/atlas_robustness_campaign_lung.json')
    assert len(cfg['variants'])==32 and cfg['seeds']==[11,22,33]
    assert len({v['name'] for v in cfg['variants']})==32
    assert all(v['curve']=='constant' for v in cfg['variants'])
    control=next(v for v in cfg['variants'] if v['name']=='B_c25_s100')['training_overrides']
    assert control==dict(clean_supervision_weight=.25,consistency_weight=1.)
    assert len([v for v in cfg['variants'] if v['stage']=='diversity'])==7


def test_report_accepts_active_stage_status(tmp_path):
    from robustness_campaign import report
    dump(tmp_path/'snapshot/followup.json',dict(original=str(tmp_path),seeds=[11,22,33]))
    record=dict(id='example_seed11',variant={'stage':'balance'},checkpoints=['target'])
    dump(tmp_path/'records.json',[record]); dump(tmp_path/'tasks.json',[record])
    dump(tmp_path/'run_status/example_seed11.json',dict(status='running',stage='evaluation'))
    report(tmp_path)
    status=load(tmp_path/'report/run_status.json')[0]
    assert status['experiment_stage']=='balance' and status['stage']=='evaluation'
    assert load(tmp_path/'report/status.json')['counts']=={'running':1}
