"""Label realized fixed-corruption severity explicitly in diagnostic figures."""
import argparse
import html
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import dump,load


def refresh(root):
    root=Path(root); cfg=load(root/'snapshot/followup.json'); out=root/'report'
    candidate=cfg['selection_models'][0]
    x=np.load(Path(cfg['original'])/'data/source_x.npy',mmap_mode='r')
    retentions={}
    seed=cfg['presentation_seed']
    for role in ('train','val'):
        path=root/f'runs/{candidate}_seed{seed}/probe_{role}.npz'
        with np.load(path) as p:
            retentions[role]=float(np.mean(p['corrupted'].sum(1)/np.maximum(x[p['index']].sum(1),1)))
    curves=pd.concat([pd.read_csv(root/f'runs/{candidate}_seed{s}/learning_curve.csv').assign(seed=s) for s in cfg['seeds']],ignore_index=True)
    plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    for ax,condition in zip(axes,('clean','corrupted')):
        for role,color in (('train','#0072B2'),('val','#D55E00')):
            g=curves.groupby('epoch')[f'probe_{role}_{condition}_mse'].agg(['mean','std'])
            label={'train':'Training','val':'Validation'}[role]
            if condition=='corrupted': label+=f' ({retentions[role]:.0%} counts retained)'
            ax.plot(g.index+1,g['mean'],color=color,label=label,lw=1.2)
            ax.fill_between(g.index+1,g['mean']-g['std'],g['mean']+g['std'],color=color,alpha=.12)
        ax.set(xlabel='Epoch',ylabel='Standardized coordinate MSE',title=f'Fixed {condition} inputs',yscale='log')
        ax.legend(fontsize=6)
    for ext in ('pdf','svg','png'): fig.savefig(out/f'fig7_fixed_loss_probes.{ext}',dpi=350,bbox_inches='tight')
    plt.close(fig)
    caption=(f'Fixed 3,000-cell source-training and validation cohorts; EMA inference without dropout. Mean and SD across three seeds. '
      f'Clean curves support train/validation fit comparisons. Each corrupted cohort uses its own saved A2 draw, with mean retained counts {retentions["train"]:.1%} for training and {retentions["val"]:.1%} for validation. '
      'Therefore, the vertical gap between corrupted train/validation curves is confounded by realized corruption severity; compare epochs or models within each fixed cohort instead. '
      'The five-draw, fixed-retention validation suite remains the checkpoint-selection endpoint.')
    manifest=load(out/'figure_manifest.json'); old=manifest['captions']['fig7_fixed_loss_probes']
    manifest['captions']['fig7_fixed_loss_probes']=caption;manifest['fixed_probe_retention']=retentions
    dump(out/'figure_manifest.json',manifest)
    index=out/'index.html';index.write_text(index.read_text().replace(html.escape(old),html.escape(caption)))
    dump(out/'fixed_probe_retention.json',retentions)
    print('Refreshed fixed-cohort diagnostics with explicit realized severities',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);refresh(p.parse_args().root)
