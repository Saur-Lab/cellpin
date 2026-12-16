"""Show fixed-suite validation progress alongside changing loss penalties."""
import argparse
import html
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from common import load,dump


def report(root):
    root=Path(root);cfg=load(root/'snapshot/followup.json');out=root/'report'
    candidate=cfg['selection_models'][0]; baseline=Path(cfg['comparison_root']); curves=[]
    for name,base,model in [('Ramped corruption',baseline,cfg['comparison_models'][0]),('Full corruption from epoch 1',root,candidate)]:
        for seed in cfg['seeds']:
            curves.append(pd.read_csv(base/f'runs/{model}_seed{seed}/learning_curve.csv').assign(design=name,seed=seed))
    d=pd.concat(curves,ignore_index=True)
    d['weighted_consistency']=d.augmentation_strength*d.consistency
    d['weighted_cosine']=.1*d.augmentation_strength*d.cosine
    d.to_csv(out/'loss_schedule_diagnostics.csv',index=False)
    plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    for design,color in [('Ramped corruption','#009E73'),('Full corruption from epoch 1','#CC79A7')]:
        g=d[d.design==design].groupby('epoch').robustness_score.agg(['mean','std'])
        axes[0].plot(g.index+1,100*g['mean'],c=color,label=design,lw=1.2)
        axes[0].fill_between(g.index+1,100*(g['mean']-g['std']),100*(g['mean']+g['std']),color=color,alpha=.15)
    axes[0].set(xlabel='Epoch',ylabel='Validation mean recall (%)',title='a  Fixed validation conditions');axes[0].legend(fontsize=6)
    current=d[d.design=='Full corruption from epoch 1'].groupby('epoch').mean(numeric_only=True)
    current=current.loc[current.index>=9]
    for metric,label,color in [('distill','Coordinate MSE','#0072B2'),('weighted_consistency','Weighted consistency','#E69F00'),('weighted_cosine','Weighted cosine','#009E73'),('train_loss','Total objective','#333333')]:
        axes[1].plot(current.index+1,current[metric],color=color,label=label,lw=1.1)
    axes[1].set(xlabel='Epoch',ylabel='Mean training loss',title='b  Loss components · constant corruption');axes[1].legend(fontsize=6)
    for ext in ('pdf','svg','png'):fig.savefig(out/f'fig8_objective_tradeoff.{ext}',dpi=350,bbox_inches='tight')
    plt.close(fig)
    caption=('Validation uses the same fixed clean/75%/50%/25%-retention suite at every epoch; lines and bands show mean and SD across three seeds. '
      'The right panel begins at epoch 10 and decomposes the constant-corruption training objective. Input-corruption strength is fixed at one, but consistency and cosine coefficients still increase under the original loss schedule. '
      'A flat coordinate loss or a rising total objective therefore does not, by itself, identify an architecture capacity limit. Best checkpoints remain source-validation selected; these curves do not select on test or spatial data.')
    manifest=load(out/'figure_manifest.json');manifest['captions']['fig8_objective_tradeoff']=caption;dump(out/'figure_manifest.json',manifest)
    index=out/'index.html'
    with index.open('a') as f:f.write('<h2>Loss schedule and validation progress</h2><img src="fig8_objective_tradeoff.png"><p>'+html.escape(caption)+'</p><p><a href="fig8_objective_tradeoff.pdf">PDF</a> · <a href="fig8_objective_tradeoff.svg">SVG</a></p>')
    status=load(out/'status.json');status['publication_figures']=len(list(out.glob('fig*.pdf')));dump(out/'status.json',status)
    print(out/'fig8_objective_tradeoff.pdf',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);report(p.parse_args().root)
