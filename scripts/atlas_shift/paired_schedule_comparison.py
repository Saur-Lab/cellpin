"""Paired donor intervals against the four-view ramp at matched checkpoints."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import load,dump


def donors(directory):
    pieces=[]
    columns=['seed','split','group_key','group','stress','level','reference_recall']
    for part in pd.read_csv(directory/'groups.csv',usecols=columns,chunksize=100000):
        pieces.append(part[(part.split=='test')&(part.group_key=='donor_id')])
    frame=pd.concat(pieces,ignore_index=True)
    return frame.groupby(['seed','stress','level','group']).reference_recall.mean().reset_index()


def compare(root):
    root=Path(root); cfg=load(root/'snapshot/followup.json'); baseline=Path(cfg['comparison_root'])
    candidate=cfg['selection_models'][0]; control=cfg['comparison_models'][0]
    rng=np.random.default_rng(20261004); rows=[]; availability={}
    for checkpoint in ('best','robust','last'):
        pairs=[]
        for seed in cfg['seeds']:
            paths=[base/f'evaluations/{name}_seed{seed}_{checkpoint}' for base,name in [(root,candidate),(baseline,control)]]
            if not all(p.exists() and load(p/'status.json')['status']=='complete' for p in paths):
                availability[checkpoint]='not available for all three paired seeds'; pairs=[]; break
            a,b=[donors(p) for p in paths]
            keys=['seed','stress','level','group']
            merged=a.merge(b,on=keys,suffixes=('_new','_ramp'),validate='one_to_one')
            if len(merged)!=len(a) or len(merged)!=len(b): raise ValueError('Unpaired donor conditions')
            merged['difference']=merged.reference_recall_new-merged.reference_recall_ramp; pairs.append(merged)
        if not pairs: continue
        availability[checkpoint]='three paired seeds'
        for (stress,level),part in pd.concat(pairs).groupby(['stress','level']):
            delta=part.groupby('group').difference.mean().to_numpy()
            boot=rng.choice(delta,(2000,len(delta)),replace=True).mean(1)
            rows.append(dict(checkpoint=checkpoint,stress=stress,level=level,difference=delta.mean(),
                ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),donors=len(delta),seeds=3,
                baseline=f'{control} {checkpoint}',candidate=f'{candidate} {checkpoint}'))
    out=root/'report'; out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'paired_ramp_comparison.csv',index=False)
    dump(out/'paired_ramp_comparison.json',{'availability':availability,'interpretation':'Exploratory paired donor bootstrap after averaging paired draws and training seeds within donor. Same checkpoint policy on both sides. Intervals do not include model-selection uncertainty or establish independent replication.'})
    print(out/'paired_ramp_comparison.csv',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);compare(p.parse_args().root)
