"""Evaluate saved ramp checkpoints on the constant-run fixed loss probes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import load
from followup import network
from train import predict


def run(root):
    root=Path(root); cfg=load(root/'snapshot/followup.json')
    original=Path(cfg['original']); controls=Path(cfg['comparison_root'])
    x=np.load(original/'data/source_x.npy',mmap_mode='r'); z=np.load(original/'data/source_z.npy',mmap_mode='r')
    records=[]
    for seed in cfg['seeds']:
        # Every seed uses identical fixed cohorts/draws; seed 11 is already saved.
        probe_root=root/f'runs/{cfg["selection_models"][0]}_seed11'
        for checkpoint in ('best','robust','last'):
            path=controls/f'runs/A2_fourview_seed{seed}/{checkpoint}.pt'
            if not path.exists(): continue
            net,ck=network(path,'cpu'); scales=net.z_sigma.cpu().numpy()
            row={'model':'A2_fourview','seed':seed,'checkpoint':checkpoint,'epoch':ck['epoch']}
            for role in ('train','val'):
                with np.load(probe_root/f'probe_{role}.npz') as probe:
                    ids=probe['index']; corrupted=probe['corrupted']
                for condition,values in (('clean',x[ids]),('corrupted',corrupted)):
                    pred=predict(net,values,'cpu',batch=1024)
                    row[f'probe_{role}_{condition}_mse']=float(np.mean(((pred-z[ids])/scales)**2))
            records.append(row)
            pd.DataFrame(records).to_csv(root/'control_fixed_loss_probes.csv',index=False)
            print(row,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); run(p.parse_args().root)
