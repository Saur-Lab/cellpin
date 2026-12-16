"""Run, map, and log the predeclared spatial-mapping robustness campaign."""
import argparse
import fcntl
import html
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from common import dump, load, digest
from followup import network, paths
from schedule_sweep import run_task
from train import predict


def selected_checkpoint(record):
    for ck in ('target','robust','best'):
        if (Path(record['run'])/f'{ck}.pt').exists():
            return ck
    raise FileNotFoundError(record['run'])


def full_mapping(root,record,device='cuda'):
    from sklearn.neighbors import NearestNeighbors
    root,cfg,original=paths(root)
    ck=selected_checkpoint(record)
    checkpoint=Path(record['run'])/f'{ck}.pt'
    out=root/'spatial_full'/record['id']; out.mkdir(parents=True,exist_ok=True)
    net,_=network(checkpoint,device)
    data=original/'data'
    x=np.load(data/'spatial_x.npy',mmap_mode='r')
    obs=pd.read_csv(data/'spatial_obs.csv')
    prediction=predict(net,x,device,batch=1024)
    if not np.isfinite(prediction).all(): raise ValueError('Nonfinite mapping')
    bank=np.load(root/'prepared/reference_indices.npy')
    z=np.load(data/'source_z.npy',mmap_mode='r')
    distance,neighbors=NearestNeighbors(n_neighbors=15,n_jobs=1).fit(z[bank]).kneighbors(prediction)
    sx=np.load(data/'source_x.npy',mmap_mode='r')
    sh=np.load(data/'source_heldout.npy',mmap_mode='r')[bank]
    ph=np.load(data/'spatial_heldout.npy',mmap_mode='r')
    expected=np.log1p(100*sh/np.maximum(sx[bank].sum(1,keepdims=True),1))[neighbors].mean(1)
    observed=np.log1p(100*ph/np.maximum(x.sum(1,keepdims=True),1))
    np.savez_compressed(out/'mapping.npz',index=np.arange(len(x)),prediction_10d=prediction,
        neighbor_reference_rows=bank[neighbors],neighbor_distances=distance,
        heldout_neighbor_expression=expected,heldout_measured_expression=observed)
    obs.to_csv(out/'cells.csv',index=False)
    dump(out/'status.json',dict(status='complete',checkpoint=ck,checkpoint_sha256=digest(checkpoint),
        cells_mapped=len(x),qc_passing=int((obs.split!='qc_excluded').sum()),
        heldout_genes=load(data/'genes.json')['heldout'],no_decoder=True,
        quantitative_scores='Frozen spatial val/test tiles only; whole-sample export is descriptive.'))


def summarize_run(root,record):
    root=Path(root); entries=[]; donors=[]
    for ck in record['checkpoints']:
        out=Path(record['evaluation_base'])/f"{record['evaluation_model']}_seed{record['seed']}_{ck}"
        if not (out/'status.json').exists() or load(out/'status.json')['status']!='complete': continue
        metrics=pd.read_csv(out/'metrics.csv')
        spatial=pd.read_csv(out/'spatial_metrics.csv')
        selection=load(out/'selection_score.json') if (out/'selection_score.json').exists() else {}
        for split in ('val','test'):
            frame=metrics[metrics.split==split]
            row=dict(model=record['model'],seed=record['seed'],checkpoint=ck,split=split,
                epoch=int(frame.epoch.iloc[0])+1,selection_score=selection.get('target_score'),
                clean_gate=selection.get('clean_gate'),robustness_score=selection.get('robustness_score'))
            for key,stress,level in [('clean','clean',0),('half','thinning',.5),('quarter','thinning',.25),('tenth','thinning',.1)]:
                row[key]=float(frame[(frame.stress==stress)&(frame.level==level)].reference_recall.mean())
            row['target_fraction']=min(row['clean']/.4,row['half']/.3)
            row['both_targets_met']=row['clean']>=.4 and row['half']>=.3
            row['spatial_heldout']=float(spatial[spatial.split==split].heldout_partial_spearman.iloc[0])
            entries.append(row)
        groups=pd.read_csv(out/'groups.csv',usecols=['split','stress','level','draw','group_key','group','reference_recall'])
        groups=groups[(groups.group_key=='donor_id') & ((groups.stress=='clean')|((groups.stress=='thinning')&(groups.level==.5)))]
        groups=groups.groupby(['split','stress','group'],as_index=False).reference_recall.mean()
        groups['model']=record['model']; groups['seed']=record['seed']; groups['checkpoint']=ck
        donors.append(groups)
    directory=root/'summaries'; directory.mkdir(exist_ok=True)
    dump(directory/f"{record['id']}.json",entries)
    if donors: pd.concat(donors).to_csv(directory/f"{record['id']}_donors.csv",index=False)


def execute(root,task):
    root=Path(root); record=load(root/'tasks.json')[task]
    status=root/'run_status'/f"{record['id']}.json"
    started=time.time()
    try:
        dump(status,dict(status='running',stage='training',started=started))
        run_task(root,task,'train')
        dump(status,dict(status='running',stage='evaluation',started=started))
        run_task(root,task,'evaluate')
        summarize_run(root,record)
        dump(status,dict(status='running',stage='whole_spatial_mapping',started=started))
        full_mapping(root,record)
        dump(status,dict(status='complete',seconds=time.time()-started))
    except Exception:
        dump(status,dict(status='failed',traceback=traceback.format_exc(),seconds=time.time()-started))
        raise
    finally:
        summarize_run(root,record)
        report(root)


def figures(root,task):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from schedule_figures import checkpoint_figures
    root,cfg,original=paths(root); record=load(root/'tasks.json')[task]
    status=root/'run_status'/f"{record['id']}.json"
    if not status.exists() or load(status)['status']!='complete':
        dump(root/'figures'/record['id']/'status.json',dict(status='skipped',reason='Run incomplete; see run_status'))
        return
    ck=selected_checkpoint(record)
    checkpoint_figures(root,record,ck)
    out=root/'spatial_full'/record['id']; mapping=np.load(out/'mapping.npz')
    good=pd.read_csv(out/'cells.csv').split.to_numpy()!='qc_excluded'
    xy=np.load(original/'data/spatial_xy.npy')[good]
    genes=load(original/'data/genes.json')['heldout']
    markers=[g for g in ('CD3D','PDGFRA','VSIG4','KIT') if g in genes]
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(len(markers),2,figsize=(7.1,2.5*len(markers)),squeeze=False,layout='constrained')
    scales={}
    for r,gene in enumerate(markers):
        values=[mapping[name][good,genes.index(gene)] for name in ('heldout_measured_expression','heldout_neighbor_expression')]
        vmax=max(.01,*[float(np.quantile(v[v>0],.99)) if (v>0).any() else .01 for v in values])
        scales[gene]=dict(vmin=0,vmax=vmax)
        for c,(v,label) in enumerate(zip(values,('Measured','Atlas-neighbor transferred'))):
            ax=axes[r,c]; order=np.argsort(v,kind='stable')
            artist=ax.scatter(*xy[order].T,c=v[order],s=.2,lw=0,cmap='bwr',vmin=0,vmax=vmax,rasterized=True)
            ax.set(xticks=[],yticks=[],aspect='equal',title=f'{gene} · {label}'); ax.invert_yaxis()
            for spine in ax.spines.values(): spine.set_visible(False)
        fig.colorbar(artist,ax=list(axes[r]),shrink=.6,label='logₑ(1 + 100 × counts / panel depth)')
    for ext in ('png','pdf','svg'): fig.savefig(out/f'tissue_expression.{ext}',dpi=350,bbox_inches='tight')
    plt.close(fig)
    dump(out/'figure_status.json',dict(status='complete',cmap='bwr',zeros_included=True,scales=scales,
        checkpoint=ck,cells=int(good.sum()),markers=markers))
    report(root)


def report(root,final=False):
    root,cfg,original=paths(root); out=root/'report'; out.mkdir(exist_ok=True)
    # Per-run artifacts have unique paths; serialize only the shared dashboard.
    with (root/'report.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=load(root/'records.json'); tasks=load(root/'tasks.json')
        rows=[]
        for path in sorted((root/'summaries').glob('*.json')): rows.extend(load(path))
        frame=pd.DataFrame(rows)
        states=[]
        for r in tasks:
            p=root/'run_status'/f"{r['id']}.json"
            status=load(p) if p.exists() else {'status':'queued'}
            states.append(dict(id=r['id'],experiment_stage=r['variant']['stage'],**status))
        dump(out/'run_status.json',states)
        counts=pd.Series([s['status'] for s in states]).value_counts().to_dict()
        title=html.escape(cfg.get('report_title','Spatial mapping robustness campaign'))
        blocks=['<!doctype html><meta charset="utf-8"><title>'+title+'</title>',
            '<style>body{font:15px system-ui;max-width:1400px;margin:32px auto;padding:20px}table{border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #ddd}img{max-width:100%}</style>',
            '<h1>'+title+'</h1>',
            '<p>Primary purpose: map spatial cells into the frozen atlas. scRNA recall is a source-domain proxy; spatial held-out expression is secondary consistency evidence, not coordinate ground truth. No decoder or transformer.</p>',
            '<p>Targets: clean recall@15 ≥40% and 50%-retained-count recall@15 ≥30%. Three seeds per configuration. Status: '+html.escape(str(counts))+'</p>',
            '<p>Training, validation, and test donors and spatial tiles remain unchanged. Checkpoint target score is min(clean/0.40, half-count/0.30) on the fixed source-validation suite, subject to the existing clean gate. Test and spatial scores never select models. Repeatedly inspected splits make these results exploratory.</p>',
            '<p><a href="../snapshot/followup.json">Frozen design</a> · <a href="../jobs.json">Slurm jobs</a> · <a href="run_status.json">Status/failures</a></p>']
        if cfg.get('input_rule'):
            blocks.append('<p>'+html.escape(cfg['input_rule'])+'</p>')
        selected=None
        if len(frame):
            frame.to_csv(out/'all_endpoints.csv',index=False)
            agg=frame.groupby(['model','checkpoint','split']).agg(seeds=('seed','nunique'),
                clean_mean=('clean','mean'),clean_sd=('clean','std'),half_mean=('half','mean'),half_sd=('half','std'),
                clean_min=('clean','min'),half_min=('half','min'),
                spatial_mean=('spatial_heldout','mean'),spatial_sd=('spatial_heldout','std'),
                target_fraction=('target_fraction','mean'),all_seeds_hit=('both_targets_met','all'),
                validation_selection=('selection_score','mean'),all_clean_gates=('clean_gate','all')).reset_index()
            agg['mean_targets_met']=(agg.clean_mean>=.4)&(agg.half_mean>=.3)
            agg.to_csv(out/'leaderboard.csv',index=False)
            candidates=agg[(agg.checkpoint=='target')&(agg.split=='val')&(agg.seeds==len(cfg['seeds']))&agg.all_clean_gates].sort_values('validation_selection',ascending=False)
            if len(candidates): selected=candidates.iloc[0].replace({np.nan:None}).to_dict()
            dump(out/'selection.json',{'selected':selected,'rule':'Validation-only target score, complete three-seed models, all clean gates pass; never test/spatial.'})
            blocks+=['<h2>Validation-selected candidate</h2><p>'+html.escape(str(selected))+'</p>',
                '<p><a href="leaderboard.csv">Seed summaries CSV</a> · <a href="all_endpoints.csv">Every checkpoint and split CSV</a></p>',
                '<h2>Test endpoints (target-selected checkpoints)</h2>',
                agg[(agg.split=='test')&(agg.checkpoint=='target')].sort_values('model').to_html(index=False,float_format=lambda x:f'{x:.4f}'),
                '<h2>Controls and checkpoint policies</h2>',
                agg[(agg.split=='test')&(agg.checkpoint!='target')].to_html(index=False,float_format=lambda x:f'{x:.4f}')]
            if final:
                publication(root,frame,agg)
                blocks+=['<h2>Source and spatial summary</h2><img src="campaign_summary.png"><p><a href="campaign_summary.pdf">PDF</a> · <a href="campaign_summary.svg">SVG</a> · <a href="paired_donor_intervals.csv">Paired donor intervals</a> · <a href="spatial_seed_stability.csv">Spatial agreement across seeds</a></p>']
        blocks.append('<h2>Every run: spatial mapping, expression, and learning</h2><table><tr><th>Run</th><th>Status</th><th>Artifacts</th></tr>')
        for r,state in zip(tasks,states):
            rid=r['id']; links=[]
            for label,path in [('Learning',f'../runs/{rid}/learning_curve.csv'),('Training config',f'../runs/{rid}/training_config.json'),('Spatial mapping',f'../spatial_full/{rid}/mapping.npz'),('Spatial cell IDs',f'../spatial_full/{rid}/cells.csv'),('Tissue bwr',f'../spatial_full/{rid}/tissue_expression.png')]:
                if (out/path).exists(): links.append(f'<a href="{path}">{label}</a>')
            for ck in r['checkpoints']:
                for name in ('spatial_metrics.csv','spatial_test_genes.csv','metrics.csv'):
                    path=f'../evaluations/{rid}_{ck}/{name}'
                    if (out/path).exists(): links.append(f'<a href="{path}">{ck}: {name}</a>')
                folder=root/'figures'/rid/ck
                for p in sorted(folder.glob('*.png')): links.append(f'<a href="../figures/{rid}/{ck}/{p.name}">{ck}: {p.stem}</a>')
            blocks.append(f'<tr><td>{rid}</td><td>{state["status"]}</td><td>'+ ' · '.join(links)+'</td></tr>')
        blocks.append('</table>')
        temp=out/'index.html.tmp'; temp.write_text('\n'.join(blocks)); temp.replace(out/'index.html')
        dump(out/'status.json',dict(updated_unix=time.time(),counts=counts,final_pass=final,
            all_runs_complete=counts.get('complete',0)==len(tasks),selected=selected))


def publication(root,frame,agg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'report'; cfg=load(root/'snapshot/followup.json')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    test=agg[(agg.split=='test')&(agg.checkpoint=='target')]
    for _,r in test.iterrows():
        stage=next(v['stage'] for v in cfg['variants'] if v['name']==r.model)
        color={'balance':'#0072B2','diversity':'#009E73','capacity':'#D55E00','neighborhood':'#CC79A7'}[stage]
        axes[0].errorbar(100*r.clean_mean,100*r.half_mean,xerr=100*r.clean_sd if np.isfinite(r.clean_sd) else 0,
            yerr=100*r.half_sd if np.isfinite(r.half_sd) else 0,fmt='o',ms=4,color=color,alpha=.8)
        axes[1].scatter(100*r.half_mean,r.spatial_mean,c=color,s=20)
    axes[0].axvline(40,color='gray',ls='--'); axes[0].axhline(30,color='gray',ls='--')
    axes[0].set(xlabel='Clean test recall@15 (%)',ylabel='50%-count test recall@15 (%)',title='Targets and three-seed variation')
    axes[1].set(xlabel='50%-count test recall@15 (%)',ylabel='Spatial held-out partial Spearman',title='Does source robustness transfer to spatial?')
    from matplotlib.lines import Line2D
    labels=cfg.get('stage_labels',dict(balance='Loss balance',diversity='Corruption diversity',capacity='Capacity/regularization',neighborhood='Neighborhood loss'))
    colors=dict(balance='#0072B2',diversity='#009E73',capacity='#D55E00',neighborhood='#CC79A7')
    axes[1].legend(handles=[Line2D([],[],marker='o',ls='',color=colors[s],label=label) for s,label in labels.items()],fontsize=7)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf','svg'): fig.savefig(out/f'campaign_summary.{ext}',dpi=350,bbox_inches='tight')
    plt.close(fig)
    # Pair donors after averaging seeds; draw averaging happened in summarize_run.
    paths_=list((root/'summaries').glob('*_donors.csv'))
    result=[]
    if paths_:
        donors=pd.concat([pd.read_csv(p) for p in paths_]); donors=donors[donors.split=='test']
        base=donors[(donors.model=='A2_fourview_constant')&(donors.checkpoint=='robust')]
        base=base.groupby(['stress','group']).reference_recall.mean()
        rng=np.random.default_rng(20261004)
        for model in sorted(donors.model.unique()):
            if model=='A2_fourview_constant': continue
            candidate=donors[(donors.model==model)&(donors.checkpoint=='target')]
            if candidate.seed.nunique()!=3: continue
            for stress in ('clean','thinning'):
                series=candidate[candidate.stress==stress].groupby('group').reference_recall.mean()
                paired=pd.concat([series.rename('candidate'),base.loc[stress].rename('baseline')],axis=1).dropna()
                diff=(paired.candidate-paired.baseline).to_numpy()
                draws=rng.choice(diff,(2000,len(diff)),replace=True).mean(1)
                result.append(dict(model=model,stress=stress,donors=len(diff),difference=float(diff.mean()),fraction_donors_improved=float((diff>0).mean()),
                    ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),
                    comparison='New target-selected versus previous robustness-selected; exploratory paired donor bootstrap'))
    pd.DataFrame(result,columns=['model','stress','donors','difference','fraction_donors_improved','ci_low','ci_high','comparison']).to_csv(out/'paired_donor_intervals.csv',index=False)
    from itertools import combinations
    stability=[]
    for variant in cfg['variants']:
        files=[root/'spatial_full'/f"{variant['name']}_seed{seed}"/'mapping.npz' for seed in cfg['seeds']]
        if not all(p.exists() for p in files): continue
        mappings=[np.load(p) for p in files]
        good=pd.read_csv(files[0].parent/'cells.csv').split.to_numpy()!='qc_excluded'
        for (i,a),(j,b) in combinations(enumerate(mappings),2):
            for p in (a,b): np.testing.assert_array_equal(p['index'],np.arange(len(good)))
            left=a['neighbor_reference_rows'][good]; right=b['neighbor_reference_rows'][good]
            overlap=(left[:,:,None]==right[:,None,:]).any(2).mean(1)
            distance=np.linalg.norm(a['prediction_10d'][good]-b['prediction_10d'][good],axis=1)
            stability.append(dict(model=variant['name'],seed_a=cfg['seeds'][i],seed_b=cfg['seeds'][j],
                cells=int(good.sum()),mean_neighbor_overlap=float(overlap.mean()),median_coordinate_distance=float(np.median(distance)),
                interpretation='Reproducibility across seeds, not spatial accuracy; checkpoint selected independently by source validation.'))
        for p in mappings: p.close()
    pd.DataFrame(stability,columns=['model','seed_a','seed_b','cells','mean_neighbor_overlap','median_coordinate_distance','interpretation']).to_csv(out/'spatial_seed_stability.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['run','figures','report']); p.add_argument('--root',required=True); p.add_argument('--task',type=int,default=0); p.add_argument('--final',action='store_true')
    a=p.parse_args()
    if a.stage=='run': execute(a.root,a.task)
    elif a.stage=='figures': figures(a.root,a.task)
    else: report(a.root,a.final)
