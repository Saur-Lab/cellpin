"""Publication-style four-view comparison, measured markers, and gene transfer."""
import argparse
import html
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from common import dump, load
from evaluate import gene_scores
from followup import paths
from schedule_figures import available_checkpoints, evaluation_directory

LABELS={'A0':'No augmentation','A2':'Two corrupted','A2_linear_w10_lr210':'Clean + one corrupted','A2_fourview':'Clean + three corrupted'}
LABELS['A2_fourview_constant']='Four views · no corruption ramp'
COLORS={'A0':'#999999','A2':'#0072B2','A2_linear_w10_lr210':'#E69F00','A2_fourview':'#009E73','A2_fourview_constant':'#CC79A7'}


def save(fig,out,name):
    for ext in ('pdf','svg','png'): fig.savefig(out/f'{name}.{ext}',dpi=350,bbox_inches='tight')
    plt.close(fig)


def report(root):
    root,cfg,original=paths(root)
    candidate=cfg['selection_models'][0]
    out=root/'report'; out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,
      'axes.titlesize':9,'axes.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
      'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
    records=load(root/'records.json'); active_models=[name for name in LABELS if any(r['model']==name for r in records)]; metrics=[]; spatial=[]; donors=[]; selections=[]
    for r in records:
        for ck in available_checkpoints(r):
            d=evaluation_directory(r,ck)
            metrics.append(pd.read_csv(d/'metrics.csv').assign(model=r['model']))
            spatial.append(pd.read_csv(d/'spatial_metrics.csv').assign(model=r['model']))
            for part in pd.read_csv(d/'groups.csv',chunksize=100000):
                donors.append(part[(part.group_key=='donor_id') & (part.split=='test')].assign(model=r['model']))
            if r['model']==candidate: selections.append(load(d/'selection_score.json'))
    m=pd.concat(metrics,ignore_index=True); sp=pd.concat(spatial,ignore_index=True); d=pd.concat(donors,ignore_index=True)
    m.to_csv(out/'all_metrics.csv',index=False); sp.to_csv(out/'spatial_metrics.csv',index=False)
    keys=['model','checkpoint','split','stress','level','seed']
    measures=['reference_recall','fine_agreement','local_error_median','r2_mean','spread_ratio']
    means=m.groupby(keys)[measures].mean().reset_index(); means.to_csv(out/'seed_means.csv',index=False)
    sel=pd.DataFrame(selections); sel.to_csv(out/'validation_selection.csv',index=False)
    eligible=[]
    for ck,part in sel.groupby('checkpoint'):
        if set(part.seed)==set(cfg['seeds']) and part.clean_gate.all():
            eligible.append({'checkpoint':ck,'score':float(part.robustness_score.mean()),'clean':float(part.donor_clean_recall.mean())})
    winner=max(eligible,key=lambda x:(x['score'],x['clean'])) if eligible else None
    dump(out/'selection.json',{'selected':winner,'selection_uses_test_or_spatial':False})
    # Pair within seed/draw/donor, then bootstrap donors, never individual cells.
    dk=['seed','stress','level','group']
    base=d[(d.model=='A2_linear_w10_lr210') & (d.checkpoint=='best')].groupby(dk).reference_recall.mean().rename('baseline').reset_index()
    rows=[]; rng=np.random.default_rng(20261004)
    for key,part in d.groupby(['model','checkpoint','stress','level']):
        pair=part.groupby(dk).reference_recall.mean().reset_index().merge(base,on=dk)
        pair['delta']=pair.reference_recall-pair.baseline
        delta=pair.groupby('group').delta.mean().to_numpy()
        boot=rng.choice(delta,(2000,len(delta)),replace=True).mean(1)
        rows.append(dict(zip(['model','checkpoint','stress','level'],key),difference=delta.mean(),
          ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),donors=len(delta),baseline='Clean + one corrupted, best'))
    pd.DataFrame(rows).to_csv(out/'paired_donor_intervals.csv',index=False)
    t=means[means.split=='test']
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.6),layout='constrained')
    for ax,ck,letter in zip(axes[0],('best','last'),('a','b')):
        for model in active_models:
            part=t[(t.model==model)&(t.checkpoint==ck)&t.stress.isin(['clean','thinning'])].copy()
            part.loc[part.stress=='clean','level']=1.
            g=part.groupby('level').reference_recall.agg(['mean','std'])
            ax.errorbar(g.index,100*g['mean'],yerr=100*g['std'],color=COLORS[model],marker='o',ms=3,lw=1,capsize=2,label=LABELS[model])
        ax.set(xlabel='Molecules retained',ylabel='Atlas-neighbor recall@15 (%)',title=f'{letter}   '+('Clean-selected checkpoint' if ck=='best' else 'Final checkpoint'),ylim=(0,30))
    axes[0,0].legend(fontsize=6,loc='upper left')
    for ax,stress,letter in zip(axes[1],('mask_cell','foreign_other'),('c','d')):
        for model in active_models:
            part=t[(t.model==model)&(t.checkpoint=='best')&t.stress.isin(['clean',stress])]
            g=part.groupby('level').reference_recall.agg(['mean','std'])
            ax.errorbar(g.index,100*g['mean'],yerr=100*g['std'],color=COLORS[model],marker='o',ms=3,lw=1,capsize=2)
        ax.set(xlabel='Fraction of genes masked' if stress=='mask_cell' else 'Expected foreign-count fraction',ylabel='Atlas-neighbor recall@15 (%)',title=f'{letter}   '+('Missing measurements' if stress=='mask_cell' else 'Different-type contamination'))
    save(fig,out,'fig1_accuracy_robustness')
    # Prespecified representative seed; checkpoint policy is validation only.
    seed=cfg['presentation_seed']; ck=winner['checkpoint'] if winner else 'best'
    r=next(r for r in records if r['model']==candidate and r['seed']==seed)
    figure_dir=root/'figures'/r['id']/ck
    if load(figure_dir/'status.json')['status']!='complete': raise RuntimeError('Missing final figures')
    coords=np.load(figure_dir/'marker_coordinates.npz')
    ids=[coords['reference_ids'],coords['source_ids'],coords['spatial_ids']]
    names=['Atlas reference','scRNA clean','Spatial prediction']
    xy=[coords['layout_0_'+name] for name in names]
    data=original/'data'; genes=load(data/'genes.json')
    sx=np.load(data/'source_x.npy',mmap_mode='r'); px=np.load(data/'spatial_x.npy',mmap_mode='r')
    sh=np.load(data/'source_heldout.npy',mmap_mode='r'); ph=np.load(data/'spatial_heldout.npy',mmap_mode='r')
    marker_manifest={}
    for kind,preferred in [('input',['CD3E','MS4A1','EPCAM','PECAM1']),('heldout',['CD3D','PDGFRA','VSIG4','KIT'])]:
        markers=[g for g in preferred if g in genes[kind]]
        fig,axes=plt.subplots(len(markers),3,figsize=(7.1,2.05*len(markers)),squeeze=False,layout='constrained')
        allxy=np.concatenate(xy); lo=allxy.min(0); hi=allxy.max(0); pad=.03*(hi-lo)
        for row,gene in enumerate(markers):
            gi=genes[kind].index(gene); arr=[sx,sx,px] if kind=='input' else [sh,sh,ph]
            vals=[np.log1p(100*a[ii,gi]/np.maximum(depth[ii].sum(1),1)) for a,depth,ii in zip(arr,[sx,sx,px],ids)]
            vmax=max(.01,*[float(np.quantile(v[v>0],.99)) if (v>0).any() else .01 for v in vals])
            marker_manifest[gene]={'vmin':0,'vmax':vmax,'role':kind,'zeros':[int((v==0).sum()) for v in vals]}
            for col,(positions,v) in enumerate(zip(xy,vals)):
                order=np.argsort(v,kind='stable'); ax=axes[row,col]
                art=ax.scatter(*positions[order].T,c=v[order],cmap='bwr',vmin=0,vmax=vmax,s=.65,lw=0,rasterized=True)
                ax.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),xticks=[],yticks=[],aspect='equal')
                for spine in ax.spines.values(): spine.set_visible(False)
                ax.set_title(f'{chr(97+row*3+col)}  {gene} · '+['Reference','scRNA mapped','Spatial mapped'][col],fontsize=8)
            cb=fig.colorbar(art,ax=list(axes[row]),shrink=.7,pad=.01); cb.set_label('Measured logₑ(1 + 100 × counts / panel depth)',fontsize=6)
        save(fig,out,'fig2_measured_input_markers' if kind=='input' else 'fig3_measured_heldout_markers')
    # Full-cohort neighbor-derived expression agreement; not a trained decoder.
    ev=evaluation_directory(r,ck)
    pred=np.load(ev/'spatial_test_predictions.npz')['prediction']
    z=np.load(data/'source_z.npy',mmap_mode='r')
    nn=NearestNeighbors(n_neighbors=15,n_jobs=1).fit(z[ids[0]])
    neighbors=nn.kneighbors(pred,return_distance=False)
    expected=np.log1p(100*sh[ids[0]]/np.maximum(sx[ids[0]].sum(1,keepdims=True),1))[neighbors].mean(1)
    observed=np.log1p(100*ph[ids[2]]/np.maximum(px[ids[2]].sum(1,keepdims=True),1))
    gs=pd.DataFrame(gene_scores(observed,expected,px[ids[2]].sum(1)),columns=['index','spearman','partial_spearman'])
    gs['gene']=[genes['heldout'][i] for i in gs['index']]; gs.to_csv(out/'spatial_gene_agreement.csv',index=False)
    markers=[g for g in ['CD3D','PDGFRA','VSIG4','KIT'] if g in genes['heldout']]
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),layout='constrained')
    for ax,gene in zip(axes.flat,markers):
        gi=genes['heldout'].index(gene); x=expected[:,gi]; y=observed[:,gi]
        order=np.argsort(y,kind='stable')
        ax.scatter(x[order],y[order],c=y[order],cmap='bwr',vmin=0,vmax=marker_manifest[gene]['vmax'],s=2,lw=0,alpha=.45,rasterized=True)
        bins=np.array_split(np.argsort(x),20)
        ax.plot([x[b].mean() for b in bins],[y[b].mean() for b in bins],c='#252525',lw=1)
        rho=float(gs.loc[gs.gene==gene,'partial_spearman'].iloc[0])
        ax.set(title=f'{gene} · depth-adjusted ρ = {rho:.3f}',xlabel='Neighbor-derived expression',ylabel='Measured spatial expression')
    save(fig,out,'fig4_spatial_expression_agreement')
    learning=[]
    for r0 in records:
        learning.append(pd.read_csv(Path(r0['run'])/'learning_curve.csv').assign(model=r0['model'],seed=r0['seed']))
    lc=pd.concat(learning,ignore_index=True); lc.to_csv(out/'learning_curves.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.6),layout='constrained')
    for model in active_models:
        for ax,metric,title in zip(axes,['reference_recall','distill'],['Validation neighbor recall','Training coordinate loss']):
            g=lc[lc.model==model].groupby('epoch')[metric].agg(['mean','std'])
            ax.plot(g.index+1,g['mean'],color=COLORS[model],lw=1,label=LABELS[model]); ax.fill_between(g.index+1,g['mean']-g['std'],g['mean']+g['std'],color=COLORS[model],alpha=.12)
            ax.set(xlabel='Epoch',ylabel=title)
    axes[0].legend(fontsize=6); save(fig,out,'fig5_learning')
    probe_figure=False
    if 'probe_train_clean_mse' in lc.columns:
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
        for ax,condition in zip(axes,('clean','corrupted')):
            for role,color in (('train','#0072B2'),('val','#D55E00')):
                g=lc[lc.model==candidate].groupby('epoch')[f'probe_{role}_{condition}_mse'].agg(['mean','std'])
                ax.plot(g.index+1,g['mean'],color=color,label=role,lw=1.2)
                ax.fill_between(g.index+1,g['mean']-g['std'],g['mean']+g['std'],color=color,alpha=.12)
            ax.set(xlabel='Epoch',ylabel='Standardized coordinate MSE',title=f'Fixed {condition} inputs',yscale='log')
            ax.legend()
        save(fig,out,'fig7_fixed_loss_probes'); probe_figure=True
    table=t[(t.checkpoint.isin(['best','last','robust'])) & ((t.stress=='clean')|((t.stress=='thinning')&t.level.isin([.5,.25,.1])))].groupby(['model','checkpoint','stress','level']).reference_recall.agg(['mean','std'])
    table.to_csv(out/'key_results.csv')
    captions={
      'fig1_accuracy_robustness':'Donor-balanced source test recall. Points and bars show mean and SD across three training seeds after averaging five paired corruption draws. Identical 10,000 source cells and 39 held-out donors. Top panels compare matched checkpoint policies. Bottom panels use clean-selected checkpoints. Test comparisons are exploratory.',
      'fig2_measured_input_markers':'Measured input-gene expression in a shared fixed atlas projection. Reference: 12,000 cells; mapped source: 10,000; mapped spatial: 8,987. All zero-expression cells are included in blue. Shared per-gene scales; display saturation at the largest modality-specific 99th percentile of positive expression. Seed 11 was prespecified, checkpoint chosen on source validation.',
      'fig3_measured_heldout_markers':'Same projection and scale rules as input markers. These 35 held-out genes are absent from mapper input and loss. Colors are measured expression, not decoder output. UMAP overlap does not establish placement accuracy.',
      'fig4_spatial_expression_agreement':'Measured held-out expression versus the average expression of 15 reference neighbors in original 10D space. Points include all 8,987 spatial test cells; black curves are means of 20 equal-size bins ordered by transferred expression. Labels show depth-adjusted Spearman correlation. No decoder is trained; this is a secondary consistency check on one tissue.',
      'fig5_learning':'Mean and SD across three seeds. Equal epochs and optimizer steps; four views require more computation. Historical clean validation recall is cell-weighted; final quantitative comparisons use donor-balanced recall.'}
    if probe_figure:
        captions['fig7_fixed_loss_probes']='Fixed source cohorts, fixed full-strength A2 draw, and EMA inference without dropout. Shading is SD across three seeds. Both train and validation errors use training-derived target standardization. These comparable curves separate a moving training objective from fit/generalization; one fixed corruption draw is diagnostic, not the full robustness endpoint.'
    body=['<!doctype html><meta charset="utf-8"><title>Four-view atlas mapping</title><style>body{max-width:1100px;margin:40px auto;font:16px/1.6 system-ui;color:#202630}img{width:100%}table{border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #ddd}</style>',
      '<h1>'+html.escape(cfg.get('report_title','Four-view atlas mapping'))+'</h1><p>'+html.escape(cfg['fixed_design'])+' Equal per-view supervision and mean consistency across all six pairs.</p>',
      '<p>Validation-selected four-view checkpoint: '+html.escape(str(winner))+'. No test or spatial metrics used for selection. A missing eligible checkpoint is a failed clean gate, not permission to relax it.</p>',
      '<p>Comparison caveat: the old two-corrupted runs have clean-selected and final checkpoints only. Robustness-selected checkpoints are additional operating points and cannot isolate view construction against an old clean-selected checkpoint.</p>',table.to_html(float_format=lambda v:f'{100*v:.2f}%')]
    for name,caption in captions.items():
        body.append(f'<h2>{name.replace("_"," ")}</h2><img src="{name}.png"><p>{html.escape(caption)}</p><p><a href="{name}.pdf">PDF</a> · <a href="{name}.svg">SVG</a></p>')
    body.append('<h2>Full checkpoint diagnostics</h2>')
    for r0 in records:
        for check in available_checkpoints(r0):
            directory=Path(r0['figure_root'])/'figures'/r0['id']/check
            import os
            rel=os.path.relpath(directory,out)
            body.append(f'<p>{html.escape(r0["id"])} / {check}: <a href="{rel}/layout_comparison.png">Fixed/joint layouts</a> · <a href="{rel}/input_markers.png">Input markers</a> · <a href="{rel}/heldout_markers.png">Held-out markers</a></p>')
    (out/'index.html').write_text('\n'.join(body))
    dump(out/'figure_manifest.json',{'seed':seed,'checkpoint':ck,'selection':winner,'cmap':'bwr','zeros_included':True,'marker_scales':marker_manifest,'captions':captions})
    dump(out/'status.json',{'status':'complete','training_runs':3,'selected':winner,'publication_figures':len(captions),'formats':['pdf','svg','png']})
    if probe_figure:
        from refresh_fixed_probes import refresh
        refresh(root)
    print(out/'index.html',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); report(p.parse_args().root)
