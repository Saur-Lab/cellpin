"""Whole prepared spatial sample export and measured/transferred tissue panels."""
import argparse
import pickle
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from common import digest, dump, load
from followup import network, paths
from train import predict
from multiview_report import save
from schedule_figures import complete_coordinates


def run(root,device='cpu'):
    root,cfg,original=paths(root); candidate=cfg['selection_models'][0]; out=root/'spatial_full'; out.mkdir(exist_ok=True)
    selection=load(root/'report/selection.json')['selected']
    ck=selection['checkpoint'] if selection else 'best'; seed=cfg['presentation_seed']
    path=root/f'runs/{candidate}_seed{seed}/{ck}.pt'
    net,_=network(path,device); data=original/'data'
    x=np.load(data/'spatial_x.npy',mmap_mode='r'); obs=pd.read_csv(data/'spatial_obs.csv')
    pred=predict(net,x,device,batch=1024)
    if not np.isfinite(pred).all(): raise ValueError('Nonfinite spatial predictions')
    bank=np.load(root/'prepared/reference_indices.npy'); z=np.load(data/'source_z.npy',mmap_mode='r')
    nn=NearestNeighbors(n_neighbors=15,n_jobs=1).fit(z[bank]); distance,neighbors=nn.kneighbors(pred)
    source_obs=pd.read_csv(data/'source_obs.csv')
    labels=source_obs.iloc[bank].label.to_numpy()
    # Descriptive neighbor majority; not independently validated spatial labels.
    vote=np.array([pd.Series(labels[ix]).value_counts().index[0] for ix in neighbors])
    agreement=np.mean(labels[neighbors]==vote[:,None],axis=1)
    good=(obs.split!='qc_excluded').to_numpy()
    with open(root/'control/reference_umap.pkl','rb') as f: reducer=pickle.load(f)
    # Preserve the already published test-cell positions exactly; transform only
    # additional cells into the same fixed atlas layout.
    cache=np.load(root/f'figures/{candidate}_seed{seed}/{ck}/marker_coordinates.npz')
    test_ids=cache['spatial_ids']
    good_ids=np.flatnonzero(good)
    positions=np.searchsorted(good_ids,test_ids)
    np.testing.assert_array_equal(good_ids[positions],test_ids)
    projected=complete_coordinates(reducer,pred[good],positions,cache['layout_0_Spatial prediction'])
    np.testing.assert_array_equal(projected[positions],cache['layout_0_Spatial prediction'])
    umap=np.full((len(x),2),np.nan,dtype=np.float32); umap[good]=projected
    tissue=np.load(data/'spatial_xy.npy')
    sx=np.load(data/'source_x.npy',mmap_mode='r'); sh=np.load(data/'source_heldout.npy',mmap_mode='r')
    ph=np.load(data/'spatial_heldout.npy',mmap_mode='r'); genes=load(data/'genes.json')
    expected=np.log1p(100*sh[bank]/np.maximum(sx[bank].sum(1,keepdims=True),1))[neighbors].mean(1)
    observed=np.log1p(100*ph/np.maximum(x.sum(1,keepdims=True),1))
    np.savez_compressed(out/'spatial_mapping.npz',source_row=obs.row.to_numpy(),cell_id=obs.cell_id.to_numpy(),
      prediction_10d=pred,fixed_atlas_umap=umap,tissue_xy=tissue,qc_pass=good,
      neighbor_reference_rows=bank[neighbors],neighbor_distances=distance,
      heldout_neighbor_expression=expected,heldout_measured_expression=observed)
    table=obs.copy(); table['qc_pass']=good; table['neighbor_majority_label']=vote
    table['neighbor_label_fraction']=agreement; table['nearest_atlas_distance']=distance[:,0]
    table['atlas_umap_1']=umap[:,0]; table['atlas_umap_2']=umap[:,1]
    table.to_csv(out/'spatial_annotations.csv',index=False)
    plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.titlesize':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    markers=[g for g in ['CD3D','PDGFRA','VSIG4','KIT'] if g in genes['heldout']]
    fig,axes=plt.subplots(len(markers),3,figsize=(7.1,2.5*len(markers)),squeeze=False,layout='constrained')
    scales={}
    for row,gene in enumerate(markers):
        gi=genes['heldout'].index(gene); values=[observed[good,gi],expected[good,gi],observed[good,gi]]
        vmax=max(.01,*[float(np.quantile(v[v>0],.99)) if (v>0).any() else .01 for v in values])
        scales[gene]={'vmin':0,'vmax':vmax,'measured_zero_count':int((values[0]==0).sum())}
        for col,(coords,v,title) in enumerate(zip([tissue[good],tissue[good],projected],values,['Measured · tissue','Neighbor-derived · tissue','Measured · atlas'])):
            ax=axes[row,col]; order=np.argsort(v,kind='stable')
            art=ax.scatter(*coords[order].T,c=v[order],s=.2,lw=0,cmap='bwr',vmin=0,vmax=vmax,rasterized=True)
            ax.set(xticks=[],yticks=[],aspect='equal',title=f'{chr(97+3*row+col)}  {gene}\n{title}')
            if col<2: ax.invert_yaxis()
            for spine in ax.spines.values(): spine.set_visible(False)
        fig.colorbar(art,ax=list(axes[row]),shrink=.55,pad=.01).set_label('logₑ(1 + 100 × counts / panel depth)',fontsize=6)
    save(fig,root/'report','fig6_whole_sample_spatial')
    caption=(f'Mapped all {len(x):,} cells in the frozen sampled spatial dataset; panels display the {good.sum():,} cells passing original panel-count QC, including tile-buffer cells. '
       f'{(~good).sum():,} QC-excluded cells retain predictions and exclusion flags in the export but are absent from these panels and the UMAP transform. '
       'This is the prepared 90,000-cell sample, not all cells in the raw input file. Columns show measured held-out expression in tissue coordinates, atlas-neighbor-derived expression in tissue coordinates, and measured expression in the fixed atlas projection. '
       'Shared scales per gene, bwr, measured zeros retained. Neighbor expression is an average over 15 reference cells; no decoder. Whole-sample panels are descriptive; quantitative held-out test results remain separate.')
    index=root/'report/index.html'
    with index.open('a') as f:
        f.write('<h2>Whole-sample spatial mapping</h2><img src="fig6_whole_sample_spatial.png"><p>'+caption+'</p><p><a href="fig6_whole_sample_spatial.pdf">PDF</a> · <a href="fig6_whole_sample_spatial.svg">SVG</a> · <a href="../spatial_full/spatial_annotations.csv">Cell annotations</a> · <a href="../spatial_full/spatial_mapping.npz">Mapping arrays</a></p>')
    dump(out/'status.json',{'status':'complete','cells_mapped':len(x),'cells_plotted':int(good.sum()),'qc_excluded':int((~good).sum()),
      'seed':seed,'checkpoint':ck,'checkpoint_sha256':digest(path),'selection':selection,'cmap':'bwr','zero_expression_included':True,
      'existing_test_coordinates_preserved':True,
      'heldout_gene_order':genes['heldout'],'scales':scales,'caption':caption})
    status=load(root/'report/status.json'); status.update(whole_spatial_mapping='complete',publication_figures=len(list((root/'report').glob('fig*.pdf'))))
    dump(root/'report/status.json',status)
    print(out/'status.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--device',default='cpu')
    a=p.parse_args(); run(a.root,a.device)
