"""Freeze and submit the four-view comparison and publication figure pipeline."""
import argparse
import importlib.metadata
import shutil
import subprocess
from pathlib import Path
from common import digest, dump, load


def main(root, submit=False, config_path=None):
    repo = Path(__file__).resolve().parents[2]
    root = Path(root).resolve()
    snap = root / 'snapshot'
    if not submit:
        if root.exists(): raise FileExistsError(root)
        root.mkdir(parents=True)
        (root/'logs').mkdir()
        for name in ('src','scripts/atlas_shift','tests/atlas_shift'):
            shutil.copytree(repo/name, snap/name, ignore=shutil.ignore_patterns('__pycache__'))
        cfg = load(config_path or repo/'configs/studies/atlas_four_view_lung.json')
        dump(snap/'followup.json',cfg)
        shutil.copy2(repo/'docs/studies/atlas_shift_lung.md',snap/'protocol.md')
        (snap/'environment.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata['Name']))+'\n')
        baseline = Path(cfg['baseline_root'])
        for name in ('prepared','control'): (root/name).symlink_to(baseline/name,target_is_directory=True)
        previous = Path(cfg['previous_sweep'])
        records = [r for r in load(previous/'records.json') if r['model'] in ('A0','A2','A2_linear_w10_lr210')]
        for r in records: r['group']='historical'; r['figure_root']=str(previous)
        if cfg.get('comparison_root'):
            comparison = Path(cfg['comparison_root'])
            for r in load(comparison/'records.json'):
                if r['model'] in cfg.get('comparison_models', []):
                    records.append(dict(r, group='historical', figure_root=str(comparison)))
        tasks=[]
        for seed in cfg['seeds']:
            name=cfg['selection_models'][0]
            r=dict(id=f'{name}_seed{seed}',model=name,seed=seed,run=str(root/f'runs/{name}_seed{seed}'),
                   evaluation_base=str(root/'evaluations'),evaluation_model=name,data=str(Path(cfg['original'])/'data'),
                   checkpoints=['best','robust','last'],group='four_view',reused=False,variant=cfg['variants'][0],figure_root=str(root))
            tasks.append(r)
        dump(root/'records.json',records+tasks); dump(root/'tasks.json',tasks)
        dump(root/'figure_tasks.json',{'new_figures':tasks})
        dump(root/'snapshot_sha256.json',{str(p.relative_to(snap)):digest(p) for p in snap.rglob('*') if p.is_file()})
        dump(root/'manifest_sha256.json',{name:digest(root/name) for name in ('records.json','tasks.json','figure_tasks.json')})
        dump(root/'provenance.json',{'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
            'snapshot_authoritative':True,'baseline_root':str(baseline),
            'prepared_manifest_sha256':digest(root/'prepared/manifest.json'),
            'reference_transform_sha256':digest(root/'control/reference_umap.pkl')})
    cfg=load(snap/'followup.json')
    if submit:
        if (root/'jobs.json').exists(): raise FileExistsError('Already submitted')
        for name,sha in load(root/'snapshot_sha256.json').items():
            if digest(snap/name)!=sha: raise RuntimeError(name)
        for name,sha in load(root/'manifest_sha256.json').items():
            if digest(root/name)!=sha: raise RuntimeError(name)
    plans={
      'train':['--partition=GPU','--gres=gpu:1','--cpus-per-task=4','--mem=32G','--time=02:00:00','--array=0-2%2'],
      'evaluate':['--partition=GPU','--gres=gpu:1','--cpus-per-task=4','--mem=24G','--time=02:00:00','--array=0-2%2'],
      'new_figures':['--partition=CPU','--cpus-per-task=4','--mem=20G','--time=03:00:00','--array=0-2%3'],
      'publication':['--partition=CPU','--cpus-per-task=4','--mem=24G','--time=01:00:00']}
    if cfg.get('whole_spatial_mapping', False):
        plans['spatial_full']=['--partition=CPU','--cpus-per-task=4','--mem=24G','--time=01:00:00']
    commands={stage:['sbatch','--parsable','--chdir='+str(root),'--export=ALL',*flags,
      '--job-name=cp-fourview-'+stage,'--output='+str(root/'logs'/f'{stage}-%A_%a.log'),
      str(snap/'scripts/atlas_shift/multiview_job.sh'),stage,str(root),str(repo/'.venv/bin/python')]
      for stage,flags in plans.items()}
    dump(root/'submission_plan.json',{'commands':commands,'dependencies':' -> '.join(plans),
      'new_runs':3,'gpu_concurrency':2,'figure_concurrency':3})
    if not submit: print(root/'submission_plan.json'); return
    jobs={}; previous=None
    for stage,command in commands.items():
        if previous: command[1:1]=['--dependency=afterok:'+previous,'--kill-on-invalid-dep=yes']
        job=subprocess.check_output(command,text=True).strip().split(';')[0]
        if not job.isdigit(): raise RuntimeError(job)
        jobs[stage]={'job_id':job,'command':command}; dump(root/'jobs.json',jobs)
        previous=job; print(stage,job,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--submit',action='store_true'); p.add_argument('--config')
    a=p.parse_args(); main(a.root,a.submit,a.config)
