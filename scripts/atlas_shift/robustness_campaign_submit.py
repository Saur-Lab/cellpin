"""Freeze a reproducible 96-run campaign; submit bounded, failure-tolerant stages."""
import argparse
import importlib.metadata
import shutil
import subprocess
from pathlib import Path
from common import load,dump,digest
from robustness_campaign import summarize_run,report


def freeze(config,root):
    repo=Path(__file__).resolve().parents[2]; root=Path(root).resolve()
    if root.exists(): raise FileExistsError(root)
    root.mkdir(parents=True); (root/'logs').mkdir(); (root/'summaries').mkdir()
    snap=root/'snapshot'; cfg=load(config)
    for name in ('src','scripts/atlas_shift','tests/atlas_shift'):
        shutil.copytree(repo/name,snap/name,ignore=shutil.ignore_patterns('__pycache__'))
    dump(snap/'followup.json',cfg)
    shutil.copy2(repo/'docs/studies/atlas_shift_lung.md',snap/'protocol.md')
    (snap/'environment.txt').write_text('\n'.join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata['Name']))+'\n')
    for name in ('prepared','control'): (root/name).symlink_to(Path(cfg['baseline_root'])/name,target_is_directory=True)
    records=[]
    for r in load(Path(cfg['comparison_root'])/'records.json'):
        if r['model']=='A2_fourview_constant': records.append(dict(r,group='historical'))
    tasks=[]
    for v in cfg['variants']:
        for seed in cfg['seeds']:
            rid=f"{v['name']}_seed{seed}"
            tasks.append(dict(id=rid,model=v['name'],seed=seed,run=str(root/'runs'/rid),
                evaluation_base=str(root/'evaluations'),evaluation_model=v['name'],data=str(Path(cfg['original'])/'data'),
                checkpoints=['best','robust','target','last'],group=v['stage'],reused=False,variant=v,figure_root=str(root)))
    dump(root/'records.json',records+tasks); dump(root/'tasks.json',tasks)
    dump(root/'snapshot_sha256.json',{str(p.relative_to(snap)):digest(p) for p in snap.rglob('*') if p.is_file()})
    dump(root/'manifest_sha256.json',{name:digest(root/name) for name in ('records.json','tasks.json')})
    dump(root/'provenance.json',dict(snapshot_authoritative=True,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        prepared_manifest_sha256=digest(root/'prepared/manifest.json'),reference_transform_sha256=digest(root/'control/reference_umap.pkl')))
    commands={}; deps={}; previous=None
    for stage in ('balance','diversity','capacity','neighborhood'):
        indices=[str(i) for i,r in enumerate(tasks) if r['variant']['stage']==stage]
        if not indices:
            continue
        command=['sbatch','--parsable','--chdir='+str(root),'--export=ALL','--partition=GPU','--gres=gpu:1',
            '--cpus-per-task=4','--mem=32G','--time=04:00:00','--array='+','.join(indices)+'%2',
            '--job-name=cp-robust-'+stage,'--output='+str(root/'logs'/f'{stage}-%A_%a.log'),
            str(snap/'scripts/atlas_shift/robustness_campaign_job.sh'),'run',str(root),str(repo/'.venv/bin/python')]
        if previous is None and cfg.get('afterany_jobs'):
            job_ids = cfg['afterany_jobs']
            if not all(str(job).isdigit() for job in job_ids):
                raise ValueError('afterany_jobs must contain numeric Slurm job IDs')
            command.insert(1, '--dependency=afterany:'+':'.join(map(str,job_ids)))
        commands[stage]=command; deps[stage]=[previous] if previous else []; previous=stage
    if previous is None:
        raise ValueError('No supported training stages')
    commands['figures']=['sbatch','--parsable','--chdir='+str(root),'--export=ALL','--partition=CPU',
        '--cpus-per-task=4','--mem=24G','--time=03:00:00',f'--array=0-{len(tasks)-1}%4',
        '--job-name=cp-robust-figures','--output='+str(root/'logs/figures-%A_%a.log'),
        str(snap/'scripts/atlas_shift/robustness_campaign_job.sh'),'figures',str(root),str(repo/'.venv/bin/python')]
    deps['figures']=[previous]
    commands['report']=['sbatch','--parsable','--chdir='+str(root),'--export=ALL','--partition=CPU',
        '--cpus-per-task=4','--mem=24G','--time=01:00:00','--job-name=cp-robust-report','--output='+str(root/'logs/report-%j.log'),
        str(snap/'scripts/atlas_shift/robustness_campaign_job.sh'),'report',str(root),str(repo/'.venv/bin/python')]
    deps['report']=['figures']
    if cfg.get('job_prefix'):
        for command in commands.values():
            command[:] = [arg.replace('--job-name=cp-robust-', '--job-name='+cfg['job_prefix']+'-')
                          for arg in command]
    dump(root/'submission_plan.json',dict(commands=commands,dependencies=deps,dependency_type='afterany',
        configurations=len(cfg['variants']),training_runs=len(tasks),gpu_concurrency=2,cpu_figure_concurrency=4,
        failure_policy='Failed runs remain visible; independent later experiments and final reporting still execute.'))
    for r in records: summarize_run(root,r)
    report(root)
    print(root/'submission_plan.json',flush=True)


def submit(root):
    root=Path(root).resolve()
    if (root/'jobs.json').exists(): raise FileExistsError('Already submitted; inspect jobs.json before recovery')
    for filename,base in [('snapshot_sha256.json',root/'snapshot'),('manifest_sha256.json',root)]:
        for path,expected in load(root/filename).items():
            if digest(base/path)!=expected: raise RuntimeError(f'Changed frozen artifact: {path}')
    plan=load(root/'submission_plan.json'); jobs={}
    for stage,cmd in plan['commands'].items():
        deps=[jobs[d]['job_id'] for d in plan['dependencies'][stage]]
        if deps: cmd[1:1]=['--dependency=afterany:'+':'.join(deps)]
        job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        if not job.isdigit(): raise RuntimeError(job)
        jobs[stage]=dict(job_id=job,command=cmd); dump(root/'jobs.json',jobs)
        print(stage,job,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--config'); p.add_argument('--submit',action='store_true')
    a=p.parse_args()
    if a.submit: submit(a.root)
    else: freeze(a.config,a.root)
