"""Eightfold sampling and wider no-momentum B=256 LR sweep for P3.1(d)."""
import argparse
from pathlib import Path
import numpy as np
from experiments.a2.p31d_sgd import DATA, CONFIGURATIONS, key, read, save, load_job, load_rows
from experiments.a2.p31_sgd_sweep import submit
from experiments.a2.p31_scalar.sweep import pool

DIRECTORY=DATA/'precision_4096'


def launch_job(batch,mu,rates,replicates):
    return submit(execute=True,partition='mit_normal,mit_preemptable',batches=(batch,),
        optimizer='sgd',momentum=mu,sigma=1,model='2d',learning_rates=rates,
        replicates=replicates,output_group='p3d_sgd/precision_4096',settings_per_task=8,
        max_parallel=16,exclude_nodes=('node1305','node1330'))


def launch_grid():
    DIRECTORY.mkdir(exist_ok=True)
    plan_path=DIRECTORY/'plan.json'
    if not plan_path.exists():
        plan={key(b,m):load_rows(b,m) for b,m in CONFIGURATIONS}
        save(plan_path,plan)
        save(DIRECTORY/'original_summary_512.json',read(DATA/'plot_summary.json'))
    plan=read(plan_path)
    path=DIRECTORY/'grid_jobs.json';jobs=read(path) if path.exists() else {}
    for b,m in CONFIGURATIONS:
        name=key(b,m)
        if name not in jobs:
            jobs[name]=launch_job(b,m,[r['lr'] for r in plan[name]],7)
            save(path,jobs)
    if 'extension' not in jobs:
        jobs['extension']=launch_job(256,0.,[10.**-.5,1.],8)
        save(path,jobs)


def pooled_rows(batch,mu,include_local=True):
    name=key(batch,mu)
    original=read(DIRECTORY/'plan.json')[name]
    jobs=read(DIRECTORY/'grid_jobs.json')
    rows=[dict(r,samples=512) for r in original]
    rows += [dict(r,samples=512) for r in load_job(jobs[name])]
    if (batch,mu)==(256,0.):
        rows += [dict(r,samples=512) for r in load_job(jobs['extension'])]
        if include_local:
            rows += [dict(r,samples=512) for r in load_job(read(DIRECTORY/'local_job.json'))]
    phases={r['lr']:r['phase'] for r in original}
    if (batch,mu)==(256,0.):
        phases.update({10.**-.5:'coarse',1.:'coarse'})
    pooled=pool(rows)
    for r in pooled:
        r.update(batch=batch,momentum=mu,phase=phases.get(r['lr'],'local'))
        assert r['samples']==4096 and r['replicates']==8
    return sorted(pooled,key=lambda r:r['lr'])


def launch_local():
    path=DIRECTORY/'local_job.json'
    if path.exists(): return
    rows=pooled_rows(256,0.,include_local=False)
    best=min(rows,key=lambda r:r['loss'])
    candidates=[best['lr']*10.**(j/10) for j in (-4,-3,-2,-1,1,2,3,4)]
    rates=[float(v) for v in candidates if 1e-4<=v<=1 and
           not any(np.isclose(v,r['lr'],rtol=1e-12,atol=0) for r in rows)]
    assert rates
    save(DIRECTORY/'local_plan.json',dict(best_before_refinement=best,learning_rates=rates,
         log10_spacing=.1,range=[1e-4,1.]))
    save(path,launch_job(256,0.,rates,8))


def activate():
    for b,m in CONFIGURATIONS: pooled_rows(b,m)
    save(DIRECTORY/'active.json',dict(samples_per_lr=4096,extended_configuration=dict(batch=256,momentum=0.,max_lr=1.)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('grid','local','activate'))
    phase=parser.parse_args().phase
    {'grid':launch_grid,'local':launch_local,'activate':activate}[phase]()
