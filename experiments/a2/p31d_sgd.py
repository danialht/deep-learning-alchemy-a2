"""P3.1(d): coarse and local LR sweeps for the assignment's SGD momentum."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.a2.p31_sgd_sweep import submit

DATA = Path(__file__).resolve().parent/'data/p3d_sgd'
CONFIGURATIONS = ((16,0.),(16,.9),(256,0.),(256,.9))
COARSE_LRS = tuple(float(10.**x) for x in np.arange(-4.,-1.+.01,.5))


def key(batch,mu):
    return f'b{batch}_mu{mu:g}'


def read(path):
    return json.loads(path.read_text())


def save(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2)+'\n')


def load_job(job):
    directory=Path(job['output_dir'])
    payload=read(directory/'manifest.json')
    rows=[]
    for i,config in enumerate(payload['configs']):
        report=read(directory/f'task_{i:02d}.json')
        assert report['status']=='finite'
        assert config['model']=='2d' and config['optimizer']=='sgd' and config['sigma']==1
        assert config['samples']==512 and config['total_examples']==8192
        path=directory/f'task_{i:02d}.npz'
        with np.load(path) as raw:
            losses=raw['final_losses']
            assert losses.shape==(512,) and np.isfinite(losses).all()
            mean,se=float(losses.mean()),float(losses.std(ddof=1)/np.sqrt(512))
        assert np.isclose(mean,report['mean_final_loss'])
        rows.append(dict(batch=config['batch_size'],momentum=config['momentum'],lr=config['learning_rate'],
                         loss=mean,se=se,seed=config['seed'],source=str(path)))
    return rows


def refinement_rates(best_lr):
    # Four new points on each side, spaced 0.1 decades, inside the user's range.
    candidates=[best_lr*10.**(j/10) for j in (-4,-3,-2,-1,1,2,3,4)]
    return [float(lr) for lr in candidates if COARSE_LRS[0]<=lr<=COARSE_LRS[-1]
            and not any(np.isclose(lr,old,rtol=1e-12,atol=0) for old in COARSE_LRS)]


def launch(phase):
    DATA.mkdir(parents=True,exist_ok=True)
    path=DATA/f'{phase}_jobs.json'
    jobs=read(path) if path.exists() else {}
    plans={}
    if phase=='local':
        plan_path=DATA/'local_plan.json'
        if plan_path.exists():
            plans=read(plan_path)
        else:
            coarse=read(DATA/'coarse_jobs.json')
            for batch,mu in CONFIGURATIONS:
                name=key(batch,mu)
                rows=load_job(coarse[name])
                best=min(rows,key=lambda r:r['loss'])
                plans[name]=dict(coarse_best=best,learning_rates=refinement_rates(best['lr']),
                                 log10_spacing=.1,range=[1e-4,.1],coarse_source=coarse[name]['manifest'])
            save(plan_path,plans)
    for batch,mu in CONFIGURATIONS:
        name=key(batch,mu)
        if name in jobs:
            continue
        rates=COARSE_LRS if phase=='coarse' else plans[name]['learning_rates']
        jobs[name]=submit(execute=True,partition='mit_normal,mit_preemptable',batches=(batch,),
            optimizer='sgd',momentum=mu,sigma=1,model='2d',learning_rates=rates,
            output_group='p3d_sgd',settings_per_task=len(rates),max_parallel=1,
            exclude_nodes=('node1305','node1330'))
        save(path,jobs)


def load_rows(batch,mu):
    if (DATA/'precision_4096/active.json').exists():
        from experiments.a2.p31d_sgd_precision import pooled_rows
        return pooled_rows(batch,mu)
    rows=[]
    for phase in ('coarse','local'):
        group=load_job(read(DATA/f'{phase}_jobs.json')[key(batch,mu)])
        for r in group:
            assert r['batch']==batch and r['momentum']==mu
            rows.append(dict(r,phase=phase))
    assert len({r['lr'] for r in rows})==len(rows)
    return sorted(rows,key=lambda r:r['lr'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('coarse','local'))
    launch(parser.parse_args().phase)
