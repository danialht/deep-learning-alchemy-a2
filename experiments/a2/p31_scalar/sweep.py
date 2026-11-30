"""Scalar NQM sweeps: coarse grid, local refinement, and prediction tests."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.a2.p31_sgd_sweep import submit
from experiments.a2.p31_noise_sweep import BATCHES, SIGMAS, LRS, key

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/p3_scalar'
PLOTS = ROOT/'plots/p3/scalar'
METHODS = ('adam', 'rmsprop')


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def rows_for(job, source_only=False):
    directory = Path(job['output_dir'])
    configs = read(directory/'manifest.json')['configs']
    rows = []
    for i,config in enumerate(configs):
        if source_only and config['batch_size'] > 64:
            continue
        report = read(directory/f'task_{i:02d}.json')
        assert report['status'] == 'finite' and config['model'] == 'scalar'
        assert config['samples'] == 512 and config['total_examples'] == 8192
        path=directory/f'task_{i:02d}.npz'
        with np.load(path) as raw:
            losses=raw['final_losses']
            assert losses.shape == (512,) and np.isfinite(losses).all()
            assert raw['initial_weights'].shape == (512,1)
            loss,se=float(losses.mean()),float(losses.std(ddof=1)/np.sqrt(512))
        assert np.isclose(loss,report['mean_final_loss'])
        rows.append(dict(batch=config['batch_size'],lr=config['learning_rate'],loss=loss,se=se,
                         seed=config['seed'],source=str(path),samples=512,replicates=1))
    return rows


def pool(rows):
    """Pool independent 512-trajectory replicates, retaining every raw source."""
    groups={}
    for row in rows:
        groups.setdefault((row['batch'],row['lr']),[]).append(row)
    result=[]
    for (batch,lr),group in groups.items():
        if len(group)==1:
            result.append(group[0]);continue
        counts=np.array([r['samples'] for r in group])
        means=np.array([r['loss'] for r in group])
        mean=float(np.average(means,weights=counts));total=int(counts.sum())
        variances=np.array([r['se']**2*r['samples'] for r in group])
        variance=float(np.sum((counts-1)*variances+counts*(means-mean)**2)/(total-1))
        result.append(dict(batch=batch,lr=lr,loss=mean,se=float(np.sqrt(variance/total)),
            samples=total,replicates=len(group),sources=[r['source'] for r in group],seeds=[r['seed'] for r in group]))
    return result


def resample(phase):
    path=DATA/f'resample_{phase}_job.json'
    if path.exists():
        return
    rates=LRS if phase=='coarse' else read(DATA/'local_plan.json')['sigma300_adam']['4']
    job=submit(execute=True,partition='mit_normal,mit_preemptable',batches=(4,),
        optimizer='adam',sigma=300,model='scalar',learning_rates=rates,replicates=7,
        output_group='p3_scalar',settings_per_task=7,max_parallel=13,exclude_nodes=('node1305',))
    save(path,job)


def load_rows(sigma, optimizer, source_only=False):
    name=key(sigma,optimizer)
    rows=[]
    for phase in ('coarse','local'):
        rows += rows_for(read(DATA/f'{phase}_jobs.json')[name],source_only)
        if sigma==300 and optimizer=='adam':
            rows += rows_for(read(DATA/f'resample_{phase}_job.json'),source_only)
    precision=DATA/'sigma100_4096'
    if sigma==100 and (precision/'active.json').exists():
        rows += rows_for(read(precision/'grid_jobs.json')[name],source_only)
    rows=pool(rows)
    if sigma==100 and (precision/'active.json').exists():
        assert all(r['samples']==4096 for r in rows)
    assert len(rows)==21*(7 if source_only else 10)
    assert len({(r['batch'],r['lr']) for r in rows})==len(rows)
    return rows


def fit_source(sigma,optimizer):
    rows=load_rows(sigma,optimizer,source_only=True)
    best=[min((r for r in rows if r['batch']==b),key=lambda r:r['loss']) for b in BATCHES[:7]]
    x,y=np.log([r['batch'] for r in best]),np.log([r['lr'] for r in best])
    p,a=np.polyfit(x,y,1)
    fit=dict(sigma=sigma,optimizer=optimizer,model='scalar',n_points=7,batch_sizes=list(BATCHES[:7]),
        source_optima=best,slope=float(p),intercept=float(a),coefficient=float(np.exp(a)),
        r_squared=float(1-np.sum((y-a-p*x)**2)/np.sum((y-y.mean())**2)),
        predicted_lr_256=float(np.exp(a)*256**p),coordinates='natural logarithms')
    canonical=DATA/f'{key(sigma,optimizer)}_source_fit.json'
    precision=DATA/'sigma100_4096'
    path=(precision/canonical.name if sigma==100 and (precision/'active.json').exists() else canonical)
    if path.exists():
        assert read(path)==fit, 'Saved scalar prediction changed'
    else:
        save(path,fit)
    if path!=canonical:
        save(canonical,fit)
    return fit


def launch(phase):
    DATA.mkdir(parents=True,exist_ok=True)
    path=DATA/f'{phase}_jobs.json'
    jobs=read(path) if path.exists() else {}
    plans={}
    if phase=='local':
        plan_path=DATA/'local_plan.json'
        plans=read(plan_path) if plan_path.exists() else {}
        if len(plans)<len(SIGMAS)*len(METHODS):
            coarse=read(DATA/'coarse_jobs.json')
            boundary=[]
            for sigma in SIGMAS:
                for optimizer in METHODS:
                    name=key(sigma,optimizer)
                    if name in plans:
                        continue
                    rows=rows_for(coarse[name])
                    extra=DATA/'resample_coarse_job.json'
                    if name=='sigma300_adam' and extra.exists():
                        rows=pool(rows+rows_for(read(extra)))
                    grids={}
                    for batch in BATCHES:
                        group=sorted((r for r in rows if r['batch']==batch),key=lambda r:r['lr'])
                        winner=min(range(len(group)),key=lambda i:group[i]['loss'])
                        if winner in (0,len(group)-1):
                            boundary.append(dict(group=name,batch=batch,lr=group[winner]['lr']))
                            continue
                        lo,mid,hi=[group[i]['lr'] for i in (winner-1,winner,winner+1)]
                        grids[str(batch)]=[*np.geomspace(lo,mid,6)[1:-1],*np.geomspace(mid,hi,6)[1:-1]]
                    if len(grids)==len(BATCHES):
                        plans[name]=grids
            save(plan_path,plans)
            save(DATA/'boundary_cases.json',boundary)
    if phase=='prediction':
        # Freeze all source-only predictions before reading any combined held-out results.
        plans={key(s,o):fit_source(s,o) for s in SIGMAS for o in METHODS}
    for sigma in SIGMAS:
        for optimizer in METHODS:
            name=key(sigma,optimizer)
            if name in jobs:
                continue
            if phase=='local' and name not in plans:
                print(f'Holding {name}: boundary optimum needs resolution')
                continue
            extra={}
            if phase=='local':
                extra['learning_rates_by_batch']={int(b):v for b,v in plans[name].items()}
            rates=(plans[name]['predicted_lr_256'],) if phase=='prediction' else LRS
            jobs[name]=submit(execute=True,partition='mit_normal,mit_preemptable',
                batches=(256,) if phase=='prediction' else BATCHES,
                optimizer=optimizer,sigma=sigma,model='scalar',learning_rates=rates,
                output_group='p3_scalar',settings_per_task=13 if phase=='coarse' else 8,
                max_parallel=10,exclude_nodes=('node1305',),**extra)
            save(path,jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('coarse','local','prediction','resample-coarse','resample-local'))
    phase=parser.parse_args().phase
    if phase.startswith('resample-'):
        resample(phase.split('-')[1])
    else:
        launch(phase)
