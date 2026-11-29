"""P3.1(c): 2D noise sweeps; reuse sigma=1 and save held-out predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.a2.p31_sgd_sweep import submit

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data/p3c'
SIGMAS = (1,10,100,300)
BATCHES = (1,2,4,8,16,32,64,128,256,512)
SMALL_LRS = (1e-6,3e-6,1e-5,3e-5)
LRS = (*SMALL_LRS,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1,.3,1.)
REUSED = {
    'adam': ['p31-adam-cpu-_ajpk2ie', 'p31-adam-cpu-qr9u4zp0'],
    'rmsprop': ['p31-rmsprop-cpu-4iccgksb', 'p31-rmsprop-cpu-gwn7w216'],
}


def key(sigma, optimizer):
    return f'sigma{sigma}_{optimizer}'


def submit_grid(resume=False):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA/'grid_jobs.json'
    if path.exists() and not resume:
        raise RuntimeError('Grid already staged; use --resume only after checking existing submissions')
    jobs = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(jobs,indent=2)+'\n')
    for sigma in SIGMAS:
        for optimizer in REUSED:
            if key(sigma,optimizer) in jobs:
                continue
            jobs[key(sigma,optimizer)] = submit(execute=True, partition='mit_normal,mit_preemptable',
                batches=BATCHES, optimizer=optimizer, learning_rates=SMALL_LRS if sigma==1 else LRS,
                sigma=float(sigma), output_group='p3c', exclude_nodes=('node1305',), max_parallel=16, settings_per_task=13)
            path.write_text(json.dumps(jobs,indent=2)+'\n')


def load_rows(sigma, optimizer, *, source_only=False):
    jobs = json.loads((DATA/'grid_jobs.json').read_text())
    directories = [Path(jobs[key(sigma,optimizer)]['output_dir'])]
    if sigma==1:
        directories += [ROOT/'data/p3b'/name for name in REUSED[optimizer]]
    rows=[]
    for directory in directories:
        configs=json.loads((directory/'manifest.json').read_text())['configs']
        for i,config in enumerate(configs):
            if source_only and config['batch_size']>64:
                continue
            report=json.loads((directory/f'task_{i:02d}.json').read_text())
            assert config['sigma']==sigma and config['optimizer']==optimizer
            assert config['model']=='2d' and config['samples']==512 and config['total_examples']==8192
            with np.load(directory/f'task_{i:02d}.npz') as raw:
                losses=raw['final_losses']
                assert losses.shape==(512,) and np.isfinite(losses).all()
                mean=float(losses.mean()); se=float(losses.std(ddof=1)/np.sqrt(512))
            assert np.isclose(mean,report['mean_final_loss'])
            rows.append(dict(batch=config['batch_size'],lr=config['learning_rate'],loss=mean,se=se,
                             seed=report['seed'],source=str(directory/f'task_{i:02d}.npz')))
    assert len(rows)==(7 if source_only else 10)*len(LRS)
    assert len({(r['batch'],r['lr']) for r in rows})==len(rows)
    return rows


def fit_source(sigma, optimizer):
    rows=load_rows(sigma,optimizer,source_only=True)
    best=[min((r for r in rows if r['batch']==b),key=lambda r:r['loss']) for b in BATCHES[:7]]
    x=np.log([r['batch'] for r in best]); y=np.log([r['lr'] for r in best])
    p,a=np.polyfit(x,y,1)
    residual=float(np.sum((y-a-p*x)**2)); total=float(np.sum((y-y.mean())**2))
    fit=dict(sigma=sigma,optimizer=optimizer,n_points=7,batch_sizes=list(BATCHES[:7]),
             source_optima=best,slope=float(p),intercept=float(a),coefficient=float(np.exp(a)),
             r_squared=1-residual/total if total else None,
             predicted_lr_256=float(np.exp(a)*256**p),coordinates='natural logarithms',
             boundary_batches=[r['batch'] for r in best if r['lr'] in (min(LRS),max(LRS))])
    path=DATA/f'{key(sigma,optimizer)}_source_fit.json'
    if path.exists():
        assert json.loads(path.read_text())==fit
    else:
        path.write_text(json.dumps(fit,indent=2)+'\n')
    return fit


def submit_predictions():
    # Source-only fit reads no held-out losses. Save all predictions before tests.
    fits=[fit_source(s,o) for s in SIGMAS for o in REUSED]
    path=DATA/'prediction_jobs.json'
    if path.exists():
        raise RuntimeError('Prediction jobs already staged; inspect prediction_jobs.json')
    jobs={}
    path.write_text('{}\n')
    for fit in fits:
        jobs[key(fit['sigma'],fit['optimizer'])]=submit(execute=True,
            partition='mit_normal,mit_preemptable', batches=(256,),optimizer=fit['optimizer'],
            learning_rates=(fit['predicted_lr_256'],),sigma=float(fit['sigma']),output_group='p3c',exclude_nodes=('node1305',))
        path.write_text(json.dumps(jobs,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['submit-grid','submit-predictions'])
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.action=='submit-grid': submit_grid(resume=args.resume)
    else: submit_predictions()
