"""Increase sigma=100 scalar sweeps to eight independent 512-sample replicas."""
import argparse
from pathlib import Path
from experiments.a2.p31_scalar.sweep import (
    DATA, METHODS, BATCHES, key, read, save, rows_for, pool, fit_source,
)
from experiments.a2.p31_sgd_sweep import submit

DIRECTORY = DATA/'sigma100_4096'


def launch_grid():
    DIRECTORY.mkdir(exist_ok=True)
    plan_path=DIRECTORY/'plan.json'
    if not plan_path.exists():
        plan={}
        for optimizer in METHODS:
            name=key(100,optimizer)
            summary=read(DATA/f'{name}_summary.json')
            grids={str(b):sorted(r['lr'] for r in summary['rows'] if r['batch']==b) for b in BATCHES}
            assert all(len(rates)==21 and len(set(rates))==21 for rates in grids.values())
            assert all(r['samples']==512 for r in summary['rows'])
            plan[name]=dict(learning_rates_by_batch=grids,additional_replicates=7,
                            trajectories_per_replicate=512,total_trajectories=4096)
            for suffix in ('source_fit','summary'):
                save(DIRECTORY/f'{name}_{suffix}_512.json',read(DATA/f'{name}_{suffix}.json'))
        save(plan_path,plan)
    plan=read(plan_path)
    path=DIRECTORY/'grid_jobs.json'
    jobs=read(path) if path.exists() else {}
    for optimizer in METHODS:
        name=key(100,optimizer)
        if name in jobs:
            continue
        jobs[name]=submit(execute=True,partition='mit_normal,mit_preemptable',
            batches=BATCHES,optimizer=optimizer,sigma=100,model='scalar',
            learning_rates_by_batch={int(b):v for b,v in plan[name]['learning_rates_by_batch'].items()},
            replicates=7,output_group='p3_scalar/sigma100_4096',settings_per_task=21,
            max_parallel=35,exclude_nodes=('node1305',))
        save(path,jobs)


def launch_predictions():
    jobs=read(DIRECTORY/'grid_jobs.json')
    for optimizer in METHODS:
        job=jobs[key(100,optimizer)]
        directory=Path(job['output_dir'])
        configs=read(directory/'manifest.json')['configs']
        assert len(configs)==1470
        # Check completion without examining held-out losses before fitting.
        for i,config in enumerate(configs):
            report=read(directory/f'task_{i:02d}.json')
            assert report['status']=='finite' and config['model']=='scalar' and config['sigma']==100
    save(DIRECTORY/'active.json',dict(sigma=100,samples_per_setting=4096))
    fits={key(100,o):fit_source(100,o) for o in METHODS}
    original=read(DATA/'prediction_jobs.json')
    path=DIRECTORY/'prediction_jobs.json'
    predictions=read(path) if path.exists() else {}
    for optimizer in METHODS:
        name=key(100,optimizer)
        if name in predictions:
            continue
        lr=fits[name]['predicted_lr_256']
        old_manifest=read(Path(original[name]['output_dir'])/'manifest.json')
        reuse=old_manifest['configs'][0]['learning_rate']==lr
        job=submit(execute=True,partition='mit_normal,mit_preemptable',batches=(256,),
            optimizer=optimizer,sigma=100,model='scalar',learning_rates=(lr,),
            replicates=7 if reuse else 8,output_group='p3_scalar/sigma100_4096',
            settings_per_task=8,max_parallel=1,exclude_nodes=('node1305',))
        predictions[name]=dict(job=job,reused_original=original[name] if reuse else None,
                               learning_rate=lr,total_trajectories=4096)
        save(path,predictions)


def prediction_result(optimizer):
    record=read(DIRECTORY/'prediction_jobs.json')[key(100,optimizer)]
    rows=rows_for(record['job'])
    if record['reused_original'] is not None:
        rows+=rows_for(record['reused_original'])
    result=pool(rows)
    assert len(result)==1 and result[0]['samples']==4096
    return result[0]


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('grid','prediction'))
    if parser.parse_args().phase=='grid': launch_grid()
    else: launch_predictions()
