"""Extend the two boundary-limited B=256 Adam sweeps to LR=1."""
import argparse
import numpy as np
from experiments.a2.p31d_adam import DATA, key, read, save, load_job, load_rows
from experiments.a2.p31_sgd_sweep import submit


def launch(phase):
    path=DATA/f'extension_{phase}_jobs.json'
    jobs=read(path) if path.exists() else {}
    for beta in (0.,.9):
        name=key(beta)
        if name in jobs: continue
        if phase=='coarse':
            rates=[10.**-.5,1.]
        else:
            rows=load_rows(beta,256,phases=('coarse','local'))
            rows+=load_job(read(DATA/'extension_coarse_jobs.json')[name],256)
            best=min(rows,key=lambda r:r['loss'])
            rates=[best['lr']*10.**(j/10) for j in (-4,-3,-2,-1,1,2,3,4)]
            rates=[float(v) for v in rates if 1e-4<=v<=1 and not any(np.isclose(v,r['lr'],rtol=1e-12,atol=0) for r in rows)]
            save(DATA/f'{name}_extension_plan.json',dict(best_before_refinement=best,learning_rates=rates))
        jobs[name]=submit(execute=True,partition='mit_normal,mit_preemptable',batches=(256,),
            optimizer='adam',beta1=beta,beta2=.95,learning_rates=rates,
            replicates=8,settings_per_task=8,max_parallel=16,output_group='p3d_adam',
            exclude_nodes=('node1305','node1330'))
        save(path,jobs)


def activate():
    for phase in ('coarse','local'):
        for job in read(DATA/f'extension_{phase}_jobs.json').values(): load_job(job,256)
    save(DATA/'extension_active.json',dict(batch=256,beta1=[0.,.9],max_lr=1.,samples=4096))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('coarse','local','activate'))
    phase=parser.parse_args().phase
    activate() if phase=='activate' else launch(phase)
