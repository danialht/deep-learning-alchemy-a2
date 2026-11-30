"""CPU Adam momentum sweeps for P3.1(d), with independent 512-trajectory replicas."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path
import numpy as np
from experiments.a2.p31d_sgd import read, save, COARSE_LRS, refinement_rates
from experiments.a2.p31_sgd_sweep import submit
from experiments.a2.p31_scalar.sweep import pool

DATA=Path(__file__).resolve().parent/'data/p3d_adam'
BETAS=(0.,.9,.95,.97,.99)
BATCHES=(16,256)


def key(beta): return f'beta1_{beta:g}'


def load_job(job,batch):
    directory=Path(job['output_dir'])
    configs=read(directory/'manifest.json')['configs']
    rows=[]
    for i,c in enumerate(configs):
        if c['batch_size']!=batch: continue
        report=read(directory/f'task_{i:02d}.json')
        assert report['status']=='finite'
        assert c['optimizer']=='adam' and c['beta2']==.95 and c['samples']==512
        path=directory/f'task_{i:02d}.npz'
        with np.load(path) as raw: losses=raw['final_losses']
        assert losses.shape==(512,) and np.isfinite(losses).all()
        rows.append(dict(batch=batch,lr=c['learning_rate'],loss=float(losses.mean()),
            se=float(losses.std(ddof=1)/np.sqrt(512)),samples=512,seed=c['seed'],source=str(path)))
    result=pool(rows)
    assert all(r['samples']==4096 and r['replicates']==8 for r in result)
    return result


def load_rows(beta,batch,phases=None):
    extended=phases is None and (DATA/'extension_active.json').exists() and batch==256 and beta in (0.,.9)
    if phases is None: phases=('coarse','local')
    rows=[]
    for phase in phases:
        job=read(DATA/f'{phase}_jobs.json')[key(beta)]
        rows.extend(dict(r,phase=phase) for r in load_job(job,batch))
    if extended:
        for phase in ('coarse','local'):
            job=read(DATA/f'extension_{phase}_jobs.json')[key(beta)]
            rows.extend(dict(r,phase=phase) for r in load_job(job,batch))
    assert len({r['lr'] for r in rows})==len(rows)
    return sorted(rows,key=lambda r:r['lr'])


def launch(phase):
    path=DATA/f'{phase}_jobs.json'
    jobs=read(path) if path.exists() else {}
    for beta in BETAS:
        if key(beta) in jobs: continue
        rates={b:list(COARSE_LRS) for b in BATCHES}
        if phase=='local':
            plan={}
            for b in BATCHES:
                rows=load_rows(beta,b,('coarse',))
                best=min(rows,key=lambda r:r['loss'])
                rates[b]=refinement_rates(best['lr'])
                plan[str(b)]=dict(coarse_best=best,learning_rates=rates[b])
            save(DATA/f'{key(beta)}_local_plan.json',plan)
        jobs[key(beta)]=submit(execute=True,partition='mit_normal,mit_preemptable',
            batches=BATCHES,optimizer='adam',beta1=beta,beta2=.95,
            learning_rates_by_batch=rates,replicates=8,settings_per_task=8,max_parallel=16,
            output_group='p3d_adam',exclude_nodes=('node1305','node1330'))
        save(path,jobs)


def schedule_followup(phase, jobs):
    """Run refinement/plotting only after successful completion of all input arrays."""
    record_path=DATA/f'{phase}_followup.json'
    if record_path.exists(): return read(record_path)
    template=next(iter(jobs.values()))['command']
    command=[arg for arg in template[:-1] if not arg.startswith(('--array=', '--job-name=', '--output='))]
    dependencies=':'.join(j['slurm_array_id'] for j in jobs.values())
    root=Path(__file__).resolve().parents[2]
    module='experiments.a2.plot_p31d_adam' if phase=='plot' else 'experiments.a2.p31d_adam auto-local'
    script=(f'cd {shlex.quote(str(root))} && '
            f'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {shlex.quote(sys.executable)} -m {module}')
    command += [f'--dependency=afterok:{dependencies}', '--kill-on-invalid-dep=yes',
                f'--job-name=p31d-adam-{phase}', f'--output={DATA}/{phase}-%j.log', '--wrap',script]
    result=subprocess.check_output(command,text=True).strip().split(';')[0]
    record=dict(slurm_job_id=result,phase=phase,dependencies=dependencies,command=command)
    save(record_path,record)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('coarse','local','auto-local','schedule'))
    phase=parser.parse_args().phase
    if phase=='schedule':
        print(schedule_followup('auto-local',read(DATA/'coarse_jobs.json'))['slurm_job_id'])
    elif phase=='auto-local':
        launch('local')
        print(schedule_followup('plot',read(DATA/'local_jobs.json'))['slurm_job_id'])
    else:
        launch(phase)
