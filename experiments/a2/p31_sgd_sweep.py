"""Submit or run the requested P3.1(a) CPU-only SGD source sweep."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BATCHES = (1, 2, 4, 8, 16, 32, 64)
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def run_task(manifest, task_id):
    import numpy as np
    import torch
    from experiments.a2.nqm import simulate
    torch.set_num_threads(1)
    payload = json.loads(Path(manifest).read_text())
    if not 0 <= task_id < len(payload['configs']):
        raise ValueError('Invalid task index')
    source = ROOT / 'experiments/a2/nqm.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != payload['simulator_sha256']:
        raise RuntimeError('Simulator changed after staging; refusing mixed-code results')
    config = payload['configs'][task_id]
    target = Path(payload['output_dir']) / f'task_{task_id:02d}'
    try:
        result = simulate(**config)
    except FloatingPointError as error:
        report = dict(config=config, seed=config['seed'], status='nonfinite',
                      reason=str(error), mean_final_loss=None, final_loss_standard_error=None,
                      simulator_sha256=payload['simulator_sha256'],
                      slurm_job_id=os.environ.get('SLURM_JOB_ID'), raw_data=None)
        Path(str(target)+'.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2), flush=True)
        return
    # Raw per-trajectory final losses are retained alongside the mean curve.
    np.savez_compressed(str(target)+'.npz', initial_weights=result.initial_weights.numpy(),
                        final_weights=result.final_weights.numpy(),
                        final_losses=result.final_losses.numpy(),
                        mean_loss_history=result.mean_loss_history.numpy(),
                        optimizer_updates=np.arange(result.config['updates']+1))
    report = dict(config=result.config, seed=result.seed, status='finite',
                  mean_final_loss=result.mean_final_loss,
                  final_loss_standard_error=(result.final_loss_standard_error
                                             if math.isfinite(result.final_loss_standard_error) else None),
                  simulator_sha256=payload['simulator_sha256'],
                  slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
                  raw_data=str(target)+'.npz')
    Path(str(target)+'.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


def submit(*, execute=False, partition='mit_normal', batches=BATCHES, optimizer='sgd', learning_rates=LEARNING_RATES,
           sigma=1., output_group=None, max_parallel=None, settings_per_task=1, exclude_nodes=(),
           learning_rates_by_batch=None, model='2d', replicates=1, momentum=0., beta1=.9, beta2=.95):
    if type(replicates) is not int or replicates < 1:
        raise ValueError('replicates must be a positive integer')
    if type(settings_per_task) is not int or settings_per_task < 1:
        raise ValueError("settings_per_task must be a positive integer")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('sigma must be finite and nonnegative')
    if max_parallel is not None and (type(max_parallel) is not int or max_parallel < 1):
        raise ValueError('max_parallel must be a positive integer')
    if not learning_rates or len(set(learning_rates)) != len(learning_rates) or any(not math.isfinite(lr) or lr <= 0 for lr in learning_rates):
        raise ValueError('Supply distinct finite positive learning rates')
    if not batches or len(set(batches)) != len(batches) or any(b <= 0 or 8192 % b for b in batches):
        raise ValueError('Supply distinct positive batch sizes dividing 8192')
    if optimizer not in ('sgd', 'adam', 'rmsprop'):
        raise ValueError('Unknown optimizer')
    if not math.isfinite(momentum) or not 0 <= momentum < 1:
        raise ValueError('momentum must be finite and in [0, 1)')
    if optimizer != 'sgd' and momentum != 0:
        raise ValueError('momentum is only supported for SGD')
    for name,value in (('beta1',beta1),('beta2',beta2)):
        if not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f'{name} must be finite and in [0, 1)')
    if model not in ('2d', 'scalar'):
        raise ValueError('Unknown quadratic model')
    if learning_rates_by_batch is not None:
        if set(learning_rates_by_batch) != set(batches):
            raise ValueError('Per-batch LR grid must cover exactly the requested batches')
        for rates in learning_rates_by_batch.values():
            if not rates or len(set(rates)) != len(rates) or any(not math.isfinite(lr) or lr <= 0 for lr in rates):
                raise ValueError('Supply distinct finite positive learning rates for each batch')
    stage_root = ROOT/'temp_scripts'
    stage_root.mkdir(exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'p31-{optimizer}-cpu-', dir=stage_root))
    output = ROOT/'experiments/a2/data'/(output_group or ('p3a' if optimizer == 'sgd' else 'p3b'))/stage.name
    output.mkdir(parents=True)
    logs = stage/'logs'
    logs.mkdir()
    seeds = set()
    configs = []
    for batch in batches:
        rates = learning_rates_by_batch[batch] if learning_rates_by_batch is not None else learning_rates
        for lr in (lr for lr in rates for _ in range(replicates)):
            seed = secrets.randbits(63)
            while seed in seeds:
                seed = secrets.randbits(63)
            seeds.add(seed)
            configs.append(dict(batch_size=batch, learning_rate=lr, optimizer=optimizer,
                                samples=512, total_examples=8192, model=model, sigma=sigma,
                                momentum=momentum, beta1=beta1, beta2=beta2, seed=seed, record_history=False))
    payload = dict(configs=configs, output_dir=str(output),
                   simulator_sha256=hashlib.sha256((ROOT/'experiments/a2/nqm.py').read_bytes()).hexdigest())
    task_groups = [list(range(i, min(i+settings_per_task, len(configs))))
                   for i in range(0, len(configs), settings_per_task)]
    payload['task_groups'] = task_groups
    manifest = stage/'manifest.json'
    manifest.write_text(json.dumps(payload, indent=2)+'\n')
    (output/'manifest.json').write_text(manifest.read_text())
    script = stage/'job.sh'
    script.write_text('#!/bin/bash\nset -euo pipefail\n'
                      'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n'
                      'export PYTHONUNBUFFERED=1\n'
                      f'cd {shlex.quote(str(ROOT))}\n'
                      f'exec {shlex.quote(os.path.abspath(sys.executable))} '
                      '-m experiments.a2.p31_sgd_sweep '
                      f'--manifest {shlex.quote(str(manifest))}\n')
    command = ['sbatch', '--parsable', f'--partition={partition}', '--nodes=1', '--ntasks=1',
               '--cpus-per-task=1', '--mem=4G', '--time=00:10:00', f'--array=0-{len(task_groups)-1}' + (f'%{max_parallel}' if max_parallel else ''),
               f'--job-name=p31-{optimizer}-cpu', f'--output={logs}/%A_%a.out', str(script)]
    excluded = set(exclude_nodes)
    if 'mit_preemptable' in partition.split(','):
        inventory = subprocess.check_output(['sinfo', '-N', '-h', '-p', partition, '-o', '%N|%G'], text=True)
        excluded.update(line.split('|')[0] for line in inventory.splitlines() if 'gpu:' in line)
    if excluded:
        command.insert(-1, '--exclude='+','.join(sorted(excluded)))
    subprocess.run(['bash', '-n', str(script)], check=True)
    record = dict(command=command, manifest=str(manifest), output_dir=str(output), submitted=False)
    # Persist before submission so a failed client never loses the staged configuration.
    (stage/'submission.json').write_text(json.dumps(record, indent=2)+'\n')
    if execute:
        response = subprocess.run(command, capture_output=True, text=True, check=True)
        job_id = response.stdout.strip().split(';')[0]
        if not job_id.isdigit():
            raise RuntimeError(f'Unexpected sbatch response; check queue before retrying: {response.stdout!r}')
        record.update(submitted=True, slurm_array_id=job_id)
        if response.stderr:
            print(response.stderr, file=sys.stderr)
    (stage/'submission.json').write_text(json.dumps(record, indent=2)+'\n')
    (output/'submission.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--manifest', type=Path)
    parser.add_argument('--optimizer', choices=('sgd', 'adam', 'rmsprop'), default='sgd')
    parser.add_argument('--momentum', type=float, default=0.)
    parser.add_argument('--beta1', type=float, default=.9)
    parser.add_argument('--beta2', type=float, default=.95)
    parser.add_argument('--learning-rates', type=float, nargs='+', default=list(LEARNING_RATES))
    parser.add_argument('--batches', type=int, nargs='+', default=list(BATCHES))
    parser.add_argument('--partition', default='mit_normal')
    parser.add_argument('--task-id', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    args = parser.parse_args()
    if args.manifest:
        payload = json.loads(args.manifest.read_text())
        groups = payload.get('task_groups')
        if groups is not None and not 0 <= args.task_id < len(groups):
            raise ValueError('Invalid Slurm array task index')
        for index in groups[args.task_id] if groups is not None else [args.task_id]:
            run_task(args.manifest, index)
    else:
        submit(execute=args.execute, partition=args.partition, batches=args.batches, optimizer=args.optimizer,
               learning_rates=args.learning_rates, momentum=args.momentum, beta1=args.beta1, beta2=args.beta2)


if __name__ == '__main__':
    main()
