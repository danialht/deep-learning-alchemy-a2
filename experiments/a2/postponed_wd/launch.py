"""Preview, stage, or submit K={1,2,4}, initialization seeds 42--44."""
import argparse
from dataclasses import fields
import json
from pathlib import Path

from experiments.a2.cluster_launcher import config
from experiments.a2.postponed_wd.train import TrainConfig
from experiments.a2.postponed_wd.cluster_train import launch_training_jobs


def runs():
    configs = []
    for interval in (1, 2, 4):
        for seed in (42, 43, 44):
            base = config(tokens=153_600_000, batch=64, diagnostics=False,
                          learning_rate=.0015, weight_decay=.4, beta1=.9, beta2=.95,
                          lr_schedule='linear', warmup_percent=.01,
                          model_seed=seed, data_seed=42, wandb_online=True,
                          optimizer_builder='experiments.a2.postponed_wd.optimizer:build_optimizer',
                          optimizer_kwargs={'interval': interval},
                          run_name_suffix=f'a2-postponed-wd-K{interval}-seed{seed}',
                          wandb_tags=('a2-postponed-wd', f'K{interval}', f'seed{seed}'))
            values = {f.name: getattr(base, f.name) for f in fields(base)}
            values['model_dir'] = str(Path(base.model_dir) / 'a2-postponed-wd')
            configs.append(TrainConfig(**values))
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--partition', default='mit_preemptable')
    parser.add_argument('--gpu', default='H100,H200,B200,L40S')
    parser.add_argument('--max-parallel-runs', type=int, default=9)
    args = parser.parse_args()
    configs = runs()
    for c in configs:
        print(f"K={c.optimizer_kwargs['interval']} model_seed={c.model_seed} "
              f"data_seed={c.data_seed} tokens={c.num_train_sequences*1024} "
              f"lr={c.learning_rate} wd={c.weight_decay}")
    if not (args.execute or args.dry_run):
        print('Preview only. --dry-run stages scripts; --execute submits.')
        return
    jobs = launch_training_jobs(configs, partition=args.partition, gpu=args.gpu,
                                max_parallel_runs=args.max_parallel_runs,
                                dry_run=args.dry_run, time_limit='02:00:00')
    for job in jobs:
        if 'manifest_path' in job:
            (Path(job['manifest_path']).parent/'submitted_jobs.json').write_text(
                json.dumps(jobs, indent=2)+'\n')
            break


if __name__ == '__main__':
    main()
