"""P1(d) Hyperball target sweep at 1.2288B tokens, submitted through Slurm."""
import argparse
import json
import math
from pathlib import Path

TARGET_TOKENS = 1_228_800_000
LEARNING_RATES = (.006, .008358, .01, .0105, .015, .03)
EXPERIMENT_KEY = 'a2-p1d-D1228m'


def runs(learning_rates=LEARNING_RATES):
    if not learning_rates or any(not math.isfinite(lr) or lr <= 0 for lr in learning_rates):
        raise ValueError('Learning rates must be positive and finite')
    from experiments.a2.cluster_launcher import config
    return [config(tokens=TARGET_TOKENS, optimizer_name='adamh', learning_rate=lr,
                   weight_decay=0., diagnostics=False, run_name_suffix=EXPERIMENT_KEY,
                   wandb_tags=(EXPERIMENT_KEY,)) for lr in dict.fromkeys(learning_rates)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learning-rates', type=float, nargs='+', default=LEARNING_RATES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--gpu', default='H100,H200,B200,L40S')
    parser.add_argument('--partition', default='mit_normal_gpu')
    parser.add_argument('--max-parallel-runs', type=int, default=None)
    parser.add_argument('--time-limit', default='06:00:00')
    args = parser.parse_args(argv)
    configs = runs(args.learning_rates)
    for c in configs:
        print(f'tokens={TARGET_TOKENS} optimizer={c.optimizer_name} lr={c.learning_rate:g} wd={c.weight_decay:g}')
    if not (args.execute or args.dry_run):
        print('Preview only; use --dry-run to stage or --execute to submit.')
        return
    from experiments.a2.cluster_launcher import launch_training_jobs
    jobs = launch_training_jobs(configs, gpu=args.gpu, partition=args.partition,
                                max_parallel_runs=args.max_parallel_runs,
                                time_limit=args.time_limit, dry_run=args.dry_run)
    if jobs and 'manifest_path' in jobs[0]:
        destination = Path(jobs[0]['manifest_path']).parent / 'submitted_jobs.json'
        destination.write_text(json.dumps(jobs, indent=2) + '\n')
        print(f'Submission record: {destination}')
    return jobs


if __name__ == '__main__':
    main()
