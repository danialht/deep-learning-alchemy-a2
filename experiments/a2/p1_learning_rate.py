"""P1(c) target experiments on Slurm; P1(a,b) source sweeps are supplied."""
import argparse
import math

EXPERIMENT_KEY = 'a2-p1-D4915m'
LEARNING_RATES = (.0015, .003, .006)
TARGET_TOKENS = 4_915_200_000


def runs(predicted_lrs):
    """Combine the original target grid with the student's two predictions."""
    if len(predicted_lrs) != 2 or any(not math.isfinite(x) or x <= 0 for x in predicted_lrs):
        raise ValueError('Supply two positive finite predicted LRs from your source fits.')
    from experiments.a2.cluster_launcher import config
    return [config(tokens=TARGET_TOKENS, learning_rate=lr,
                   run_name_suffix=EXPERIMENT_KEY, wandb_tags=(EXPERIMENT_KEY,))
            for lr in dict.fromkeys((*LEARNING_RATES, *predicted_lrs))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predicted-lrs', type=float, nargs=2, required=True,
                        metavar=('ALL_SIX', 'LARGER_THREE'),
                        help='Two extra peak LRs: prediction from all six budgets, then the larger three.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Submit the target runs as a Slurm array.')
    mode.add_argument('--dry-run', action='store_true', help='Stage Slurm scripts/configs without submitting.')
    parser.add_argument('--gpu', default='any', help='any (H100/H200/B200/L40S), or comma-separated GPU types.')
    parser.add_argument('--max-parallel-runs', type=int, default=None)
    parser.add_argument('--partition', default='mit_normal_gpu')
    parser.add_argument('--account')
    parser.add_argument('--qos')
    parser.add_argument('--time-limit', default='06:00:00')
    args = parser.parse_args(argv)
    configs = runs(args.predicted_lrs)
    for c in configs:
        print(f'tokens={TARGET_TOKENS} lr={c.learning_rate:g} wd={c.weight_decay:g}')
    if args.execute or args.dry_run:
        from experiments.a2.cluster_launcher import launch_training_jobs
        return launch_training_jobs(configs, gpu=args.gpu, max_parallel_runs=args.max_parallel_runs,
                                    partition=args.partition, account=args.account, qos=args.qos,
                                    time_limit=args.time_limit, dry_run=args.dry_run)
    else:
        print('Preview only. Add --dry-run to stage Slurm files or --execute to submit.')


if __name__ == '__main__':
    main()
