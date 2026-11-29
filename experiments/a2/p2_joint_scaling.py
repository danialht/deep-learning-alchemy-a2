"""P2(c): submit four target runs, reusing the supplied LR=.003, WD=.1 run."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENT_KEY = 'a2-p2c-D2457m'


def runs():
    from experiments.a2.cluster_launcher import config
    plan = json.loads((ROOT/'data/p2c/proposed_jobs.json').read_text())
    prediction = json.loads((ROOT/'data/p2c/product_prediction.json').read_text())
    assert plan['common']['tokens'] == prediction['target_tokens'] == 2_457_600_000
    assert plan['new_runs'][0]['weight_decay'] == prediction['predicted_wd']
    configs = [config(tokens=plan['common']['tokens'], learning_rate=r['learning_rate'],
                      weight_decay=r['weight_decay'], optimizer_name='adamw', diagnostics=False,
                      lr_schedule='linear', warmup_percent=.01, model_seed=42, data_seed=42,
                      beta1=.9, beta2=.95, batch=64, wandb_online=True,
                      run_name_suffix=EXPERIMENT_KEY, wandb_tags=(EXPERIMENT_KEY,))
               for r in plan['new_runs']]
    assert len(configs) == 4
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--partition', default='mit_preemptable')
    parser.add_argument('--gpu', default='H100,H200,B200,L40S')
    args = parser.parse_args()
    configs = runs()
    for c in configs:
        print(f'tokens={c.num_train_sequences*1024} lr={c.learning_rate:.12g} wd={c.weight_decay:.12g} '
              f'optimizer={c.optimizer_name} wandb={c.wandb_entity}/{c.wandb_project}')
    if not (args.execute or args.dry_run):
        print('Preview only. Use --execute to submit or --dry-run to stage.')
        return
    from experiments.a2.cluster_launcher import launch_training_jobs
    jobs = launch_training_jobs(configs, partition=args.partition, gpu=args.gpu,
                                max_parallel_runs=4, gpus=1, cpus=8, mem=64,
                                time_limit='06:00:00', dry_run=args.dry_run)
    for job in jobs:
        if 'manifest_path' in job:
            (Path(job['manifest_path']).parent/'submitted_jobs.json').write_text(json.dumps(jobs, indent=2)+'\n')
            break
    if args.execute:
        (ROOT/'data/p2c/submitted_jobs.json').write_text(json.dumps(jobs, indent=2)+'\n')


if __name__ == '__main__':
    main()
