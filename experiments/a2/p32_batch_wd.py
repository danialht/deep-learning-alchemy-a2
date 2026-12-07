"""P3.2(b): eleven source WD settings at peak LR=.0015 and 614.4M tokens."""
import argparse
import json
from pathlib import Path

DATA=Path(__file__).resolve().parent/'data/batch_lm'
EXPERIMENT_KEY='a2-p32b-source-wd'
GRID={8:(.025,.4,1.6),16:(.025,.4,1.6),32:(.025,.4,1.6),64:(.8,1.6)}


def runs():
    from experiments.a2.cluster_launcher import config
    return [config(tokens=614_400_000,batch=batch,learning_rate=.0015,weight_decay=wd,
        diagnostics=False,optimizer_name='adamw',beta1=.9,beta2=.95,
        lr_schedule='linear',warmup_percent=.01,model_seed=42,data_seed=42,
        wandb_online=True,run_name_suffix=EXPERIMENT_KEY,wandb_tags=(EXPERIMENT_KEY,))
        for batch,decays in GRID.items() for wd in decays]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--dry-run',action='store_true')
    p.add_argument('--partition',default='sched_mit_sloan_gpu_r8,mit_preemptable')
    p.add_argument('--gpu',default='A100,H100,H200,B200,L40S')
    a=p.parse_args()
    configs=runs()
    for c in configs:
        for dataset in (c.train_dataset,c.val_dataset):
            if not Path(dataset.path).is_dir():
                raise FileNotFoundError(f'Missing dataset {dataset.path}; set DL_ALCHEMY_DATA_DIR to shared storage before submitting.')
    record=DATA/'p32b_source_submitted_jobs.json'
    if a.execute and record.exists():
        raise RuntimeError(f'Submission already recorded in {record}; inspect those jobs before resubmitting.')
    for c in configs:
        assert c.num_train_sequences==600_000 and c.num_micro_batches==1
        print(f'B={c.batch_size} lr={c.learning_rate:g} tokens=614400000 updates={600000//c.batch_size} '
              f'WD={c.weight_decay} W&B={c.wandb_entity}/{c.wandb_project}')
    if not (a.execute or a.dry_run):return
    from experiments.a2.cluster_launcher import launch_training_jobs
    jobs=launch_training_jobs(configs,gpu=a.gpu,partition=a.partition,max_parallel_runs=11,
        gpus=1,cpus=8,mem=64,time_limit='12:00:00',dry_run=a.dry_run)
    DATA.mkdir(parents=True,exist_ok=True)
    target=record if a.execute else DATA/'p32b_source_dry_run.json'
    target.write_text(json.dumps(jobs,indent=2)+'\n')
    for job in jobs:
        if job.get('manifest_path'):
            (Path(job['manifest_path']).parent/'submitted_jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
            break


if __name__=='__main__':main()
