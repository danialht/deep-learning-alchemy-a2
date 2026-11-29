"""Export unsampled loss histories from the five local, offline W&B runs."""
import argparse
import csv
import json
import math
from pathlib import Path

from wandb.proto.wandb_internal_pb2 import Record
from wandb.sdk.internal.datastore import DataStore

OUTPUT = Path(__file__).resolve().parent / 'data' / 'p1c'


def export(manifest):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    for job in json.loads(Path(manifest).read_text())['jobs']:
        config = job['config']
        root = Path(config['model_dir'])
        matches = []
        for path in root.glob(f"*{config['run_name_suffix']}/metadata.json"):
            meta = json.loads(path.read_text())
            if meta['learning_rate'] == config['learning_rate']:
                matches.append(path.parent)
        if len(matches) != 1:
            raise ValueError(f'Expected one model directory, found {matches}')
        model = matches[0]
        state = json.loads((model / 'run_state.json').read_text())
        run_id = state['wandb_run_id']
        sources = list((root.parent / 'wandb' / 'wandb').glob(f'offline-run-*-{run_id}/run-{run_id}.wandb'))
        if len(sources) != 1:
            raise ValueError(f'Expected one offline history for {run_id}')
        summary = dict(job_index=job['job_index'], learning_rate=config['learning_rate'],
                       run_id=run_id, source=str(sources[0]), reduction='minimum_logged')
        values = {'val_loss': [], 'train_loss': []}
        store = DataStore()
        store.open_for_scan(str(sources[0]))
        try:
            with (OUTPUT / f'target_history_{run_id}.jsonl').open('w') as out:
                while True:
                    data = store.scan_data()
                    if data is None:
                        break
                    record = Record()
                    record.ParseFromString(data)
                    if not record.HasField('history'):
                        continue
                    row = {item.key: json.loads(item.value_json) for item in record.history.item
                           if item.key in ('_step', 'optimizer_step', 'train_loss', 'val_loss', 'progress', 'learning_rate')}
                    if not any(key in row for key in values):
                        continue
                    out.write(json.dumps(row) + '\n')
                    for metric in values:
                        if metric in row:
                            if not math.isfinite(row[metric]):
                                raise ValueError(f'Nonfinite {metric} in {run_id}')
                            values[metric].append((row[metric], row['optimizer_step']))
        finally:
            store.close()
        for metric, history in values.items():
            loss, step = min(history)
            summary.update({metric: loss, metric + '_optimizer_step': step,
                            metric + '_count': len(history)})
        summaries.append(summary)
        print(summary, flush=True)
    with (OUTPUT / 'target_run_losses.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    export(parser.parse_args().manifest)
