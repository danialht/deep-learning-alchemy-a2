"""Export full local W&B histories and final losses for the completed P2(c) runs.

The legacy binary-history reader requires an isolated W&B 0.17.3 environment:
uv run --no-project --python .venv-cluster/bin/python --with wandb==0.17.3 \
    --with 'numpy<2' python -m experiments.a2.export_p2c_run_losses
This leaves the training environment's current W&B installation unchanged.
"""
import json
from pathlib import Path
from wandb.proto.wandb_internal_pb2 import Record
from wandb.sdk.internal.datastore import DataStore

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data/p2c'


def export():
    jobs = json.loads((DATA/'submitted_jobs.json').read_text())
    manifest = json.loads(Path(jobs[0]['manifest_path']).read_text())
    configs = {r['job_index']: r['config'] for r in manifest['jobs']}
    results = []
    for job in jobs:
        config = configs[job['job_index']]
        model = Path(config['model_dir'])/job['run_name']
        state = json.loads((model/'run_state.json').read_text())
        run_id = state['wandb_run_id']
        sources = list((model.parent.parent/'wandb/wandb').glob(f'run-*-{run_id}/run-{run_id}.wandb'))
        assert len(sources) == 1, sources
        store = DataStore()
        store.open_for_scan(str(sources[0]))
        history = []
        try:
            while True:
                data = store.scan_data()
                if data is None:
                    break
                record = Record()
                record.ParseFromString(data)
                if record.HasField('history'):
                    row = {(item.key or '.'.join(item.nested_key)): json.loads(item.value_json)
                           for item in record.history.item}
                    history.append(row)
        finally:
            store.close()
        val = sorted((r for r in history if 'val_loss' in r), key=lambda r:r['optimizer_step'])
        train = [r for r in history if 'train_loss' in r]
        assert val[-1]['optimizer_step'] == 37499
        assert {r['optimizer_step'] for r in train} == set(range(37500))
        path = DATA/f'target_history_{run_id}.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in history))
        results.append(dict(label=chr(65+job['job_index']), run_id=run_id,
                            learning_rate=config['learning_rate'], weight_decay=config['weight_decay'],
                            tokens=2457600000, final_val_loss=val[-1]['val_loss'],
                            reduction='final logged validation loss', history_path=str(path),
                            source=str(sources[0]), optimizer_steps=37500))
    path = ROOT/'data/p1b/x8vfmzpi/history.jsonl'
    history = [json.loads(line) for line in path.read_text().splitlines()]
    val = sorted((r for r in history if 'val_loss' in r), key=lambda r:r['optimizer_step'])
    assert val[-1]['optimizer_step'] == 37499
    results.append(dict(label='E', run_id='x8vfmzpi', learning_rate=.003, weight_decay=.1,
                        tokens=2457600000, final_val_loss=val[-1]['val_loss'],
                        reduction='final logged validation loss', history_path=str(path),
                        source='provided P1b run', optimizer_steps=37500))
    (DATA/'target_run_losses.json').write_text(json.dumps(results, indent=2)+'\n')
    return results

if __name__ == '__main__':
    for row in export():
        print(row['label'], row['run_id'], row['final_val_loss'])
