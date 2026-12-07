"""Held-out P3.2(b) measurements; never inputs to source fits."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent / 'data/batch_lm'
# Darken the bright end of viridis for readable markers and matching captions.
TARGET_COLORS = {b: tuple(.65*x for x in plt.get_cmap('viridis')(v)[:3])
                 for b, v in ((128, .9), (256, 1.))}

def load_targets():
    rows = []
    for run in json.loads((DATA / 'shared_inventory.json').read_text()):
        if 'a2-p32b-tgt' not in run['name']:
            continue
        c, s = run['config'], json.loads(run['summary_raw'])
        assert run['state'] == 'finished' and s['progress'] == 1
        assert c['train_tokens'] == 614400000 and c['batch_size'] in (128, 256)
        assert c['beta1'] == .9 and c['beta2'] == .95
        assert c['model_seed'] == c['data_seed'] == 42
        assert c['lr_schedule'] == 'linear' and c['warmup_percent'] == .01
        policy = 'lr' if c['weight_decay'] == .1 else 'wd'
        assert policy == 'lr' or c['learning_rate'] == .0015
        rows.append(dict(batch=c['batch_size'], lr=c['learning_rate'], wd=c['weight_decay'],
            val_loss=s['val_loss'], train_loss=s.get('train_loss'), policy=policy,
            run_id=run['id'], project='MIT-Deep-Learning-Alchemy/dla-shared-runs',
            url='https://forge.coreweave.com/wandb/MIT-Deep-Learning-Alchemy/dla-shared-runs/runs/' + run['id']))
    assert len(rows) == 12
    rows.sort(key=lambda r: (r['policy'], r['batch'], r[r['policy']]))
    (DATA / 'p32b_target_points.json').write_text(json.dumps(dict(
        metric='final logged validation loss', used_in_fits=False, points=rows), indent=2) + '\n')
    return rows

def overlay_targets(fig, axes, policy):
    """Add all held-out losses and their discrete best settings, without fitting."""
    rows = [r for r in load_targets() if r['policy'] == policy]
    symbol = r'\eta' if policy == 'lr' else r'\lambda'
    for i, batch in enumerate((128, 256)):
        group = [r for r in rows if r['batch'] == batch]
        assert len(group) == 3
        best = min(group, key=lambda r: r['val_loss'])
        color = TARGET_COLORS[batch]
        axes[0].plot([r[policy] for r in group], [r['val_loss'] for r in group],
            ls='none', marker=('v', 'P')[i], color=color, ms=5, label=rf'$B={batch}$ (held out)')
        axes[1].plot(batch, best[policy], ls='none', marker='D', color=color, ms=5)
        axes[2].plot(batch, best['val_loss'], ls='none', marker='D', color=color, ms=5)
        for ax in axes:
            fig.text(ax.get_position().x0, .105-i*.03,
                rf'$B={batch}:$ best tested ${symbol}={best[policy]:.5g},\ L={best["val_loss"]:.5f}$',
                color=color, fontsize=8, va='top')
    for ax in axes[1:]:
        ax.set_xticks([8,16,32,64,128,256], ['8','16','32','64','128','256'])
