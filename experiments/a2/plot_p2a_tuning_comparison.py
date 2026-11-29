"""Compare best measured final validation losses: joint tuning versus P1 LR tuning."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style, COLORS, CHARCOAL

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'p2a_gp'


def main():
    with (ROOT/'data'/'p1b'/'minimum_losses.csv').open() as stream:
        lr_rows = list(csv.DictReader(stream))
    with (DATA/'final_validation_losses.csv').open() as stream:
        joint_rows = list(csv.DictReader(stream))
    results = []
    for budget in sorted({int(r['tokens']) for r in joint_rows}):
        lr = [r for r in lr_rows if int(r['tokens']) == budget]
        joint = [r for r in joint_rows if int(r['tokens']) == budget]
        assert len(lr) == 3 and len(joint) == 9
        assert all(float(r['weight_decay']) == .1 for r in lr)
        best_lr = min(lr, key=lambda r: float(r['last_logged_val_loss']))
        best_joint = min(joint, key=lambda r: float(r['final_val_loss']))
        loss_lr, loss_joint = float(best_lr['last_logged_val_loss']), float(best_joint['final_val_loss'])
        results.append(dict(tokens=budget, lr_only_loss=loss_lr, joint_loss=loss_joint,
                            loss_reduction=loss_lr-loss_joint, metric='final logged validation loss',
                            relative_loss_reduction=(loss_lr-loss_joint)/loss_lr,
                            lr_only_run_id=best_lr['run_id'], joint_run_id=best_joint['run_id'],
                            lr_only_lr=float(best_lr['learning_rate']), lr_only_wd=.1,
                            joint_lr=float(best_joint['learning_rate']), joint_wd=float(best_joint['weight_decay']),
                            lr_only_run_url=best_lr['run_url'], joint_run_url=best_joint['run_url'],
                            lr_only_n=len(lr), joint_n=len(joint)))
    with (DATA/'tuning_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    tokens = np.array([r['tokens']/1e9 for r in results])
    lr_loss = np.array([r['lr_only_loss'] for r in results])
    joint_loss = np.array([r['joint_loss'] for r in results])
    delta = (lr_loss-joint_loss)/lr_loss
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
    fig.subplots_adjust(left=.10, right=.98, bottom=.27, top=.79, wspace=.37)
    axes[0].scatter(tokens, lr_loss, color=COLORS[0], marker='o', s=28, zorder=3)
    axes[0].scatter(tokens, joint_loss, color=COLORS[1], marker='s', s=28, zorder=3)
    axes[0].set_ylabel('Best final validation loss')
    axes[0].set_title('(a) Best measured loss', loc='left', fontweight='bold')
    axes[0].margins(y=.12)
    axes[1].scatter(tokens, delta, color=CHARCOAL, marker='D', s=28, zorder=3)
    axes[1].set_yscale('log')
    axes[1].yaxis.set_minor_locator(NullLocator())
    axes[1].set_ylabel('Relative gain (log scale)')
    axes[1].set_title('(b) Benefit of joint tuning', loc='left', fontweight='bold')
    if not np.all(delta > 0):
        raise ValueError('Log-scale gain requires positive relative gains at every budget')
    axes[1].set_ylim(delta.min()/1.5, delta.max()*1.6)
    for x, y in zip(tokens, delta):
        axes[1].annotate(f'{y:.3g}', (x, y), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=8)
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xticks(tokens, [f'{d:g}' for d in tokens])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(tokens.min()*.80, tokens.max()*1.25)
        ax.set_xlabel('Token budget (B tokens; log scale)')
        ax.grid(True, which='major', color='#e5e5e5', linewidth=.5)
    handles = [Line2D([], [], marker='o', color=COLORS[0], linestyle='none', label='LR only (WD = 0.1)'),
               Line2D([], [], marker='s', color=COLORS[1], linestyle='none', label='LR + WD'),
               Line2D([], [], marker='D', color=CHARCOAL, linestyle='none', label='Relative gain')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .98), ncol=3)
    fig.text(.10, .08, 'Lowest final validation loss among 3 LR-only runs (P1) or 9 joint-tuning runs (P2) per budget.\n'
             r'Gain $=(L_{\mathrm{LR}}-L_{\mathrm{LR+WD}})/L_{\mathrm{LR}}$; positive values favor joint tuning. Search grids differ.',
             fontsize=8, va='top', linespacing=1.3)
    for ext in ('png', 'pdf'):
        path = plot_path(2, f'p2a_tuning_loss_comparison.{ext}')
        fig.savefig(path, bbox_inches='tight', pad_inches=.12)
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
