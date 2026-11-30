"""Compare 2D NQM optimal-LR curves across noise levels using saved sweeps."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style

DATA = Path(__file__).resolve().parent/'data/p3c_refined'
SIGMAS = (1, 10, 100, 300)
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


def main():
    apply_style()
    colors = plt.get_cmap('viridis')(np.linspace(.12, .88, len(SIGMAS)))
    markers = ('o', 's', '^', 'D')
    fig, axes = plt.subplots(1, 2, figsize=(7, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.31, top=.78, wspace=.28)
    records = []
    for ax, optimizer, name in zip(axes, ('adam', 'rmsprop'), ('Adam', 'RMSProp')):
        for sigma, color, marker in zip(SIGMAS, colors, markers):
            source = DATA/f'sigma{sigma}_{optimizer}_summary.json'
            summary = json.loads(source.read_text())
            selected = []
            for batch in BATCHES:
                group = [r for r in summary['rows'] if r['batch'] == batch]
                assert len(group) == 21 and len({r['lr'] for r in group}) == 21
                best = min(group, key=lambda r: r['loss'])
                saved = next(r for r in summary['best_tested'] if r['batch'] == batch)
                assert best['lr'] == saved['lr'] and best['loss'] == saved['loss']
                selected.append(best)
            ax.plot(BATCHES, [r['lr'] for r in selected], color=color,
                    marker=marker, markersize=4, linewidth=1.5)
            records.append(dict(optimizer=optimizer, sigma=sigma, source=str(source),
                                selected=selected, learning_rates_per_batch=21))
        ax.set(xscale='log', yscale='log', xlabel=r'Batch size $B$ (log scale)',
               ylabel=r'Best tested LR $\eta_{\mathrm{opt}}$ (log scale)', xlim=(.8, 640))
        ax.set_xticks(BATCHES, [str(b) for b in BATCHES])
        ax.tick_params(axis='x', labelsize=7)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(which='major', alpha=.15, linewidth=.5)
        ax.set_title(name, loc='left', fontweight='bold')
    fig.suptitle('P3.1(c): optimal learning rate across noise levels (2D)',
                 fontsize=12, fontweight='bold', y=.98)
    handles = [Line2D([], [], color=c, marker=m, markersize=4,
                      label=rf'$\sigma={s}$') for s,c,m in zip(SIGMAS, colors, markers)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .91), ncol=4)
    fig.text(.10, .19,
             r'$H=\mathrm{diag}(1,10)$; noise covariance $\sigma^2 I/B$; $N=8192$; 512 trajectories per setting.' '\n'
             r'Each point minimizes mean final loss over 21 tested LRs; lines connect measured grid optima.' '\n'
             r'Adam: $\beta_1=0.9$; RMSProp: $\beta_1=0$; both use $\beta_2=0.95$, $\epsilon=10^{-8}$.',
             fontsize=8, va='top', linespacing=1.35)
    payload = dict(model='2d', metric='mean final loss over 512 independent trajectories',
                   selection='minimum over the 21 tested learning rates for each batch and noise level',
                   curves=records)
    (DATA/'optimal_lr_vs_batch_by_sigma.json').write_text(json.dumps(payload, indent=2)+'\n')
    for ext in ('png', 'pdf'):
        path = plot_path(3, f'p31c_optimal_lr_vs_batch_by_sigma.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
