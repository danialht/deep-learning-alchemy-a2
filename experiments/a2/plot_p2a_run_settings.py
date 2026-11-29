"""Plot the joint quadratic LR/WD optimum at each P2(a) token budget.

Run after plot_p2a_contours: python -m experiments.a2.plot_p2a_run_settings
"""
import csv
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

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'p2a_gp'


def main(include_product=False):
    fits = sorted(json.loads((DATA/'quadratic_fits.json').read_text()), key=lambda r: r['tokens'])
    tokens = np.array([r['tokens'] for r in fits])
    lr = np.array([r['optimum_lr'] for r in fits])
    wd = np.array([r['optimum_wd'] for r in fits])
    product = lr * wd
    assert len(fits) == 4 and len(np.unique(tokens)) == 4
    assert np.isfinite(lr).all() and np.isfinite(wd).all() and (lr > 0).all() and (wd > 0).all()
    apply_style()
    fig, axes = plt.subplots(1, 3 if include_product else 2, figsize=(7, 3.8))
    if include_product:
        fig.subplots_adjust(left=.09, right=.99, top=.80, bottom=.34, wspace=.65)
    else:
        fig.subplots_adjust(left=.10, right=.98, top=.80, bottom=.27, wspace=.38)
    labels = ((r'$\eta_*$', r'$\lambda_*$', r'$\eta_*\lambda_*$') if include_product else
              (r'Optimal peak LR $\eta_*$', r'Optimal weight decay $\lambda_*$'))
    titles = (('(a) Optimal LR', '(b) Optimal WD', '(c) Optimal product') if include_product else
              ('(a) Optimal learning rate', '(b) Optimal weight decay'))
    tick_sets = (([.0015, .002, .003], [.15, .3, .5, 1.], [.0004, .0008, .0016]) if include_product else
                 ([.0015, .002, .0025, .003], [.15, .2, .3, .5, 1.]))
    for ax, values, label, title, ticks, precision in zip(
            axes, (lr, wd, product),
            labels, titles, tick_sets,
            ('.5f', '.3f', '.3g')):
        ax.scatter(tokens/1e9, values, marker='*', facecolors='white',
                   edgecolors='#D55E00', linewidths=1.2, s=65 if include_product else 85, zorder=3)
        for x, y in zip(tokens/1e9, values):
            ax.annotate(format(y, precision),
                        (x, y), xytext=(0, 10), textcoords='offset points',
                        ha='center', fontsize=7 if include_product else 8)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xticks(tokens/1e9, [f'{d/1e9:g}' for d in tokens])
        if include_product:
            ax.tick_params(axis='x', labelsize=7, labelrotation=30)
            ax.tick_params(axis='y', labelsize=7)
        ax.set_yticks(ticks, [f'{v:g}' for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(tokens.min()/1e9*.80, tokens.max()/1e9*1.25)
        ax.set_ylim(min(values.min()/1.15, min(ticks)/1.05), max(values.max()*1.3, max(ticks)*1.05))
        if include_product:
            ax.set_xlabel('Token budget (B tokens)\n(log scale)', fontsize=9)
        else:
            ax.set_xlabel('Token budget (B tokens; log scale)')
        ax.set_ylabel(label+' (log scale)')
        ax.set_title(title, loc='left', fontweight='bold')
        ax.grid(True, which='major', color='#e5e5e5', linewidth=.5)
    handle = Line2D([], [], marker='*', markersize=10, markerfacecolor='white',
                    markeredgecolor='#D55E00', linestyle='none', label='Joint quadratic minimum')
    fig.legend(handles=[handle], loc='upper center', bbox_to_anchor=(.54, .98), frameon=False)
    fig.text(.10, .08, 'One optimum per budget from a quadratic fit to final validation loss in ln(LR) and ln(WD).\n'
             'LR and WD are optimized jointly within the measured grid; nine runs inform each fit.',
             fontsize=8, va='top', linespacing=1.3)
    points = [dict(tokens=r['tokens'], optimal_learning_rate=r['optimum_lr'],
                   optimal_weight_decay=r['optimum_wd'], fitted_loss=r['optimum_loss'],
                   optimal_product=r['optimum_lr']*r['optimum_wd'],
                   optimum_on_boundary=r['optimum_on_boundary'], source='quadratic_fits.json') for r in fits]
    with (DATA/'run_settings_plot_points.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    part = 'p2b' if include_product else 'p2a'
    for ext in ('png', 'pdf'):
        path = plot_path(2, f'{part}_run_settings_vs_tokens.{ext}')
        fig.savefig(path, bbox_inches='tight', pad_inches=.12)
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
