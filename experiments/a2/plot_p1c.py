"""Fit optimal-LR scaling from cached P1(b) optima and predict at 4.9152B tokens.

Run: python -m experiments.a2.plot_p1c
No new W&B data or training is needed.
"""
import csv
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style, CHARCOAL

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT/'data'/'p1c'
TARGET = 4_915_200_000
REFERENCE = 153_600_000


def main(target_runs_manifest=None):
    target_runs = []
    if target_runs_manifest is not None:
        manifest = Path(target_runs_manifest)
        for job in json.loads(manifest.read_text())['jobs']:
            config = job['config']
            tokens = (config['num_train_sequences'] * config['train_dataset']['context_length']
                      * config['num_epochs'])
            if tokens != TARGET:
                raise ValueError(f'Expected target budget {TARGET}, got {tokens}')
            target_runs.append(dict(job_index=job['job_index'], tokens=tokens,
                                    learning_rate=config['learning_rate'],
                                    source_manifest=str(manifest.resolve())))
        if len(target_runs) != 5 or len({r['learning_rate'] for r in target_runs}) != 5:
            raise ValueError('Expected five distinct target-run learning rates')
        with (DATA_DIR/'target_run_losses.csv').open() as source:
            losses = {int(r['job_index']): r for r in csv.DictReader(source)}
        target_runs.sort(key=lambda r: r['learning_rate'])
        for run, label, marker, color in zip(target_runs, 'ABCDE', ('o', '^', 'D', 'v', 'P'),
                                           ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00')):
            loss = losses[run['job_index']]
            if float(loss['learning_rate']) != run['learning_rate']:
                raise ValueError('Loss history does not match run learning rate')
            run.update(label=label, marker=marker, color=color,
                       val_loss=float(loss['val_loss']), train_loss=float(loss['train_loss']))
    with (ROOT/'data'/'p1b'/'learning_rate_fits.csv').open() as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row['tokens'] = int(row['tokens'])
        row['optimal_learning_rate'] = float(row['optimal_learning_rate'])
    budgets = sorted({r['tokens'] for r in rows})
    if len(rows) != 12 or len(budgets) != 6:
        raise ValueError('Expected six P1(b) optima per loss metric')
    apply_style()
    colors = [matplotlib.colormaps['viridis'](v) for v in (.15, .45, .75)] + ['#D55E00', '#CC79A7', '#0072B2']
    specifications = [('largest_three', 'Three largest budgets', '#8C564B', 's'),
                      ('all_six', 'All six budgets', CHARCOAL, 'o')]
    fig, axes = plt.subplots(1, 2, figsize=(7, 7.7))
    fig.subplots_adjust(left=.10, right=.98, bottom=.50, top=.80, wspace=.40)
    results = []
    for col, metric in enumerate(('val_loss', 'train_loss')):
        ax = axes[col]
        points = sorted((r for r in rows if r['metric'] == metric), key=lambda r: r['tokens'])
        for point, color in zip(points, colors):
            ax.plot(point['tokens']/1e9, point['optimal_learning_rate'], marker='*',
                    markersize=10, markerfacecolor='white', markeredgecolor=color,
                    markeredgewidth=1.2, linestyle='none', zorder=4)
        for index, (subset, label, color, marker) in enumerate(specifications):
            selected = points[-3:] if subset == 'largest_three' else points
            x = np.log([r['tokens']/REFERENCE for r in selected])
            y = np.log([r['optimal_learning_rate'] for r in selected])
            slope, intercept = np.polyfit(x, y, 1)
            residual = y-(intercept+slope*x)
            r2 = 1-np.sum(residual**2)/np.sum((y-y.mean())**2)
            coefficient = math.exp(intercept)
            prediction = coefficient*(TARGET/REFERENCE)**slope
            results.append(dict(metric=metric, subset=subset, n=len(selected), reference_tokens=REFERENCE,
                                log_base='e', intercept=intercept, slope=slope, coefficient=coefficient,
                                r_squared=r2, target_tokens=TARGET, predicted_optimal_learning_rate=prediction,
                                source_tokens=';'.join(str(r['tokens']) for r in selected)))
            for start, end, style in ((selected[0]['tokens'], budgets[-1], '-'),
                                      (budgets[-1], TARGET, '--')):
                d = np.geomspace(start, end, 200)
                ax.plot(d/1e9, coefficient*(d/REFERENCE)**slope, color=color, linestyle=style)
            ax.plot(TARGET/1e9, prediction, marker=marker, markersize=6, markerfacecolor='white',
                    markeredgecolor=color, linestyle='none', zorder=4)
            fig.text(ax.get_position().x0, .355-index*.095,
                     label+'\n'+rf'$b={slope:.4f},\quad R^2={r2:.4f}$' '\n'
                     rf'$\eta_{{\mathrm{{opt}}}}={coefficient:.6f}(D/D_0)^{{{slope:.4f}}}$' '\n'
                     rf'$\hat{{\eta}}_{{\mathrm{{opt}}}}(4.9152\mathrm{{B}})={prediction:.6f}$',
                     color=color, fontsize=8, va='top', linespacing=1.4)
        if target_runs:
            # Small filled points preserve the larger open prediction markers
            # at the two tested rates rounded from the validation predictions.
            for i, run in enumerate(target_runs):
                ax.plot(run['tokens']/1e9, run['learning_rate'], marker=run['marker'],
                        markersize=4, color=run['color'], linestyle='none', zorder=5)
                ax.annotate(run['label'], (run['tokens']/1e9, run['learning_rate']),
                            xytext=(-9, 4), textcoords='offset points', ha='right',
                            color=run['color'], fontsize=7)
            bar_ax = fig.add_axes([ax.get_position().x0, -.10, ax.get_position().width, .20])
            # User-specified seed-variation estimate, not estimated from these single-seed runs.
            seed_variation = .002
            bars = bar_ax.bar([r['label'] for r in target_runs],
                             [r[metric] for r in target_runs],
                             color=[r['color'] for r in target_runs], width=.65,
                             yerr=seed_variation, capsize=3,
                             error_kw={'ecolor': CHARCOAL, 'elinewidth': 1, 'capthick': 1})
            bar_ax.bar_label(bars, labels=[f"{r[metric]:.6f}" for r in target_runs],
                             padding=3, fontsize=6.5)
            losses = [r[metric] for r in target_runs]
            padding = max((max(losses) - min(losses)) * .20, 1e-6)
            bar_ax.set_ylim(min(losses) - seed_variation - padding,
                            max(losses) + seed_variation + padding)
            bar_ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
            bar_ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'))
            bar_ax.set_ylabel('Minimum logged loss')
            bar_ax.set_xlabel('Run at 4.9152B tokens')
            bar_ax.set_title(f'({"c" if col == 0 else "d"}) {"Validation" if col == 0 else "Training"} loss',
                             loc='left', fontweight='bold')
            bar_ax.grid(axis='y', color='#E5E5E5', linewidth=.5)
            bar_ax.set_axisbelow(True)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ticks = budgets+[TARGET]
        ax.set_xticks(np.array(ticks)/1e9, [f'{v/1e9:g}' for v in ticks], rotation=40)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1,2,3,4,5,6)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.4f'))
        ax.set_xlabel(r'Token budget, $D$ (billions; log scale)')
        ax.set_ylabel(r'Learning rate, $\eta$ (log scale)' if target_runs else
                      r'Optimal learning rate, $\eta_{\mathrm{opt}}$ (log scale)')
        ax.set_title(f'({"a" if col == 0 else "b"}) {"Validation" if col == 0 else "Training"} loss',
                     loc='left', fontweight='bold')
        ax.grid(axis='y', color='#E5E5E5', linewidth=.5)
        ax.set_axisbelow(True)
        ax.margins(x=.12, y=.15)
        fig.text(ax.get_position().x0, .395, r'$D_0=153.6$M tokens; fits in natural-log coordinates',
                 fontsize=8, va='top')
    handles = [Line2D([], [], color=color, marker='*', markerfacecolor='white', linestyle='none',
                      label=f'{budget/1e9:g}B') for budget,color in zip(budgets,colors)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.90), ncol=6, fontsize=8)
    fit_handles = [Line2D([], [], color=color, marker=marker, markerfacecolor='white', label=label)
                   for _,label,color,marker in specifications]
    fit_handles.append(Line2D([], [], color=CHARCOAL, linestyle='--', label='Extrapolation'))
    if target_runs:
        run_handles = [Line2D([], [], color=r['color'], marker=r['marker'], linestyle='none',
                              label=f"{r['label']}: $\\eta={r['learning_rate']:g}$") for r in target_runs]
        fig.legend(handles=run_handles, loc='lower center', bbox_to_anchor=(.5, .135),
                   ncol=5, fontsize=8, columnspacing=1.0, handletextpad=.35)
        fig.text(.10, -.18,
                 'Best validation: C ($\\eta=0.003$); best training: A ($\\eta=0.0015$).\n'
                 'Error bars: $\\pm0.002$ estimated data-seed variation (specified, not measured here).\n'
                 'These indicate a comparison scale, not confidence intervals or a significance test.',
                 fontsize=8, va='top', linespacing=1.4)
    fig.legend(handles=fit_handles, loc='lower center', bbox_to_anchor=(.5,.835),
               ncol=len(fit_handles), fontsize=8)
    # Preserve the P1(b) inputs, including the out-of-sweep training optimum.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records_to_save = [('source_optima.csv', rows), ('optimal_learning_rate_fits.csv', results)]
    if target_runs:
        records_to_save.append(('target_runs.csv', target_runs))
    for filename, records in records_to_save:
        with (DATA_DIR/filename).open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    for ext in ('png', 'pdf'):
        suffix = '_with_runs' if target_runs else ''
        path = plot_path(1, f'p1c_optimal_learning_rate{suffix}.{ext}')
        fig.savefig(path, bbox_inches='tight', pad_inches=.12)
        print(path)
    plt.close(fig)
    for r in results:
        print(r['metric'], r['subset'], r['predicted_optimal_learning_rate'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-runs-manifest', type=Path,
                        help='Slurm configs.json containing the five target runs; saves a separate figure')
    main(parser.parse_args().target_runs_manifest)
