"""P3.1(a): measured SGD LR sweeps with Monte Carlo standard errors."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FuncFormatter
import numpy as np

from experiments.a2.plot_style import apply_style
from experiments.a2.plot_paths import plot_path

EXTENSION_DATA = Path(__file__).resolve().parent/'data/p3a/p31-sgd-cpu-n5pqhwvt'
DEFAULT_DATA = Path(__file__).resolve().parent/'data/p3a/p31-sgd-cpu-2aqee24g'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--extra-data-dir', type=Path, nargs='*', default=[EXTENSION_DATA, DEFAULT_DATA.parent/'p31-sgd-cpu-qajuexf8'])
    args = parser.parse_args()
    rows = []
    for data_dir in [args.data_dir, *args.extra_data_dir]:
        manifest = json.loads((data_dir/'manifest.json').read_text())
        for i, config in enumerate(manifest['configs']):
            report = json.loads((data_dir/f'task_{i:02d}.json').read_text())
            if config['learning_rate'] >= .2:
                # Outside the exact SGD stability interval for H=diag(1,10).
                # Keep the measured outcome in the exported data without forcing
                # useful losses onto an axis spanning hundreds of decades.
                rows.append(dict(batch=config['batch_size'], lr=config['learning_rate'],
                                 mean_final_loss=report['mean_final_loss'],
                                 standard_error=report['final_loss_standard_error'], samples=512,
                                 seed=report['seed'], source=str(data_dir/f'task_{i:02d}.json')))
                continue
            with np.load(data_dir/f'task_{i:02d}.npz') as raw:
                losses = raw['final_losses']
                assert losses.shape == (512,) and np.isfinite(losses).all()
                mean = float(losses.mean())
                se = float(losses.std(ddof=1)/np.sqrt(len(losses)))
            assert config['optimizer'] == 'sgd' and config['momentum'] == 0
            assert config['total_examples'] == 8192 and config['model'] == '2d'
            assert config['sigma'] == 1. and report['seed'] == config['seed']
            assert np.isclose(mean, report['mean_final_loss'])
            rows.append(dict(batch=config['batch_size'], lr=config['learning_rate'],
                             mean_final_loss=mean, standard_error=se, samples=len(losses),
                             seed=report['seed'], source=str(data_dir/f'task_{i:02d}.npz')))
    assert len({(r['batch'], r['lr']) for r in rows}) == len(rows)
    batches = sorted({r['batch'] for r in rows})
    apply_style()
    color_positions = dict(zip((1,2,4,8,16,32,64,128,256,512),
                              [*np.linspace(.12, .88, 7), .92, .96, 1.]))
    colors = plt.get_cmap('viridis')([color_positions[b] for b in batches])
    markers = ('o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', 'h')
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.5),
                             gridspec_kw={'width_ratios': [1.25, 1, 1]})
    fig.subplots_adjust(left=.065, right=.985, bottom=.30, top=.76, wspace=.40)
    handles, best_rows = [], []
    for batch, color, marker in zip(batches, colors, markers):
        group = sorted((r for r in rows if r['batch'] == batch and r['lr'] < .2), key=lambda r:r['lr'])
        axes[0].errorbar([r['lr'] for r in group], [r['mean_final_loss'] for r in group],
                         yerr=[r['standard_error'] for r in group], color=color,
                         marker=marker, markersize=3.5, linewidth=.9,
                         elinewidth=.8, capsize=2, capthick=.8)
        best = min(group, key=lambda r:r['mean_final_loss'])
        best_rows.append(best)
        axes[1].errorbar(batch, best['mean_final_loss'], yerr=best['standard_error'],
                         fmt=marker, color=color, markersize=5, capsize=3, elinewidth=1)
        axes[2].scatter(batch, best['lr'], color=color, marker=marker, s=28, zorder=3)
        handles.append(Line2D([], [], color=color, marker=marker, linestyle='none',
                              markersize=4, label=f'$B={batch}$'))
    axes[0].set(xscale='log', yscale='log', xlabel=r'Learning rate $\eta$ (log scale)',
                ylabel='Mean final loss (log scale)')
    axes[0].axvspan(.2, 1.2, color='#D55E00', alpha=.08)
    axes[0].set_xlim(.00007, 1.2)
    axes[0].text(.55, .97, r'$\eta=0.3,1$: unstable' '\n' 'all batch sizes',
                 transform=axes[0].get_xaxis_transform(), ha='center', va='top',
                 color='#D55E00', fontsize=7)
    axes[0].set_title('(a) SGD learning-rate sweep', loc='left', fontweight='bold')
    axes[1].set(xscale='log', xlabel=r'Batch size $B$ (log scale)', ylabel='Best measured mean final loss')
    axes[1].set_title('(b) Best of nine tested LRs', loc='left', fontweight='bold')
    axes[1].set_xticks(batches, [str(b) for b in batches])
    axes[1].set_xlim(.7, 600)
    lo = min(r['mean_final_loss']-r['standard_error'] for r in best_rows)
    hi = max(r['mean_final_loss']+r['standard_error'] for r in best_rows)
    axes[1].set_yscale('log')
    axes[1].set_ylim(lo/1.3, hi*1.3)
    axes[1].yaxis.set_minor_locator(NullLocator())
    axes[1].set_ylabel('Best measured loss (log scale)')
    axes[2].set(xscale='log', yscale='log', xlabel=r'Batch size $B$ (log scale)',
                ylabel=r'Best tested LR $\eta$ (log scale)')
    axes[2].set_title('(c) Best learning rate', loc='left', fontweight='bold')
    display_batches = sorted(set(batches) | {128, 256, 512})
    axes[2].set_xticks(display_batches, [str(b) for b in display_batches])
    axes[2].set_yticks([.001, .003, .01, .03, .1, .3],
                     ['0.001', '0.003', '0.01', '0.03', '0.1', '0.3'])
    axes[2].yaxis.set_minor_locator(NullLocator())
    axes[2].set_xlim(.7, 600)
    fit_rows = [r for r in best_rows if r['batch'] <= 64]
    assert [r['batch'] for r in fit_rows] == [1, 2, 4, 8, 16, 32, 64]
    log_batch = np.log([r['batch'] for r in fit_rows])
    log_lr = np.log([r['lr'] for r in fit_rows])
    slope, intercept = np.polyfit(log_batch, log_lr, 1)
    fitted = intercept + slope * log_batch
    r2 = 1. - np.sum((log_lr-fitted)**2)/np.sum((log_lr-log_lr.mean())**2)
    coefficient = float(np.exp(intercept))
    curve_batch = np.geomspace(1, 64, 200)
    axes[2].plot(curve_batch, coefficient*curve_batch**slope, color='#333333',
                 linewidth=1.5, zorder=2)
    extrapolated_batch = np.geomspace(64, 512, 200)
    axes[2].plot(extrapolated_batch, coefficient*extrapolated_batch**slope,
                 color='#333333', linewidth=1.5, linestyle='--', zorder=2)
    axes[2].set_ylim(.0007, coefficient*512**slope*1.3)
    fit_report = dict(n_points=len(fit_rows), coordinate_x='ln(B)', coordinate_y='ln(eta)',
                      slope=float(slope), intercept=float(intercept), coefficient=coefficient,
                      r_squared=float(r2), source='best tested LR among nine values per batch; unstable rates cannot minimize loss',
                      batch_sizes=[r['batch'] for r in fit_rows],
                      learning_rates=[r['lr'] for r in fit_rows])
    (args.data_dir/'best_lr_power_law.json').write_text(json.dumps(fit_report, indent=2)+'\n')
    print(json.dumps(fit_report, indent=2))
    for ax in axes[1:]:
        ax.tick_params(axis='x', labelsize=7)
    for ax in axes:
        ax.grid(which='major', alpha=.15, linewidth=.5)
        ax.xaxis.set_minor_locator(NullLocator())
    axes[0].yaxis.set_minor_locator(NullLocator())
    fig.suptitle('P3.1(a): SGD on the noisy quadratic model', y=.98, fontsize=12, fontweight='bold')
    fig.text(.5, .91, r'$H=\mathrm{diag}(1,10)$; $N=8192$ examples; $N/B$ updates; 512 trajectories per setting.',
             ha='center', fontsize=8.5)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .88), ncol=10,
               columnspacing=1.1, handletextpad=.3)
    fig.text(.065, .20,
             'Loss bars: ±1 standard error across 512 independent trajectories.\n'
             '(a) Lines connect tested LRs; (c) points identify the selected LR.\n'
             'Loss errors exclude LR-selection uncertainty. Optima are grid-limited.\nSGD at $\eta=0.3,1$ is unstable; loss magnitudes omitted from (a).',
             fontsize=8, va='top', linespacing=1.3)
    fig.text(axes[2].get_position().x0, .20,
             rf'$\ln\eta={intercept:.4f}+{slope:.4f}\,\ln B$' '\n'
             rf'$\eta={coefficient:.3g}\,B^{{{slope:.4f}}}$; slope $={slope:.4f}$' '\n'
             rf'$R^2={r2:.4f}$; fit uses natural logs.' '\n'
             'Fit: $B\leq64$; dashed: held-out extrapolation.',
             fontsize=8, va='top', linespacing=1.3, color='#333333')
    for suffix in ('png', 'pdf'):
        path = plot_path(3, f'p31a_sgd_lr_sweep.{suffix}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(path)
    for name, values in (('sweep_summary.csv', rows), ('best_tested_lrs.csv', best_rows)):
        with (args.data_dir/name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    plt.close(fig)


if __name__ == '__main__':
    main()
