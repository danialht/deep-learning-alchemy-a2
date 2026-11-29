"""Plot minimum logged Hyperball losses versus peak learning rate for P1(d).

Run: python -m experiments.a2.plot_p1d [--offline]
Raw W&B histories are cached so subsequent plots need no download.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FormatStrFormatter

from experiments.a2.plot_p1a import fetch_run, summarize
from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style
from experiments.a2.provided_sweeps import load

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data' / 'p1d'


def main(offline=False, target_runs_manifest=None):
    target_runs = []
    if target_runs_manifest:
        manifest = Path(target_runs_manifest)
        jobs = json.loads(manifest.read_text())['jobs']
        for job in sorted(jobs, key=lambda j: j['config']['learning_rate']):
            config = job['config']
            tokens = config['num_train_sequences'] * config['train_dataset']['context_length']
            if tokens != 1_228_800_000 or config['optimizer_name'] != 'adamh':
                raise ValueError('Expected Hyperball target runs at 1.2288B tokens')
            target_runs.append(dict(learning_rate=config['learning_rate'], tokens=tokens,
                                    source_manifest=str(manifest.resolve()), job_index=job['job_index']))
        for run, label, marker, color in zip(target_runs, 'ABCDEF', ('o', '^', 'D', 'v', 'P', 'X'),
                                            ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#333333')):
            run.update(label=label, marker=marker, color=color)
    sources = load('P1d')
    if len(sources) != 24 or any(s['optimizer'] != 'adamh' for s in sources):
        raise ValueError('Expected 24 designated Hyperball runs')

    def fetch(source):
        metadata, history = fetch_run(source, offline=offline, data_dir=DATA_DIR)
        result = summarize(source, metadata, history, data_dir=DATA_DIR)
        print(f"{source['run_id']}: {source['tokens']/1e6:g}M, LR={source['learning_rate']:g}", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, sources))
    with (DATA_DIR / 'run_minima.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    apply_style()
    fits = []
    scaling_fits = []
    budgets = sorted({r['tokens'] for r in rows})
    colors = [matplotlib.colormaps['viridis'](v) for v in (.15, .45, .75)]
    markers = ('o', 's', '^')
    lrs = sorted({r['learning_rate'] for r in rows})
    for row_index in range(2):
        fig, panels = plt.subplots(2, 2, figsize=(7, 10))
        axes, optimal_axes = panels
        for col in range(2):
            axes[col].set_position([.10+col*.51, .69, .37, .23])
            optimal_axes[col].set_position([.10+col*.51, .12, .37, .23])
        for col, metric in enumerate(('val_loss', 'train_loss')):
            ax = axes[col]
            for i, (budget, color, marker) in enumerate(zip(budgets, colors, markers)):
                points = sorted((r for r in rows if r['tokens'] == budget), key=lambda r: r['learning_rate'])
                key = f'min_{metric}'
                ax.plot([r['learning_rate'] for r in points], [r[key] for r in points],
                        color=color, marker=marker, linestyle='none', markersize=4.5)
                selected = points if row_index == 0 else points[-4:]
                fit_color = tuple(.6*v + .4 for v in color[:3])
                x = np.array([r['learning_rate']/.003 for r in selected])
                x = np.log(x)
                y = np.log([r[key] for r in selected])
                a, b, c = np.polyfit(x, y, 2)
                r2 = 1 - np.sum((y - np.polyval([a, b, c], x))**2) / np.sum((y-y.mean())**2)
                fit_x = np.linspace(x.min(), x.max(), 300)
                fit_lr = .003 * np.exp(fit_x)
                ax.plot(fit_lr, np.exp(np.polyval([a, b, c], fit_x)),
                        color=fit_color, linestyle='-', linewidth=1.5, zorder=1)
                if a <= 0:
                    raise ValueError('Expected a convex quadratic with a finite minimum')
                optimum_x = -b / (2*a)
                optimum_lr = .003 * np.exp(optimum_x)
                optimum_loss = np.exp(np.polyval([a, b, c], optimum_x))
                ax.plot(optimum_lr, optimum_loss, marker='*', markersize=10,
                        markerfacecolor='white', markeredgecolor=fit_color,
                        markeredgewidth=1.2, linestyle='none', zorder=4)
                optimal_axes[col].plot(budget/1e6, optimum_lr, marker='*', markersize=10,
                                       markerfacecolor='white', markeredgecolor=fit_color,
                                       markeredgewidth=1.2, linestyle='none')
                fits.append(dict(metric=metric, tokens=budget, n=len(selected), subset='all_eight' if row_index == 0 else 'largest_four',
                                 source_learning_rates=';'.join(str(r['learning_rate']) for r in selected),
                                 x_transform='ln(eta/0.003)',
                                 y_transform='ln(loss)', a=a, b=b, c=c, r_squared=r2,
                                 optimal_learning_rate=optimum_lr, fitted_minimum_loss=optimum_loss))
                fig.text(ax.get_position().x0, .585-i*.055,
                         f'{budget/1e6:g}M: ' + rf'$y={a:.4f}x^2{b:+.4f}x{c:+.4f}$' + '\n'
                         + rf'$dy/dx={2*a:.4f}x{b:+.4f},\quad R^2={r2:.4f}$' + '\n'
                         + rf'$\eta_{{\mathrm{{opt}}}}={optimum_lr:.5f},\quad \hat L_{{\min}}={optimum_loss:.4f}$',
                         color=color, fontsize=8, va='top', linespacing=1.4)
            transform = r'$x=\ln(\eta/0.003)$'
            fig.text(ax.get_position().x0, .62,
                     r'$y=\ln L$; ' + transform, fontsize=8, va='top')
            ax.tick_params(axis='x', labelbottom=True)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xticks(lrs, [f'{lr:g}' for lr in lrs], rotation=55)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=range(1, 10)))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlabel(r'Learning rate, $\eta$' + ' (log scale)')
            ax.set_ylabel('Minimum logged loss (log scale)')
            ax.set_title(f"({chr(ord('a') + col)}) {'Validation' if col == 0 else 'Training'} loss",
                         loc='left', fontweight='bold')
            ax.grid(axis='y', color='#E5E5E5', linewidth=.5)
            ax.set_axisbelow(True)
            ax.margins(x=.08, y=.12)
            opt_ax = optimal_axes[col]
            subset = 'all_eight' if row_index == 0 else 'largest_four'
            optima = sorted((r for r in fits if r['metric'] == metric and r['subset'] == subset),
                            key=lambda r: r['tokens'])
            reference_tokens = budgets[0]
            log_d = np.log([r['tokens']/reference_tokens for r in optima])
            log_eta = np.log([r['optimal_learning_rate'] for r in optima])
            slope, intercept = np.polyfit(log_d, log_eta, 1)
            r2 = 1 - np.sum((log_eta-(intercept+slope*log_d))**2) / np.sum((log_eta-log_eta.mean())**2)
            coefficient = np.exp(intercept)
            d = np.geomspace(budgets[0], budgets[-1], 200)
            opt_ax.plot(d/1e6, coefficient*(d/reference_tokens)**slope,
                        color='#333333', linewidth=1.5, zorder=1)
            target_tokens = 1_228_800_000
            prediction = coefficient*(target_tokens/reference_tokens)**slope
            extrapolated_d = np.geomspace(budgets[-1], target_tokens, 100)
            opt_ax.plot(extrapolated_d/1e6, coefficient*(extrapolated_d/reference_tokens)**slope,
                        color='#333333', linewidth=1.5, linestyle='--', zorder=1)
            opt_ax.plot(target_tokens/1e6, prediction, marker='o', markersize=6,
                        markerfacecolor='white', markeredgecolor='#333333', linestyle='none')
            for run in target_runs:
                opt_ax.plot(run['tokens']/1e6, run['learning_rate'], marker=run['marker'],
                            markersize=4, color=run['color'], linestyle='none', zorder=4)
                opt_ax.annotate(run['label'], (run['tokens']/1e6, run['learning_rate']),
                                xytext=(7, 0), textcoords='offset points', color=run['color'],
                                fontsize=7, va='center')
            scaling_fits.append(dict(metric=metric, subset=subset, n=len(optima),
                                     reference_tokens=reference_tokens, log_base='e',
                                     slope=slope, intercept=intercept, coefficient=coefficient,
                                     r_squared=r2, target_tokens=target_tokens,
                                     predicted_optimal_learning_rate=prediction))
            fig.text(opt_ax.get_position().x0, .04,
                     rf'$\eta_{{\mathrm{{opt}}}}={coefficient:.5f}(D/D_0)^{{{slope:.4f}}}$' + '\n'
                     + rf'$b={slope:.4f},\quad R^2={r2:.4f}$' + '\n'
                     + rf'$\hat\eta_{{\mathrm{{opt}}}}(1.2288\mathrm{{B}})={prediction:.6f}$' + '\n'
                     + r'$D_0=153.6$M; slope in natural-log coordinates',
                     fontsize=8, va='top', color='#333333', linespacing=1.4)
            opt_ax.set_xscale('log')
            opt_ax.set_yscale('log')
            opt_ax.set_xticks([b/1e6 for b in budgets+[target_tokens]],
                             [f'{b/1e6:g}' for b in budgets+[target_tokens]])
            opt_ax.xaxis.set_minor_locator(NullLocator())
            opt_ax.set_yticks([.006, .008, .010, .012, .014, .016, .018, .020])
            opt_ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            opt_ax.yaxis.set_minor_locator(NullLocator())
            opt_ax.set_ylim((.0054, .034) if target_runs else (.006, .021))
            if target_runs:
                opt_ax.set_yticks([.006, .008, .010, .015, .020, .030])
            opt_ax.margins(x=.15)
            opt_ax.set_xlabel(r'Token budget, $D$ (millions; log scale)')
            opt_ax.set_ylabel(r'Optimal learning rate, $\eta_{\mathrm{opt}}$ (log scale)')
            if target_runs:
                opt_ax.set_ylabel(r'Learning rate, $\eta$ (log scale)')
            opt_ax.set_title(f"({chr(ord('c')+col)}) {'Validation' if col == 0 else 'Training'} optimum",
                             loc='left', fontweight='bold')
            opt_ax.grid(axis='y', color='#E5E5E5', linewidth=.5)
            opt_ax.set_axisbelow(True)
        handles = [Line2D([], [], color=c, marker=m, linestyle='none', label=f'{b/1e6:g}M tokens')
                   for b, c, m in zip(budgets, colors, markers)]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .945),
                   ncol=3, fontsize=8,
                   title='Fit: all eight LRs' if row_index == 0 else 'Fit: four largest LRs (0.006, 0.01, 0.015, 0.03)',
                   title_fontsize=8)
        optimum_handles = [Line2D([], [], marker='*', markersize=10, markerfacecolor='white',
                                  markeredgecolor=tuple(.6*v+.4 for v in c[:3]),
                                  linestyle='none', label=f'{b/1e6:g}M tokens')
                           for b, c in zip(budgets, colors)]
        fig.legend(handles=optimum_handles, loc='lower center', bbox_to_anchor=(.5, .375),
                   ncol=3, fontsize=8)
        if target_runs:
            run_handles = [Line2D([], [], color=r['color'], marker=r['marker'], linestyle='none',
                                  label=f"{r['label']}: $\\eta={r['learning_rate']:g}$") for r in target_runs]
            fig.legend(handles=run_handles, loc='upper center', bbox_to_anchor=(.5, -.045),
                       ncol=3, fontsize=8, title='Submitted learning rates at 1.2288B tokens', title_fontsize=8)
            fig.text(.10, -.13, 'Target jobs failed at W&B initialization; A–F are settings, not measured optima.\n'
                     'No completed target losses are available; all fits use only the earlier budgets.',
                     fontsize=8, va='top', linespacing=1.4)
        fig.text(.10, -.19 if target_runs else -.055, 'Hyperball (AdamH), 34.6M parameters; linear schedule, zero weight decay.\n'
                 'Stars: fitted minima; dashed lines and open circles: extrapolations to 1.2288B tokens.',
                 fontsize=8, va='top', linespacing=1.4)
        suffix = '' if row_index == 0 else '_last_four'
        if target_runs:
            suffix += '_with_runs'
        for ext in ('png', 'pdf'):
            path = plot_path(1, f'p1d_hyperball_loss_vs_learning_rate{suffix}.{ext}')
            fig.savefig(path, bbox_inches='tight', pad_inches=.12)
            print(path)
        plt.close(fig)
    if target_runs:
        with (DATA_DIR / 'target_run_settings.csv').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(target_runs[0]))
            writer.writeheader()
            writer.writerows(target_runs)
    with (DATA_DIR / 'quadratic_fits.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(fits[0]))
        writer.writeheader()
        writer.writerows(fits)
    with (DATA_DIR / 'optimal_learning_rate_fits.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(scaling_fits[0]))
        writer.writeheader()
        writer.writerows(scaling_fits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--target-runs-manifest', type=Path)
    args = parser.parse_args()
    main(args.offline, args.target_runs_manifest)
