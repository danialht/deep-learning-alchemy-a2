"""Fetch the nine P1(a) histories and plot minimum logged losses vs peak LR.

Run: python -m experiments.a2.plot_p1a
Replot cached data only: python -m experiments.a2.plot_p1a --offline
Uses the public GraphQL pagination used by wandb==0.17.3's scan_history(); no
credentials, W&B SDK, console-log parsing, or training job is needed.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style
from experiments.a2.provided_sweeps import load

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data' / 'p1a'
API_URL = 'https://api.wandb.ai/graphql'
RUN_QUERY = '''query($run:String!){
  project(name:"public-alchemy",entityName:"hashimoto-group"){
    run(name:$run){name displayName state config summaryMetrics historyKeys}
  }
}'''
HISTORY_QUERY = '''query($run:String!, $minStep:Int64!, $maxStep:Int64!, $pageSize:Int!){
  project(name:"public-alchemy",entityName:"hashimoto-group"){
    run(name:$run){history(minStep:$minStep,maxStep:$maxStep,samples:$pageSize)}
  }
}'''


def query(document, variables):
    request = urllib.request.Request(API_URL,
        data=json.dumps({'query': document, 'variables': variables}).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = json.load(response)
    if payload.get('errors'):
        raise RuntimeError(payload['errors'])
    project = payload['data'].get('project')
    if not project or not project.get('run'):
        raise RuntimeError(f'Public run not found: {variables["run"]}')
    return project['run']


def fetch_run(source, *, refresh=False, offline=False, data_dir=DATA_DIR):
    directory = data_dir / source['run_id']
    history_path, metadata_path = directory/'history.jsonl', directory/'metadata.json'
    if history_path.exists() and metadata_path.exists() and not refresh:
        return json.loads(metadata_path.read_text()), [json.loads(s) for s in history_path.read_text().splitlines()]
    if offline:
        raise FileNotFoundError(f'No complete cached history at {directory}')
    metadata = query(RUN_QUERY, {'run': source['run_id']})
    if metadata['state'] != 'finished':
        raise ValueError(f'Run {source["run_id"]} is not finished')
    metadata['config'] = {k: v['value'] for k, v in json.loads(metadata['config']).items()}
    metadata['summaryMetrics'] = json.loads(metadata['summaryMetrics'])
    metadata['fetched_at_utc'] = datetime.now(timezone.utc).isoformat()
    metadata['source_url'] = source['run_url']
    metadata['history_fetch_method'] = 'scan_history-compatible bounded step pagination'
    last_step = metadata['historyKeys']['lastStep']
    records = []
    page_size = 1000
    # At most page_size possible integer _step values in each page: no downsampling.
    for start in range(0, last_step + 1, page_size):
        stop = min(start + page_size, last_step + 1)
        page = query(HISTORY_QUERY, dict(run=source['run_id'], minStep=start,
                                        maxStep=stop, pageSize=page_size))
        rows = [json.loads(s) for s in page['history']]
        if any(not start <= r['_step'] < stop for r in rows):
            raise ValueError('History page returned a record outside its step interval')
        records.extend(rows)
    steps = [r['_step'] for r in records]
    if len(set(steps)) != len(steps) or not steps or max(steps) != last_step:
        raise ValueError('Duplicate or incomplete history scan')
    metadata['history_records'] = len(records)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = history_path.with_suffix('.jsonl.tmp')
    with temporary.open('w') as output:
        for row in records:
            output.write(json.dumps(row) + '\n')
    temporary.replace(history_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata, records


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summarize(source, metadata, records, *, data_dir=DATA_DIR):
    config = metadata['config']
    for key in ('learning_rate', 'weight_decay', 'batch_size', 'lr_schedule'):
        if config[key] != source[key]:
            raise ValueError(f'Live config mismatch for {source["run_id"]}: {key}')
    if config['train_tokens'] != source['tokens'] or config['optimizer_name'] != source['optimizer']:
        raise ValueError('Live run does not match the designated source configuration')
    training_steps = [r.get('optimizer_step') for r in records if finite_number(r.get('train_loss'))]
    if training_steps != list(range(config['total_steps'])):
        raise ValueError('Training history must contain exactly one loss for every optimizer update')
    result = {k: source[k] for k in ('run_id', 'tokens', 'learning_rate', 'weight_decay', 'run_url')}
    result['parameter_count'] = config['parameter_count']
    for metric in ('val_loss', 'train_loss'):
        rows = [r for r in records if finite_number(r.get(metric))]
        if not rows:
            raise ValueError(f'No finite {metric} records in {source["run_id"]}')
        minimum = min(rows, key=lambda r: r[metric])
        result.update({f'min_{metric}': minimum[metric],
                       f'min_{metric}_optimizer_step': minimum.get('optimizer_step'),
                       f'min_{metric}_wandb_step': minimum['_step'],
                       f'{metric}_points': len(rows),
                       f'last_logged_{metric}': rows[-1][metric]})
        # Retain each metric's actual logging cadence without aligning or filling gaps.
        path = data_dir/source['run_id']/f'{metric}.csv'
        with path.open('w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=['_step', 'optimizer_step', metric])
            writer.writeheader()
            writer.writerows({key: row.get(key) for key in writer.fieldnames} for row in rows)
    if not math.isclose(result['last_logged_val_loss'], source['final_val_loss'], abs_tol=1e-6):
        raise ValueError('Last logged validation loss disagrees with the bundled source measurement')
    return result


def plot(rows):
    apply_style()
    height = 15.35
    fig, axes = plt.subplots(2, 2, figsize=(7, height), sharey='col')
    budgets = sorted({row['tokens'] for row in rows})
    learning_rates = sorted({row['learning_rate'] for row in rows})
    sizes = sorted({row['parameter_count'] for row in rows})
    budget_colors = [matplotlib.colormaps['viridis'](v) for v in (.15, .45, .75)]
    markers = ('o', 's', '^')
    from experiments.a2.plot_style import COLORS
    fits = []
    lr_fits = []
    reference_lr = .003
    optimal_fits = []
    optimal_predictions = []
    optimal_axes = np.array([[fig.add_subplot(5, 2, 2*r+c+1) for c in range(2)] for r in (1,)])

    for column, metric in enumerate(('val_loss', 'train_loss')):
        key = f'min_{metric}'
        top, bottom = axes[:, column]
        for row_index, ax in enumerate((top,)):
            for budget, color, marker in zip(budgets, budget_colors, markers):
                points = sorted((r for r in rows if r['tokens'] == budget), key=lambda r: r['learning_rate'])
                ax.plot([r['learning_rate'] for r in points], [r[key] for r in points],
                        linestyle='none', marker=marker, color=color, label=f'{budget/1e6:g}M tokens')
                x = np.array([r['learning_rate']/reference_lr for r in points])
                x = np.log(x)
                y = np.log([r[key] for r in points])
                a, b, c = np.polyfit(x, y, 2)
                r_squared = 1-np.sum((y-np.polyval([a, b, c], x))**2)/np.sum((y-y.mean())**2)
                if a <= 0:
                    raise ValueError('Quadratic has no finite minimum')
                optimal_x = -b/(2*a)
                optimal_lr = reference_lr*math.exp(optimal_x)
                optimal_loss = math.exp(np.polyval([a, b, c], optimal_x))
                if optimal_lr <= 0:
                    raise ValueError('Quadratic minimum has a nonpositive learning rate')
                ax.plot(optimal_lr, optimal_loss, marker='*', markersize=10,
                        markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.2,
                        linestyle='none', zorder=4)
                optimal_axes[row_index, column].plot(budget/1e6, optimal_lr,
                        marker='*', markersize=10, markerfacecolor='white', markeredgecolor=color,
                        markeredgewidth=1.2, linestyle='none', label=f'{budget/1e6:g}M tokens')
                lr_fits.append(dict(metric=metric, tokens=budget, axis_scale='log', loss_scale='log', fit_row=row_index, log_base='e',
                                    reference_lr=reference_lr, quadratic=a, linear=b, intercept=c,
                                    r_squared=r_squared, n=len(points), optimal_learning_rate=optimal_lr,
                                    optimal_loss=optimal_loss, minimum_within_sweep=learning_rates[0] <= optimal_lr <= learning_rates[-1]))
            ax.set_xscale('log')
            ax.set_xlabel(r'Peak learning rate, $\eta_{\mathrm{peak}}$ (log scale)')
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xticks(learning_rates, [f'{lr:g}' for lr in learning_rates])
            panel = chr(ord('a') + 4*row_index + column)
            ax.set_title(f'({panel}) Loss versus learning rate', loc='left', fontweight='bold')

        # Keep LR fixed when comparing token budgets. P1(a) has only one model size.
        if len(sizes) != 1:
            raise ValueError('This P1(a) figure expects one fixed model size')
        for lr, color, marker in zip(learning_rates, COLORS, markers):
            points = sorted((r for r in rows if r['learning_rate'] == lr), key=lambda r: r['tokens'])
            bottom.plot([r['tokens']/1e6 for r in points], [r[key] for r in points],
                        linestyle='none', marker=marker, color=color,
                        label=rf'$\eta_{{\mathrm{{peak}}}}={lr:g}$')
            # Ordinary least squares in natural-log token budget; no fit line is drawn.
            x = [math.log(r['tokens']/budgets[0]) for r in points]
            y = [math.log(r[key]) for r in points]
            x_mean, y_mean = sum(x)/len(x), sum(y)/len(y)
            slope = sum((xi-x_mean)*(yi-y_mean) for xi, yi in zip(x, y)) / sum(
                (xi-x_mean)**2 for xi in x)
            intercept = y_mean-slope*x_mean
            r_squared = 1-sum((yi-intercept-slope*xi)**2 for xi, yi in zip(x, y))/sum(
                (yi-y_mean)**2 for yi in y)
            fits.append(dict(metric=metric, learning_rate=lr, reference_tokens=budgets[0],
                             log_base='e', loss_scale='log', intercept=intercept, slope=slope,
                             r_squared=r_squared, n=len(points)))
        bottom.set_xlabel(r'Token budget, $D$ (millions; log scale)')
        bottom.set_xscale('log')
        bottom.set_xticks([b/1e6 for b in budgets], [f'{b/1e6:g}' for b in budgets])
        bottom.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        bottom.set_title(f'({"e" if column == 0 else "f"}) Loss versus tokens',
                         loc='left', fontweight='bold')
        bottom.text(.04, .07, rf'Fixed $N={sizes[0]/1e6:.4f}$M',
                    transform=bottom.transAxes, fontsize=8)

        for ax in axes[:, column]:
            ax.set_yscale('log')
            ax.set_ylabel('Minimum logged loss (nats; log scale)')
            ticks = np.arange(2.7 if column else 2.9, 3.31, .1)
            ax.set_yticks(ticks, [f'{v:.1f}' for v in ticks])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.margins(x=.12, y=.15)
            ax.grid(axis='y', color='#E5E5E5', linewidth=.5)
            ax.set_axisbelow(True)
            ax.tick_params(labelleft=True)

    fig.text(.30, .99, 'Validation loss', ha='center', va='top', fontsize=12, fontweight='bold')
    fig.text(.79, .99, 'Training loss', ha='center', va='top', fontsize=12, fontweight='bold')
    # Reserve identical physical space for every row's legend, axes, and fit report.
    for row_index, row_axes in enumerate(axes):
        top_inches = height-1.05-row_index*9.45
        for column, ax in enumerate(row_axes):
            ax.set_position([.09+column*.519, (top_inches-1.7)/height, .376, 1.7/height])
        handles, labels = row_axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3,
                   bbox_to_anchor=(.5, (top_inches+.4)/height), fontsize=8, frameon=False)
        report_top = top_inches-2.35
        for column, metric in enumerate(('val_loss', 'train_loss')):
            left = row_axes[column].get_position().x0
            if row_index == 0:
                definition = r'$x=\ln(\eta_{\mathrm{peak}}/0.003)$'
                fig.text(left, report_top/height, definition, fontsize=8, va='top')
                selected = [f for f in lr_fits if f['metric'] == metric and
                            f['fit_row'] == row_index]
                for index, (fit, color) in enumerate(zip(selected, budget_colors)):
                    fig.text(left, (report_top-.25-index*.58)/height,
                             rf'$D={fit["tokens"]/1e6:g}\mathrm{{M}}$' '\n'
                             rf'$\ln L={fit["quadratic"]:.4f}x^2{fit["linear"]:+.4f}x{fit["intercept"]:+.4f}$' '\n'
                             rf'$\eta_{{\mathrm{{opt}}}}={fit["optimal_learning_rate"]:.6f}$',
                             color=color, fontsize=8, va='top', linespacing=1.3)
            else:
                fig.text(left, report_top/height, rf'$D_0={budgets[0]/1e6:g}$M tokens', fontsize=8, va='top')
                selected = [f for f in fits if f['metric'] == metric]
                for index, (fit, color) in enumerate(zip(selected, COLORS)):
                    fig.text(left, (report_top-.25-index*.42)/height,
                             rf'$\eta_{{\mathrm{{peak}}}}={fit["learning_rate"]:g}:\quad '
                             rf'b={fit["slope"]:.4f},\quad R^2={fit["r_squared"]:.4f}$' '\n'
                             rf'$\ln L={fit["intercept"]:.4f}{fit["slope"]:+.4f}\,\ln(D/D_0)$',
                             color=color, fontsize=8, va='top', linespacing=1.3)
    optimal_values = [fit['optimal_learning_rate'] for fit in lr_fits]
    low, high = min(optimal_values), max(optimal_values)
    for row_index, row_axes in enumerate(optimal_axes):
        top_inches = height-1.05-row_index*9.45-4.95
        for column, ax in enumerate(row_axes):
            ax.set_position([.09+column*.519, (top_inches-1.7)/height, .376, 1.7/height])
            ax.set_xscale('log')
            ax.set_xticks([b/1e6 for b in budgets], [f'{b/1e6:g}' for b in budgets])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel(r'Token budget, $D$ (millions; log scale)')
            ax.set_ylabel(r'Optimal learning rate, $\eta_{\mathrm{opt}}$ (log scale)')
            ax.set_yscale('log')
            ax.set_ylim(low-.15*(high-low), high+.15*(high-low))
            ticks = [.0024, .0026, .0028, .0030, .0032]
            ax.set_yticks(ticks, [f'{v:.4f}' for v in ticks])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.margins(x=.12)
            ax.grid(axis='y', color='#E5E5E5', linewidth=.5)
            ax.set_axisbelow(True)
            panel = chr(ord('c')+4*row_index+column)
            ax.set_title(f'({panel}) Optimal learning rate versus tokens', loc='left', fontweight='bold')
            selected = sorted((f for f in lr_fits if f['metric'] == ('val_loss', 'train_loss')[column]),
                              key=lambda f: f['tokens'])
            x = np.log([f['tokens']/budgets[0] for f in selected])
            y = np.log([f['optimal_learning_rate'] for f in selected])
            slope, intercept = np.polyfit(x, y, 1)
            r_squared = 1-np.sum((y-(intercept+slope*x))**2)/np.sum((y-y.mean())**2)
            coefficient = math.exp(intercept)
            optimal_fits.append(dict(metric=('val_loss', 'train_loss')[column], reference_tokens=budgets[0],
                                     log_base='e', intercept=intercept, slope=slope, coefficient=coefficient,
                                     r_squared=r_squared, n=len(selected)))
            prediction_lines = ['Extrapolated optimal learning rates:']
            for token_budget in (1_228_800_000, 1_843_200_000, 2_457_600_000):
                prediction = coefficient*(token_budget/budgets[0])**slope
                optimal_predictions.append(dict(metric=('val_loss', 'train_loss')[column],
                                                tokens=token_budget, predicted_optimal_learning_rate=prediction))
                prediction_lines.append(rf'$D={token_budget/1e9:.4f}\mathrm{{B}}:\quad '
                                        rf'\eta_{{\mathrm{{opt}}}}={prediction:.6f}$')
            fig.text(ax.get_position().x0, (top_inches-2.95)/height,
                     '\n'.join(prediction_lines), color='#333333', fontsize=8,
                     va='top', linespacing=1.3)
            curve_tokens = np.geomspace(budgets[0], budgets[-1], 200)
            ax.plot(curve_tokens/1e6, coefficient*(curve_tokens/budgets[0])**slope,
                    color='#333333', linewidth=1.5, zorder=1)
            fig.text(ax.get_position().x0, (top_inches-2.35)/height,
                     rf'$b={slope:.4f},\quad R^2={r_squared:.4f}$' '\n'
                     rf'$\ln\eta_{{\mathrm{{opt}}}}={intercept:.4f}{slope:+.4f}\ln(D/D_0)$' '\n'
                     rf'$\eta_{{\mathrm{{opt}}}}={coefficient:.6f}(D/D_0)^{{{slope:.4f}}}$',
                     color='#333333', fontsize=8, va='top', linespacing=1.3)

        handles, labels = row_axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3,
                   bbox_to_anchor=(.5, (top_inches+.4)/height), fontsize=8, frameon=False)
    with (DATA_DIR/'optimal_learning_rate_predictions.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(optimal_predictions[0]))
        writer.writeheader()
        writer.writerows(optimal_predictions)
    with (DATA_DIR/'optimal_learning_rate_fits.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(optimal_fits[0]))
        writer.writeheader()
        writer.writerows(optimal_fits)
    with (DATA_DIR/'learning_rate_fits.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(lr_fits[0]))
        writer.writeheader()
        writer.writerows(lr_fits)
    with (DATA_DIR/'token_budget_fits.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(fits[0]))
        writer.writeheader()
        writer.writerows(fits)
    for extension in ('png', 'pdf'):
        path = plot_path(1, f'p1a_minimum_losses.{extension}')
        fig.savefig(path, bbox_inches='tight', pad_inches=.12)
        print(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--refresh', action='store_true')
    group.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    sources = load('P1a')
    if len(sources) != 9:
        raise ValueError('Expected exactly nine P1(a) runs')
    results = []
    for source in sorted(sources, key=lambda r: (r['tokens'], r['learning_rate'])):
        metadata, records = fetch_run(source, refresh=args.refresh, offline=args.offline)
        result = summarize(source, metadata, records)
        results.append(result)
        print(f'{source["run_id"]}: {len(records)} records, '
              f'{result["val_loss_points"]} validation / {result["train_loss_points"]} training losses', flush=True)
    with (DATA_DIR/'minimum_losses.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    plot(results)


if __name__ == '__main__':
    main()
