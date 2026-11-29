"""Compare six token budgets with the frozen P1(a) extrapolation.

Run: python -m experiments.a2.plot_p1b [--offline]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import math

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.a2 import plot_p1a as p1a
from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style, CHARCOAL
from experiments.a2.provided_sweeps import load

DATA_DIR = p1a.ROOT/'data'/'p1b'


def write_csv(name, rows):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR/name).open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, frozen):
    apply_style()
    height = 12.4
    fig, axes = plt.subplots(2, 2, figsize=(7, height))
    budgets = sorted({r['tokens'] for r in rows})
    # Preserve all three P1(a) colors; add distinct colors for held-out budgets.
    colors = [matplotlib.colormaps['viridis'](v) for v in (.15, .45, .75)] + ['#D55E00', '#CC79A7', '#0072B2']
    markers = ['o', 's', '^', 'D', 'v', 'P']
    reference_lr = .003
    old_max = max(r['tokens'] for r in rows if r['part'] == 'P1a')
    fits, comparisons = [], []
    for column, metric in enumerate(('val_loss', 'train_loss')):
        top, bottom = axes[:, column]
        for budget, color, marker in zip(budgets, colors, markers):
            points = sorted((r for r in rows if r['tokens'] == budget), key=lambda r: r['learning_rate'])
            lr = np.array([r['learning_rate'] for r in points])
            loss = np.array([r[f'min_{metric}'] for r in points])
            x, y = np.log(lr/reference_lr), np.log(loss)
            a, b, c = np.polyfit(x, y, 2)
            if a <= 0:
                raise ValueError(f'No quadratic minimum: {metric}, {budget}')
            optimum = reference_lr*math.exp(-b/(2*a))
            min_loss = math.exp(c-b*b/(4*a))
            r2 = 1-np.sum((y-np.polyval([a,b,c], x))**2)/np.sum((y-y.mean())**2)
            fits.append(dict(metric=metric, tokens=budget, quadratic=a, linear=b, intercept=c,
                             reference_lr=reference_lr, log_base='e', loss_scale='log', r_squared=r2,
                             optimal_learning_rate=optimum, optimal_loss=min_loss,
                             minimum_within_sweep=bool(lr.min() <= optimum <= lr.max())))
            top.plot(lr, loss, linestyle='none', marker=marker, color=color)
            top.plot(optimum, min_loss, linestyle='none', marker='*', markersize=10,
                     markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.2)
            bottom.plot(budget/1e9, optimum, linestyle='none', marker='*', markersize=10,
                        markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.2, zorder=3)
            fit = frozen[metric]
            predicted = fit['coefficient']*(budget/fit['reference_tokens'])**fit['slope']
            comparisons.append(dict(metric=metric, tokens=budget, part=points[0]['part'],
                                    fitted_optimal_lr=optimum, p1a_predicted_optimal_lr=predicted,
                                    relative_difference=optimum/predicted-1))
        for ax in (top, bottom):
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.grid(axis='y', color='#E5E5E5', linewidth=.5)
            ax.set_axisbelow(True)
            ax.margins(x=.12, y=.15)
        top.set_xlabel(r'Peak learning rate, $\eta_{\mathrm{peak}}$ (log scale)')
        top.set_ylabel('Minimum logged loss (nats; log scale)')
        top.set_xticks([.0015,.003,.006], ['0.0015','0.003','0.006'])
        top.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
        top.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f'))
        top.set_title(f'({"a" if column == 0 else "b"}) Loss versus learning rate', loc='left', fontweight='bold')
        bottom.set_xlabel(r'Token budget, $D$ (billions; log scale)')
        bottom.set_ylabel(r'Optimal learning rate, $\eta_{\mathrm{opt}}$ (log scale)')
        bottom.set_xticks(np.array(budgets)/1e9, [f'{b/1e9:g}' for b in budgets], rotation=35)
        bottom.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1,2,3,4,5)))
        bottom.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.4f'))
        bottom.set_title(f'({"c" if column == 0 else "d"}) Optimal learning rate versus tokens', loc='left', fontweight='bold')
        fit = frozen[metric]
        for start, end, style in ((budgets[0],old_max,'-'), (old_max,budgets[-1],'--')):
            d = np.geomspace(start,end,200)
            bottom.plot(d/1e9, fit['coefficient']*(d/fit['reference_tokens'])**fit['slope'],
                        linestyle=style, color=CHARCOAL, zorder=1)
    for row, top_inches in enumerate((height-1.2, 4.55)):
        for col, ax in enumerate(axes[row]):
            ax.set_position([.10+col*.51, (top_inches-1.8)/height, .37, 1.8/height])
        handles = [Line2D([],[],color=color,marker=marker if row==0 else '*',linestyle='none',
                         markerfacecolor=color if row==0 else 'white', label=f'{budget/1e9:g}B')
                   for budget,color,marker in zip(budgets,colors,markers)]
        fig.legend(handles=handles,loc='lower center',ncol=6,
                   bbox_to_anchor=(.5,(top_inches+.4)/height),fontsize=8)
    fig.text(.29,.99,'Validation loss',ha='center',va='top',fontsize=12,fontweight='bold')
    fig.text(.80,.99,'Training loss',ha='center',va='top',fontsize=12,fontweight='bold')
    for col, metric in enumerate(('val_loss','train_loss')):
        left = axes[0,col].get_position().x0
        fig.text(left,(height-3.65)/height,r'$x=\ln(\eta_{\mathrm{peak}}/0.003)$',fontsize=8,va='top')
        selected=[f for f in fits if f['metric']==metric]
        for i,(fit,color) in enumerate(zip(selected,colors)):
            fig.text(left,(height-3.9-i*.48)/height,
                     rf'$D={fit["tokens"]/1e9:g}\mathrm{{B}}:\quad \eta_{{\mathrm{{opt}}}}={fit["optimal_learning_rate"]:.6f}$' '\n'
                     rf'$\ln L={fit["quadratic"]:.4f}x^2{fit["linear"]:+.4f}x{fit["intercept"]:+.4f}$',
                     color=color,fontsize=8,va='top',linespacing=1.3)
        if any(not f['minimum_within_sweep'] for f in selected):
            fig.text(left, (height-6.85)/height, '1.8432B training optimum lies outside the tested LR range.',
                     fontsize=8, color=CHARCOAL, va='top')
        fit=frozen[metric]
        fig.text(left,1.85/height,
                 r'Frozen P1(a) regression ($D_0=153.6$M tokens):' '\n'
                 rf'$b={fit["slope"]:.4f},\quad R^2={fit["r_squared"]:.4f}$' '\n'
                 rf'$\eta_{{\mathrm{{opt}}}}={fit["coefficient"]:.6f}(D/D_0)^{{{fit["slope"]:.4f}}}$',
                 color=CHARCOAL,fontsize=8,va='top',linespacing=1.3)
    write_csv('learning_rate_fits.csv',fits)
    write_csv('prediction_comparison.csv',comparisons)
    for ext in ('png','pdf'):
        path=plot_path(1, f'p1b_minimum_losses.{ext}')
        fig.savefig(path, bbox_inches='tight', pad_inches=.12)
        print(path,flush=True)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    # Read the previously recorded predictions before accessing held-out histories.
    with (p1a.DATA_DIR/'optimal_learning_rate_fits.csv').open() as f:
        frozen={r['metric']:{k:float(v) for k,v in r.items() if k not in ('metric','log_base')} for r in csv.DictReader(f)}
    with (p1a.DATA_DIR/'optimal_learning_rate_predictions.csv').open() as f:
        predictions=list(csv.DictReader(f))
    write_csv('p1a_predictions_before_comparison.csv',predictions)
    sources=[dict(r,part=part) for part in ('P1a','P1b') for r in load(part)]
    if len(sources)!=18 or len({r['tokens'] for r in sources})!=6:
        raise ValueError('Expected six budgets, three runs each')
    def fetch(source):
        directory=p1a.DATA_DIR if source['part']=='P1a' else DATA_DIR
        metadata,records=p1a.fetch_run(source,offline=args.offline,data_dir=directory)
        result=p1a.summarize(source,metadata,records,data_dir=directory)
        result['part']=source['part']
        print(f'{source["part"]} {source["run_id"]}: {len(records)} history records',flush=True)
        return result
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows=list(executor.map(fetch,sources))
    write_csv('minimum_losses.csv',rows)
    plot(rows,frozen)


if __name__=='__main__':
    main()
