"""Record and plot the P2(c) product-law extrapolation before target training."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style, COLORS
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'p2c'
TARGET_TOKENS = 2_457_600_000
TARGET_LR = .003


def main():
    fits = sorted(json.loads((ROOT/'data/p2a_gp/quadratic_fits.json').read_text()), key=lambda r: r['tokens'])
    budgets = np.array([r['tokens']/1e9 for r in fits])
    products = np.array([r['optimum_lr']*r['optimum_wd'] for r in fits])
    assert np.allclose(budgets, [.1536, .3072, .6144, 1.2288])
    x, y = np.log(budgets), np.log(products)
    slope, intercept = np.polyfit(x, y, 1)
    coefficient = np.exp(intercept)
    r2 = 1-np.sum((y-(slope*x+intercept))**2)/np.sum((y-y.mean())**2)
    target = TARGET_TOKENS/1e9
    predicted_product = coefficient*target**slope
    predicted_wd = predicted_product/TARGET_LR
    DATA.mkdir(parents=True, exist_ok=True)
    prediction = dict(source_tokens=[r['tokens'] for r in fits], source_products=products.tolist(),
                      n=4, fit_coordinates='ln(D/1B), ln(eta_opt*lambda_opt)',
                      equation='eta_opt*lambda_opt = coefficient * (D/1B)^exponent',
                      coefficient=float(coefficient), exponent=float(slope), log_intercept=float(intercept),
                      log_space_r2=float(r2), target_tokens=TARGET_TOKENS, target_lr=TARGET_LR,
                      predicted_product=float(predicted_product), predicted_wd=float(predicted_wd))
    prediction_path = DATA/'product_prediction.json'
    if prediction_path.exists():
        recorded = json.loads(prediction_path.read_text())
        assert np.isclose(recorded['predicted_product'], predicted_product, rtol=1e-12)
    else:
        prediction_path.write_text(json.dumps(prediction, indent=2)+'\n')
    runs = json.loads((DATA/'target_run_losses.json').read_text())
    apply_style()
    fig = plt.figure(figsize=(7, 8.6))
    ax = fig.add_axes([.12, .59, .85, .27])
    ax.scatter(budgets, products, marker='*', facecolors='white', edgecolors='#D55E00',
               s=80, linewidths=1.2, label='Quadratic optima', zorder=4)
    source_x = np.geomspace(budgets.min(), budgets.max(), 200)
    future_x = np.geomspace(budgets.max(), target, 150)
    ax.plot(source_x, coefficient*source_x**slope, color='#0072B2', label='Power-law fit')
    ax.plot(future_x, coefficient*future_x**slope, color='#0072B2', linestyle='--', label='Extrapolation')
    ax.scatter([target], [predicted_product], facecolors='white', edgecolors='#0072B2',
               s=45, linewidths=1.5, zorder=4, label='2.4576B prediction')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ticks = [*budgets, target]
    ax.set_xticks(ticks, [f'{v:g}' for v in ticks])
    ax.set_yticks([.0002, .0004, .0008, .0016], ['0.0002', '0.0004', '0.0008', '0.0016'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(budgets.min()*.85, target*1.2)
    ax.set_ylim(.00011, .0032)
    ax.set_xlabel('Token budget (B tokens; log scale)')
    ax.set_ylabel(r'LR–WD product $\eta\lambda$ (log scale)')
    ax.set_title('P2(c): extrapolating the joint LR–WD rule', loc='left', fontweight='bold')
    ax.grid(True, which='major', color='#e5e5e5', linewidth=.5)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.54, .98), ncol=2, fontsize=8)
    markers = ['o', 's', '^', 'D', 'P']
    roles = ['Prediction', 'WD = 0.05', 'WD = 0.2', 'Transferred pair', 'WD = 0.1 (provided)']
    for i, run in enumerate(runs):
        value = run['learning_rate']*run['weight_decay']
        ax.scatter([target], [value], color=COLORS[i], marker=markers[i], s=35, zorder=5)
        offset = (-14, -10) if i == 0 else ((12, 4) if i == 4 else (12, 0))
        ax.annotate(run['label'], (target, value), xytext=offset, textcoords='offset points',
                    color=COLORS[i], fontsize=8, fontweight='bold', va='center')
    # Keep the previously recorded prediction visible around the measured A marker.
    ax.scatter([target], [predicted_product], facecolors='none', edgecolors='#0072B2', s=110, linewidths=1.2, zorder=6)
    fig.text(.12, .505,
             rf'$\eta_*\lambda_*={coefficient:.6g}(D/10^9)^{{{slope:.4f}}}$; log-space slope $={slope:.4f}$; $R^2={r2:.4f}$.'+'\n'+
             rf'At $D=2.4576\times10^9$: predicted product $={predicted_product:.7f}$.'+'\n'+
             rf'With peak LR $\eta=0.003$: $\lambda_{{\mathrm{{pred}}}}=(\eta\lambda)_{{\mathrm{{pred}}}}/0.003={predicted_wd:.7f}$.',
             fontsize=8, color='#0072B2', va='top', linespacing=1.5)
    handles = [Line2D([], [], marker=markers[i], color=COLORS[i], linestyle='none',
                      label=f"{r['label']}: {roles[i]}") for i, r in enumerate(runs)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .405), ncol=3, fontsize=8)
    bar = fig.add_axes([.12, .13, .85, .20])
    losses = np.array([r['final_val_loss'] for r in runs])
    bar.bar(np.arange(5), losses, color=COLORS, width=.62)
    bar.set_ylim(losses.min()-.006, losses.max()+.016)
    bar.set_xticks(np.arange(5), [r['label']+f"\nLR {r['learning_rate']:g}\nWD {r['weight_decay']:.5g}" for r in runs])
    bar.tick_params(axis='x', labelsize=8)
    bar.set_ylabel('Final validation loss')
    bar.set_title('Target-run validation losses at 2.4576B tokens', loc='left', fontweight='bold')
    bar.set_axisbelow(True)
    bar.grid(axis='y', color='#e5e5e5', linewidth=.5)
    for i, loss in enumerate(losses):
        bar.annotate(f'{loss:.6f}', (i, loss), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8)
    fig.text(.12, .025,
             f"Prediction A: loss gap to best WD-grid run E = {losses[0]-losses[4]:+.6f}; "
             f"to transferred pair D = {losses[0]-losses[3]:+.6f}.\n"
             'Target dots show tested settings, not fitted optima; the power law uses only the four source budgets.',
             fontsize=8, va='top', linespacing=1.3)
    for ext in ('png', 'pdf'):
        path = plot_path(2, f'p2c_product_extrapolation.{ext}')
        fig.savefig(path, bbox_inches='tight', pad_inches=.12)
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
