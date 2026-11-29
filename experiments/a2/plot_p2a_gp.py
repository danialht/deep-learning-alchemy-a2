"""P2(a): independent Matérn-5/2 GPs of final validation loss in ln(LR), ln(WD).

Run: python -m experiments.a2.plot_p2a_gp [--offline]
Histories, final measurements, refitted leave-one-out predictions, GP parameters,
and prediction grids (mean and latent standard deviation) are saved locally.
"""
import argparse
import csv
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from experiments.a2.plot_p1a import fetch_run, summarize
from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style
from experiments.a2.provided_sweeps import load

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'p2a_gp'
JITTER = 1e-8  # Diagonal variance in normalized-target units; numerical, not seed noise.


def fit_gp(x, y):
    kernel = ConstantKernel(1., (1e-3, 1e3)) * Matern(
        length_scale=[1., 1.], length_scale_bounds=(.05, 20.), nu=2.5)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=JITTER, normalize_y=True,
                                  n_restarts_optimizer=10, random_state=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        gp.fit(x, y)
    return gp, sorted({str(w.message) for w in caught})


def write_csv(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(offline=False):
    DATA.mkdir(parents=True, exist_ok=True)
    sources = load('P2a')
    assert len(sources) == 36

    def fetch(source):
        # Reuse previous source-run caches without downloading the same histories twice.
        cache = DATA
        for candidate in (ROOT/'data'/'p1a', ROOT/'data'/'p1b'):
            if (candidate/source['run_id']/'history.jsonl').exists():
                cache = candidate
                break
        metadata, history = fetch_run(source, offline=offline, data_dir=cache)
        result = summarize(source, metadata, history, data_dir=cache)
        return dict(run_id=source['run_id'], tokens=source['tokens'],
                    learning_rate=source['learning_rate'], weight_decay=source['weight_decay'],
                    final_val_loss=result['last_logged_val_loss'],
                    run_url=source['run_url'], history_path=str(cache/source['run_id']/'history.jsonl'))

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, sources))
    write_csv(DATA/'final_validation_losses.csv', rows)
    results, loo_rows, grids = [], [], []
    for budget in sorted({r['tokens'] for r in rows}):
        points = sorted((r for r in rows if r['tokens']==budget),
                        key=lambda r: (r['learning_rate'], r['weight_decay']))
        x = np.log([[r['learning_rate'], r['weight_decay']] for r in points])
        y = np.array([r['final_val_loss'] for r in points])
        gp, messages = fit_gp(x, y)
        predictions = []
        for i, point in enumerate(points):
            keep = np.arange(len(points)) != i
            loo, loo_messages = fit_gp(x[keep], y[keep])
            prediction, std = loo.predict(x[i:i+1], return_std=True)
            predictions.append(float(prediction[0]))
            loo_rows.append(dict(tokens=budget, run_id=point['run_id'], observed=y[i],
                                 prediction=prediction[0], latent_std=std[0],
                                 residual=y[i]-prediction[0], warnings='; '.join(loo_messages)))
        rmse = float(np.sqrt(np.mean((y-predictions)**2)))
        xx, yy = np.meshgrid(np.linspace(x[:,0].min(), x[:,0].max(), 160),
                             np.linspace(x[:,1].min(), x[:,1].max(), 160))
        mean, std = gp.predict(np.c_[xx.ravel(), yy.ravel()], return_std=True)
        bounds = list(zip(x.min(axis=0), x.max(axis=0)))
        initial = np.array([xx.ravel()[mean.argmin()], yy.ravel()[mean.argmin()]])
        optimum = minimize(lambda z: float(gp.predict(z[None,:])[0]), initial,
                           bounds=bounds, method='L-BFGS-B')
        if not optimum.success:
            raise RuntimeError(f'GP minimum optimization failed: {optimum.message}')
        best_lr, best_wd = np.exp(optimum.x)
        ell = gp.kernel_.k2.length_scale
        result = dict(tokens=budget, n=9, kernel=str(gp.kernel_), nu=2.5,
                      length_scale_log_lr=float(ell[0]), length_scale_log_wd=float(ell[1]),
                      normalized_signal_variance=float(gp.kernel_.k1.constant_value),
                      target_mean=float(y.mean()), target_std=float(y.std()),
                      numerical_jitter_variance_normalized=JITTER,
                      log_marginal_likelihood=float(gp.log_marginal_likelihood_value_),
                      loo_rmse=rmse, optimum_lr=float(best_lr), optimum_wd=float(best_wd),
                      training_r2=float(1-np.sum((y-gp.predict(x))**2)/np.sum((y-y.mean())**2)),
                      optimum_loss=float(optimum.fun),
                      optimum_on_boundary=bool(np.any(np.isclose(optimum.x,x.min(axis=0),atol=1e-5)) or
                                               np.any(np.isclose(optimum.x,x.max(axis=0),atol=1e-5))),
                      warnings=messages)
        results.append(result)
        grids.append((xx, yy, mean.reshape(xx.shape), std.reshape(xx.shape), x, y, optimum.x))
        np.savez_compressed(DATA/f'grid_{budget}.npz',log_lr=xx,log_wd=yy,
                            posterior_mean=mean.reshape(xx.shape),latent_std=std.reshape(xx.shape))
        print(f'{budget/1e6:g}M: LOO RMSE={rmse:.5f}, length scales={ell}, warnings={messages}',flush=True)
    (DATA/'gp_fits.json').write_text(json.dumps(results, indent=2)+'\n')
    write_csv(DATA/'leave_one_out.csv', loo_rows)

    apply_style()
    fig = plt.figure(figsize=(7, 8))
    for i, (result, grid) in enumerate(zip(results, grids)):
        row, col = divmod(i,2)
        ax = fig.add_axes([.10+col*.41, .66-row*.44, .26, .23])
        xx, yy, mean, std, x, y, optimum = grid
        norm = Normalize(vmin=float(min(mean.min(), y.min())),
                         vmax=float(max(mean.max(), y.max())))
        ax.set_xscale('log')
        ax.set_yscale('log')
        mesh = ax.pcolormesh(np.exp(xx), np.exp(yy), mean, cmap='cividis', norm=norm, shading='auto', rasterized=True)
        ax.scatter(np.exp(x[:,0]),np.exp(x[:,1]),c=y,cmap='cividis',norm=norm,s=30,edgecolors='white',linewidths=1.,zorder=3,clip_on=False)
        ax.plot(*np.exp(optimum), marker='*', markersize=10, markerfacecolor='white',
                markeredgecolor='#D55E00',markeredgewidth=1.2,zorder=4,clip_on=False)
        ax.set_xticks(np.exp(np.unique(x[:,0])),[f'{np.exp(v):g}' for v in np.unique(x[:,0])])
        ax.set_yticks(np.exp(np.unique(x[:,1])),[f'{np.exp(v):g}' for v in np.unique(x[:,1])])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r'Peak LR $\eta$ (log scale)')
        ax.set_ylabel(r'WD $\lambda$ (log scale)')
        ax.set_title(f"({chr(97+i)}) {result['tokens']/1e9:g}B tokens",loc='left',fontweight='bold')
        boundary = ' (boundary)' if result['optimum_on_boundary'] else ''
        fig.text(ax.get_position().x0,.59-row*.44,
                 rf"$\eta_*={result['optimum_lr']:.5f},\quad\lambda_*={result['optimum_wd']:.3f}$"+boundary+'\n'
                 +rf"LOO RMSE $={result['loo_rmse']:.4f}$; loss SD $={result['target_std']:.4f}$"+'\n'
                 +rf"$\hat L_*={result['optimum_loss']:.4f}$; training $R^2={result['training_r2']:.4f}$"+'\n'
                 +rf"$\ell_{{\ln\eta}}={result['length_scale_log_lr']:.2f},\quad\ell_{{\ln\lambda}}={result['length_scale_log_wd']:.2f}$",
                 fontsize=8,va='top',linespacing=1.4)
        cax = fig.add_axes([.375+col*.41, .66-row*.44, .012, .23])
        colorbar = fig.colorbar(mesh,cax=cax)
        colorbar.ax.set_title('Loss', fontsize=8, pad=7)
        colorbar.ax.tick_params(labelsize=7)
    handles = [Line2D([],[],marker='o',markerfacecolor='#666666',markeredgecolor='white',linestyle='none',label='Measured loss'),
               Line2D([],[],marker='*',markersize=10,markerfacecolor='white',markeredgecolor='#D55E00',linestyle='none',label='GP minimum within grid')]
    for anchor in (.93,.49):
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.47,anchor),ncol=2,fontsize=8)
    fig.text(.10,.025,'Matérn-5/2 GP mean; nine runs per budget. Fits use natural-log LR and WD.\n'
             'LOO: refit on eight, predict the ninth. Loss SD: across nine settings (ddof = 0).',
             fontsize=8,va='top',linespacing=1.4)
    for ext in ('png','pdf'):
        path=plot_path(2, f'p2a_gp_loss_heatmaps.{ext}')
        fig.savefig(path,bbox_inches='tight',pad_inches=.12)
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true')
    main(parser.parse_args().offline)
