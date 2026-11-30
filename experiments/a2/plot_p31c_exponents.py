"""Plot saved source-fit LR/batch exponents against noise, without refitting."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from experiments.a2.p31_noise_sweep import DATA as ORIGINAL, SIGMAS, key
from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style, COLORS


def slope_standard_error(fit):
    """Conditional unweighted OLS slope error, including an intercept."""
    x = np.log(fit['batch_sizes'])
    y = np.log([r['lr'] for r in fit['source_optima']])
    assert len(x) == fit['n_points'] and len(x) > 2
    residual = y-fit['intercept']-fit['slope']*x
    return float(np.sqrt(np.sum(residual**2)/((len(x)-2)*np.sum((x-x.mean())**2))))


def main(*, data=ORIGINAL.parent/'p3c_refined', grid_size=21, output_dir=None, model='2d'):
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 5.6))
    fig.subplots_adjust(left=.12, right=.97, bottom=.40, top=.80)
    records = []
    sample_counts = set()
    for i, (optimizer, name, marker) in enumerate((
            ('adam', 'Adam', 'o'), ('rmsprop', 'RMSProp', 's'))):
        fits = []
        errors = []
        for sigma in SIGMAS:
            source = data / f'{key(sigma, optimizer)}_source_fit.json'
            fit = json.loads(source.read_text())
            assert fit['batch_sizes'] == [1, 2, 4, 8, 16, 32, 64]
            # Check that the saved exponent is the slope in displayed log coordinates.
            x = np.log(fit['batch_sizes'])
            y = np.log([r['lr'] for r in fit['source_optima']])
            slope, intercept = np.polyfit(x, y, 1)
            assert np.allclose([slope, intercept], [fit['slope'], fit['intercept']])
            # OLS with an intercept: residual variance has n-2 degrees of freedom.
            n = len(x)
            assert n == fit['n_points'] and n > 2
            sse = float(np.sum((y-intercept-slope*x)**2))
            sxx = float(np.sum((x-x.mean())**2))
            slope_se = slope_standard_error(fit)
            errors.append(slope_se)
            fits.append(fit)
            sample_counts.update(r.get('samples',512) for r in fit['source_optima'])
            records.append(dict(sigma=sigma, optimizer=optimizer,
                                exponent=fit['slope'], r_squared=fit['r_squared'],
                                slope_standard_error=slope_se, residual_degrees_of_freedom=n-2,
                                error_bar='plus/minus one conditional OLS slope standard error',
                                residual_sum_squares=sse, centered_x_sum_squares=sxx,
                                n_points=fit['n_points'], source=str(source),
                                samples_per_source_batch={r['batch']:r.get('samples',512) for r in fit['source_optima']}))
        # Larger circles keep both methods visible when their values coincide.
        ax.errorbar(SIGMAS, [f['slope'] for f in fits], yerr=errors, color=COLORS[i],
                    fmt=marker, markersize=np.sqrt(60 if i == 0 else 24),
                    elinewidth=1, capsize=3, label=name, zorder=3+i)
        values = ', '.join(rf'{f["slope"]:.3f}\pm{se:.3f}' for f,se in zip(fits,errors))
        fig.text(.12, .30-i*.043, f'{name}: $p = {values}$.',
                 color=COLORS[i], fontsize=9, va='top')
    ax.set(xscale='log', xlabel=r'Noise scale $\sigma$ (log scale)',
           ylabel=r'Fitted exponent $p$ in $\eta_{\mathrm{opt}}=C B^p$',
           xlim=(.7, 430))
    ax.margins(y=.15)
    ax.set_xticks(SIGMAS, [str(s) for s in SIGMAS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(alpha=.15, linewidth=.5)
    label = '1D' if model == 'scalar' else '2D'
    fig.suptitle(f'P3.1(c): {label} learning-rate scaling exponent versus noise',
                 y=.98, fontsize=12, fontweight='bold')
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(.55, .91), ncol=2)
    context = (r'$f(w)=w^2/2$, $w_0\sim\mathcal{N}(0,2)$, noise variance $\sigma^2/B$.'
               if model=='scalar' else r'$H=\mathrm{diag}(1,10)$, noise covariance $\sigma^2 I/B$.')
    sampling = ('512 trajectories per LR' if sample_counts=={512}
                else r'512 trajectories per LR; Adam at $\sigma=300$, $B=4$: 4096 (8 × 512)')
    if all(set(r['samples_per_source_batch'].values())=={4096} for r in records if r['sigma']==100):
        sampling = (r'4096 trajectories/LR at $\sigma=100$ and Adam $(\sigma=300,B=4)$; otherwise 512')
    weak=[r for r in records if r['r_squared']<.1]
    quality=''
    if weak:
        quality='\n'+'; '.join(f'{r["optimizer"].upper() if r["optimizer"]=="adam" else "RMSProp"}, $\\sigma={r["sigma"]}$: $R^2={r["r_squared"]:.3f}$ (weak power-law fit)' for r in weak)+'.'
    fig.text(.12, .205,
             r'Values ordered by $\sigma=1,10,100,300$; fit $\ln\eta_{\mathrm{opt}}=\ln C+p\ln B$ on $B=2^0,\ldots,2^6$.' '\n'
             rf'Optimal LR minimizes mean final loss over {grid_size} tested LRs; $N=8192$.' '\n'
             +sampling+'.\n'
             +context+' Exponents are grid-limited estimates.\n'
             +r'Bars: $\pm1\,\mathrm{SE}(p)$; $\mathrm{SE}(p)=|p|\sqrt{(1-R^2)/[R^2(n-2)]}$, $n=7$.'+'\n'
             +'Conditional OLS errors; they exclude uncertainty from selecting the best tested LR.'+quality,
             fontsize=8, va='top', linespacing=1.35)
    (data / 'p31c_exponents_vs_sigma.json').write_text(json.dumps(records, indent=2)+'\n')
    for ext in ('png', 'pdf'):
        if output_dir is not None:
            output_dir.mkdir(parents=True,exist_ok=True)
        path = (output_dir/f'p31c_exponents_vs_sigma.{ext}' if output_dir is not None
                else plot_path(3, f'p31c_exponents_vs_sigma.{ext}'))
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
