"""Compare cached P2(a) GP surfaces with least-squares quadratic contours.

Run after plot_p2a_gp: python -m experiments.a2.plot_p2a_contours
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'p2a_gp'


def design(x, y):
    return np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], axis=-1)


def box_minimum(c, lower, upper):
    """Exact candidate search, also valid for indefinite quadratic Hessians."""
    _, b, d, a, e, f = c
    hessian = np.array([[2*a, e], [e, 2*f]])
    candidates = [np.array([x, y]) for x in (lower[0], upper[0])
                  for y in (lower[1], upper[1])]
    if abs(np.linalg.det(hessian)) > 1e-14:
        stationary = np.linalg.solve(hessian, -np.array([b, d]))
        if np.all(stationary >= lower) and np.all(stationary <= upper):
            candidates.append(stationary)
    for x in (lower[0], upper[0]):
        if f > 0:
            candidates.append(np.array([x, np.clip(-(d+e*x)/(2*f), lower[1], upper[1])]))
    for y in (lower[1], upper[1]):
        if a > 0:
            candidates.append(np.array([np.clip(-(b+e*y)/(2*a), lower[0], upper[0]), y]))
    scores = [float(design(*p) @ c) for p in candidates]
    return candidates[int(np.argmin(scores))], min(scores), np.linalg.eigvalsh(hessian)


def main(product_contours=False):
    extrema_records = []
    rows = list(csv.DictReader((DATA/'final_validation_losses.csv').open()))
    gps = json.loads((DATA/'gp_fits.json').read_text())
    panels, fits = [], []
    for gp in gps:
        budget = gp['tokens']
        points = [r for r in rows if int(r['tokens']) == budget]
        xy = np.log([[float(r['learning_rate']), float(r['weight_decay'])] for r in points])
        loss = np.array([float(r['final_val_loss']) for r in points])
        matrix = design(xy[:, 0], xy[:, 1])
        coef, _, rank, _ = np.linalg.lstsq(matrix, loss, rcond=None)
        assert rank == 6 and len(points) == 9
        pred = matrix @ coef
        loo = []
        for i in range(len(points)):
            keep = np.arange(len(points)) != i
            c = np.linalg.lstsq(matrix[keep], loss[keep], rcond=None)[0]
            loo.append(float(matrix[i] @ c))
        optimum, value, eigenvalues = box_minimum(coef, xy.min(axis=0), xy.max(axis=0))
        hessian = np.array([[2*coef[3], coef[4]], [coef[4], 2*coef[5]]])
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        assert np.allclose(hessian @ eigenvectors, eigenvectors * eigenvalues)
        boundary = bool(np.any(np.isclose(optimum, xy.min(axis=0))) or
                        np.any(np.isclose(optimum, xy.max(axis=0))))
        with np.load(DATA/f'grid_{budget}.npz') as grid:
            xx, yy, mean = (grid[k].copy() for k in ('log_lr', 'log_wd', 'posterior_mean'))
        quadratic = design(xx, yy) @ coef
        assert np.isfinite(quadratic).all() and value <= quadratic.min()+1e-8
        result = dict(tokens=budget, n=9, target='final logged validation loss',
                      coordinates='x=ln(peak LR), y=ln(WD)',
                      equation='L=c0+cx*x+cy*y+cxx*x^2+cxy*x*y+cyy*y^2',
                      coefficients=dict(zip(('c0','cx','cy','cxx','cxy','cyy'), coef.tolist())),
                      training_rmse=float(np.sqrt(np.mean((loss-pred)**2))),
                      observed_loss_std=float(np.std(loss, ddof=0)),
                      observed_loss_std_ddof=0,
                      training_r2=float(1-np.sum((loss-pred)**2)/np.sum((loss-loss.mean())**2)),
                      loo_rmse=float(np.sqrt(np.mean((loss-loo)**2))),
                      hessian_eigenvalues=eigenvalues.tolist(),
                      hessian_eigenvectors_columns=eigenvectors.tolist(),
                      optimum_lr=float(np.exp(optimum[0])), optimum_wd=float(np.exp(optimum[1])),
                      optimum_loss=value, optimum_on_boundary=boundary,
                      run_ids=[r['run_id'] for r in points], loo_predictions=loo)
        fits.append(result)
        panels.append((gp, result, xx, yy, mean, quadratic, xy, loss, optimum))
    (DATA/'quadratic_fits.json').write_text(json.dumps(fits, indent=2)+'\n')

    apply_style()
    colors = plt.get_cmap('cividis')(np.linspace(0, 1, 256))
    colors[:, :3] = .65*colors[:, :3]+.35
    cmap = ListedColormap(colors)
    handles = [Line2D([], [], marker='o', color='none', markerfacecolor='#666666',
                      markeredgecolor='white', label='Measured loss (9 runs)'),
               Line2D([], [], marker='*', color='none', markersize=9,
                      markerfacecolor='white', markeredgecolor='#D55E00', label='In-domain fitted minimum')]
    for method, name in enumerate(('gp', 'quadratic')):
        if product_contours and method == 0:
            continue
        if product_contours:
            handles[0].set_label('Measured loss')
            handles[1].set_label('Fitted minimum')
            handles.append(Line2D([], [], color='#0072B2', linewidth=1.5,
                                  label=r'$\eta\gamma=\eta_*\gamma_*$'))
            handles.extend([
                Line2D([], [], color='#009E73', linestyle='--', label='Least-curvature eigenvector'),
                Line2D([], [], color='#CC79A7', linestyle='-.', label='Greatest-curvature eigenvector'),
                Line2D([], [], marker='o', color='#D62728', linestyle='none',
                       markersize=4, label='Nearest / farthest (log distance)')])
        fig = plt.figure(figsize=(7, 10.5 if product_contours else 9))
        title = 'Gaussian-process contours (Matérn-5/2)' if method == 0 else 'Quadratic contours'
        if product_contours:
            title = 'Quadratic loss contours and constant optimal LR–WD product'
        fig.text(.10, 1.035, title, fontsize=11, fontweight='bold', va='top')
        fig.text(.10, 1.010, 'Final validation loss; loss SD across nine settings per budget (ddof = 0).',
                 va='top', fontsize=8)
        if method == 1:
            equation = r'$\hat L=c_0+c_xx+c_yy+c_{xx}x^2+c_{xy}xy+c_{yy}y^2$'
            equation += (r'; $x=\ln\eta,\ y=\ln\gamma$ ($\gamma$: WD)' if product_contours
                         else r'; $x=\ln\eta,\ y=\ln\lambda$')
            fig.text(.10, .990, equation, va='top', fontsize=9)
            explanation = (r'$\Delta\hat L=\frac{1}{2}\kappa t^2$ along unit eigenvectors in $(x,y)$; outside-grid extrema omitted.'
                           if product_contours else
                           r'$\partial_x\hat L=c_x+2c_{xx}x+c_{xy}y;\quad\partial_y\hat L=c_y+c_{xy}x+2c_{yy}y$')
            fig.text(.10, .968, explanation, va='top', fontsize=8)
        for anchor in ((.905, .425) if product_contours else (.915, .465)):
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,anchor),
                       ncol=3 if product_contours else len(handles))
        caption_texts = []
        for i, (gp, fit, xx, yy, mean, quadratic, xy, loss, optimum) in enumerate(panels):
            row, col = divmod(i, 2)
            top = .865-row*.48 if product_contours else .88-row*.45
            left = .10+col*.46
            # Independent budget scales, matched between the two figures.
            values = np.concatenate([mean.ravel(), quadratic.ravel(), loss])
            norm = Normalize(float(values.min()), float(values.max()))
            levels = np.linspace(min(mean.min(), quadratic.min()), max(mean.max(), quadratic.max()), 9)[1:-1]
            surface = mean if method == 0 else quadratic
            ax = fig.add_axes([left, top-.23, .29, .23])
            px, py, pxy = np.exp(xx), np.exp(yy), np.exp(xy)
            ax.set_xscale('log')
            ax.set_yscale('log')
            mesh = ax.pcolormesh(px, py, surface, cmap=cmap, norm=norm, shading='auto', rasterized=True)
            contours = ax.contour(px, py, surface, levels=levels, colors='#333333', linewidths=.65)
            labels = ax.clabel(contours, levels=levels[::2], inline=True, fontsize=6.5, fmt='%.3f')
            for label in labels:
                lx, ly = label.get_position()
                lx, ly = np.log([lx, ly])
                if not (xx.min()+.04*np.ptp(xx) < lx < xx.max()-.04*np.ptp(xx) and
                        yy.min()+.04*np.ptp(yy) < ly < yy.max()-.04*np.ptp(yy)):
                    label.set_visible(False)
            ax.scatter(*pxy.T, c=loss, cmap=cmap, norm=norm, s=22,
                       edgecolors='white', linewidths=.8, clip_on=False, zorder=3)
            star = np.log([gp['optimum_lr'], gp['optimum_wd']]) if method == 0 else optimum
            star = np.exp(star)
            if product_contours:
                product = fit['optimum_lr']*fit['optimum_wd']
                eta = np.geomspace(max(px.min(), product/py.max()),
                                   min(px.max(), product/py.min()), 300)
                ax.plot(eta, product/eta, color='#0072B2', linewidth=1.5, zorder=3)
                assert np.allclose(eta*(product/eta), product)
                vectors = np.array(fit['hessian_eigenvectors_columns'])
                lower, upper = xy.min(axis=0), xy.max(axis=0)
                for index, color, style in ((0, '#009E73', '--'), (1, '#CC79A7', '-.')):
                    direction = vectors[:, index]
                    tmin, tmax = -np.inf, np.inf
                    for k in range(2):
                        if abs(direction[k]) > 1e-12:
                            limits = sorted(((lower[k]-optimum[k])/direction[k],
                                             (upper[k]-optimum[k])/direction[k]))
                            tmin, tmax = max(tmin, limits[0]), min(tmax, limits[1])
                    line = optimum[:, None] + direction[:, None]*np.linspace(tmin, tmax, 200)
                    ax.plot(*np.exp(line), color=color, linestyle=style, linewidth=1.5, zorder=3)
                    # Unit eigenvectors live in the ln-coordinate plane. Draw
                    # equal-length arrows (clipped by the measured rectangle).
                    length = min(.24*min(upper-lower), .8*tmax)
                    endpoint = np.exp(optimum + length*direction)
                    ax.annotate('', xy=endpoint, xytext=np.exp(optimum),
                                arrowprops=dict(arrowstyle='-|>', color=color,
                                                lw=1.6, mutation_scale=11), zorder=6)

                curvatures = np.array(fit['hessian_eigenvalues'])
                coefficients = np.array([fit['coefficients'][k] for k in ('c0', 'cx', 'cy', 'cxx', 'cxy', 'cyy')])
                assert np.all(curvatures > 0) and not fit['optimum_on_boundary']
                for level in levels:
                    if level <= fit['optimum_loss']:
                        continue
                    for index, kind in ((0, 'farthest'), (1, 'nearest')):
                        radius = np.sqrt(2*(level-fit['optimum_loss'])/curvatures[index])
                        for sign in (-1, 1):
                            point = optimum + sign*radius*vectors[:, index]
                            assert np.isclose(design(*point) @ coefficients, level, atol=1e-9)
                            visible = bool(np.all(point >= lower) and np.all(point <= upper))
                            extrema_records.append(dict(tokens=fit['tokens'], contour_loss=float(level),
                                                        kind=kind, log_distance=float(radius),
                                                        log_lr=float(point[0]), log_wd=float(point[1]),
                                                        visible=visible))
                            if visible:
                                ax.scatter(*np.exp(point), s=22, color='#D62728',
                                           edgecolors='white', linewidths=.4, zorder=5)
            ax.plot(*star, marker='*', markersize=9, markerfacecolor='white',
                    markeredgecolor='#D55E00', markeredgewidth=1.1, clip_on=False, zorder=4)
            ax.set_xticks(np.unique(pxy[:,0]), [f'{v:g}' for v in np.unique(pxy[:,0])])
            ax.set_yticks(np.unique(pxy[:,1]), [f'{v:g}' for v in np.unique(pxy[:,1])])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlim(px.min(), px.max())
            ax.set_ylim(py.min(), py.max())
            ax.set_xlabel(r'Peak LR $\eta$ (log scale)', labelpad=2)
            ax.set_ylabel(r'WD $\gamma$ (log scale)' if product_contours
                          else r'WD $\lambda$ (log scale)', labelpad=2)
            if product_contours:
                ax.set_aspect('equal', adjustable='box')
            ax.set_title(f"({chr(97+i)}) {gp['tokens']/1e9:g}B tokens", loc='left', fontsize=10, fontweight='bold')
            result = gp if method == 0 else fit
            text = (rf"$\eta_*={result['optimum_lr']:.5f},\ \lambda_*={result['optimum_wd']:.3f},\ "
                    rf"\hat L_*={result['optimum_loss']:.4f}$"+'\n')
            if method == 0:
                text += (rf"LOO RMSE $={gp['loo_rmse']:.4f}$; loss SD $={fit['observed_loss_std']:.4f}$"+'\n'+
                         rf"Matérn-5/2; training $R^2={gp['training_r2']:.4f}$"+'\n'+
                         rf"$\ell_x={gp['length_scale_log_lr']:.3f},\ \ell_y={gp['length_scale_log_wd']:.3f}$")
                if gp['length_scale_log_lr'] < .1 or gp['length_scale_log_wd'] < .1:
                    text += '\nNarrow features weakly constrained by grid.'
            else:
                c = fit['coefficients']
                text += (rf"$c_0={c['c0']:.5f},\ c_x={c['cx']:.5f},\ c_y={c['cy']:.5f}$"+'\n'+
                         rf"$c_{{xx}}={c['cxx']:.5f},\ c_{{xy}}={c['cxy']:.5f},\ c_{{yy}}={c['cyy']:.5f}$"+'\n'+
                         rf"LOO RMSE $={fit['loo_rmse']:.4f}$; loss SD $={fit['observed_loss_std']:.4f}$"+
                         ('; minimum on boundary.' if fit['optimum_on_boundary'] else '')+'\n'+
                         rf"Training $R^2={fit['training_r2']:.4f}$")
                if product_contours:
                    text += rf"; $\eta_*\lambda_*={product:.4g}$"
                    low, high = fit['hessian_eigenvalues']
                    text += '\n'+rf"$\mathbf{{v}}_{{\min}}=({vectors[0,0]:+.4f},{vectors[1,0]:+.4f}),\ \kappa_{{\min}}={low:.4f}$"
                    text += '\n'+rf"$\mathbf{{v}}_{{\max}}=({vectors[0,1]:+.4f},{vectors[1,1]:+.4f}),\ \kappa_{{\max}}={high:.4f}$"
                    similarities = np.abs(np.array([1., -1.])/np.sqrt(2) @ vectors)
                    text += '\n'+rf"Product-line $|\cos|$: least {similarities[0]:.4f}, greatest {similarities[1]:.4f}"
            if product_contours:
                text = text.replace(r'\lambda', r'\gamma')
            caption_texts.append(fig.text(left, top-.285, text, va='top', fontsize=7.5, linespacing=1.25))
            cax = fig.add_axes([left+.305, top-.23, .012, .23])
            colorbar = fig.colorbar(mesh, cax=cax)
            colorbar.ax.set_title('Loss', fontsize=8, pad=7)
            colorbar.ax.tick_params(labelsize=7)
        if product_contours:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            caption_bottom = min(t.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y0
                                 for t in caption_texts)
            note_top = caption_bottom - 6 / (72 * fig.get_figheight())
            fig.text(.10, note_top,
                     'Equal visual scale in $\ln\eta$ and $\ln\gamma$: Hessian eigenvectors align with ellipse axes.\n'
                     'Arrows start at the minimum; tick labels show actual LR and WD values.',
                     color='#D62728', fontweight='bold', fontsize=8, va='top', linespacing=1.3)
        for ext in ('png','pdf'):
            filename = 'p2b_quadratic_product_contours' if product_contours else f'p2a_{name}_contours'
            path = plot_path(2, f'{filename}.{ext}')
            fig.savefig(path, bbox_inches='tight', pad_inches=.12)
            print(path)
        plt.close(fig)
    if product_contours:
        (DATA/'p2b_contour_distance_extrema.json').write_text(json.dumps(extrema_records, indent=2)+'\n')


if __name__ == '__main__':
    main()
