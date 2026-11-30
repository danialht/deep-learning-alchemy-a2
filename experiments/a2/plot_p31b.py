"""P3.1(b): Adam and assignment-defined RMSProp sweeps, in separate rows."""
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
SOURCES = [('Adam', ROOT/'data/p3b/p31-adam-cpu-_ajpk2ie'),
           ('RMSProp', ROOT/'data/p3b/p31-rmsprop-cpu-4iccgksb')]
EXTENSIONS = {
    'p31-adam-cpu-_ajpk2ie': ROOT/'data/p3b/p31-adam-cpu-qr9u4zp0',
    'p31-rmsprop-cpu-4iccgksb': ROOT/'data/p3b/p31-rmsprop-cpu-gwn7w216',
}
BATCHES = [1,2,4,8,16,32,64,128,256,512]
MARKERS = ('o','s','^','D','v','P','X','<','>','h')


def load_directory(directory, *, source_only=False):
    manifest = json.loads((directory/'manifest.json').read_text())
    rows = []
    for i, config in enumerate(manifest['configs']):
        if source_only and config['batch_size'] > 64:
            continue
        report = json.loads((directory/f'task_{i:02d}.json').read_text())
        with np.load(directory/f'task_{i:02d}.npz') as raw:
            losses = raw['final_losses']
            assert losses.shape == (512,) and np.isfinite(losses).all()
            mean, se = float(losses.mean()), float(losses.std(ddof=1)/np.sqrt(len(losses)))
        assert config['total_examples'] == 8192 and config['model'] == '2d' and config['sigma'] == 1
        assert np.isclose(mean, report['mean_final_loss'])
        rows.append(dict(batch=config['batch_size'], lr=config['learning_rate'],
                         loss=mean, se=se, seed=config['seed'], source=str(directory/f'task_{i:02d}.npz')))
    return rows


def load_rows(directory, *, source_only=False):
    rows = load_directory(directory, source_only=source_only)
    rows += load_directory(EXTENSIONS[directory.name], source_only=source_only)
    optimizer = 'adam' if directory == SOURCES[0][1] else 'rmsprop'
    # Sigma=1 is shared by P3(b) and P3(c). Include the four small LRs
    # and eight local refinements, using recorded manifests rather than job IDs.
    for group in ('p3c', 'p3c_refined'):
        filename = 'grid_jobs.json' if group == 'p3c' else 'jobs.json'
        jobs = json.loads((ROOT/'data'/group/filename).read_text())
        added = Path(jobs[f'sigma1_{optimizer}']['output_dir'])
        rows += load_directory(added, source_only=source_only)
    assert len({(r['batch'], r['lr']) for r in rows}) == len(rows)
    assert len(rows) == 21 * (7 if source_only else 10)
    return rows


def source_fit(directory):
    # Compute and persist the source prediction before reading held-out data.
    rows = load_rows(directory, source_only=True)
    best = [min((r for r in rows if r['batch']==b), key=lambda r:r['loss']) for b in BATCHES[:7]]
    x, y = np.log([r['batch'] for r in best]), np.log([r['lr'] for r in best])
    p, a = np.polyfit(x, y, 1)
    r2 = 1-np.sum((y-(a+p*x))**2)/np.sum((y-y.mean())**2)
    fit = dict(n_points=7, batch_sizes=BATCHES[:7], selected_lrs=[r['lr'] for r in best],
               intercept=float(a), slope=float(p), coefficient=float(np.exp(a)),
               r_squared=float(r2), predicted_lr_256=float(np.exp(a)*256**p),
               coordinates='natural logs of batch size and best tested learning rate')
    path = directory/'source_power_law_refined_grid.json'
    if path.exists():
        assert json.loads(path.read_text()) == fit
    else:
        path.write_text(json.dumps(fit, indent=2)+'\n')
    return fit


def main():
    fits = [source_fit(directory) for _, directory in SOURCES]
    apply_style()
    colors = plt.get_cmap('viridis')([*np.linspace(.12,.88,7), .92,.96,1.])
    fig = plt.figure(figsize=(10.5, 8.5))
    fig.suptitle('P3.1(b): adaptive optimizers on the noisy quadratic model', y=.985,
                 fontsize=12, fontweight='bold')
    fig.text(.5,.95, r'$H=\mathrm{diag}(1,10)$; $N=8192$; 512 trajectories per setting; $\beta_2=0.95$, $\epsilon=10^{-8}$.',
             ha='center', fontsize=8.5)
    panel_rows = []
    for row, ((name, directory), fit) in enumerate(zip(SOURCES, fits)):
        rows = load_rows(directory)
        assert len(rows) == 210
        bottom = .62-row*.44
        axes = [fig.add_axes([left,bottom,width,.23]) for left,width in ((.065,.29),(.43,.24),(.745,.24))]
        panel_rows.append(axes)
        best = []
        handles = []
        for b, color, marker in zip(BATCHES, colors, MARKERS):
            group = sorted((r for r in rows if r['batch']==b), key=lambda r:r['lr'])
            chosen = min(group, key=lambda r:r['loss'])
            best.append(chosen)
            axes[0].errorbar([r['lr'] for r in group], [r['loss'] for r in group],
                             yerr=[r['se'] for r in group], color=color, marker=marker,
                             markersize=3.2, linewidth=.8, elinewidth=.7, capsize=1.5)
            axes[1].errorbar(b, chosen['loss'], yerr=chosen['se'], fmt=marker,
                             color=color, markersize=4.5, capsize=2)
            axes[2].scatter(b, chosen['lr'], color=color, marker=marker, s=25, zorder=3)
            handles.append(Line2D([],[],color=color,marker=marker,linestyle='none',markersize=4,label=f'$B={b}$'))
        axes[0].set(xscale='log',yscale='log',xlabel=r'Learning rate $\eta$ (log scale)',ylabel='Mean final loss (log scale)')
        axes[1].set(xscale='log',yscale='log',xlabel=r'Batch size $B$ (log scale)',ylabel='Best measured loss (log scale)')
        axes[2].set(xscale='log',yscale='log',xlabel=r'Batch size $B$ (log scale)',ylabel=r'Best tested LR $\eta$ (log scale)')
        for ax in axes[1:]:
            ax.set_xticks(BATCHES,[str(b) for b in BATCHES])
            ax.tick_params(axis='x',labelsize=7)
            ax.set_xlim(.7,600)
        for ax in axes:
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(which='major',alpha=.15,linewidth=.5)
        for j,title in enumerate(('LR sweep','Best of 21 tested LRs','Best learning rate')):
            axes[j].set_title(f'({chr(97+row*3+j)}) {name}: {title}',loc='left',fontweight='bold',fontsize=9)
        for limits, style in (((1,64),'-'),((64,512),'--')):
            x = np.geomspace(*limits,200)
            axes[2].plot(x,fit['coefficient']*x**fit['slope'],color='#333333',linestyle=style,linewidth=1.5)
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,bottom+.30),ncol=10,
                   columnspacing=1.1,handletextpad=.3)
        fig.text(.065,bottom-.075,
                 f'{name}: PyTorch Adam with '+(r'$\beta_1=0.9$.' if name=='Adam' else r'$\beta_1=0$ (assignment definition).')+'\n'
                 'Loss bars: ±1 standard error; lines connect tested LRs only.\n'
                 'Loss errors exclude LR-selection uncertainty; optima are grid-limited.\n'
                 '21 LRs per batch: $10^{-6}$ to $1$, refined near each minimum.',
                 fontsize=8,va='top',linespacing=1.3)
        fig.text(.745,bottom-.075,
                 rf'$\ln\eta={fit["intercept"]:.4f}+{fit["slope"]:.4f}\ln B$'+'\n'
                 rf'$\eta={fit["coefficient"]:.3g} B^{{{fit["slope"]:.4f}}}$; $R^2={fit["r_squared"]:.4f}$'+'\n'
                 'Fit: $B\leq64$; dashed: held-out extrapolation.\n'
                 rf'Predicted $\eta(256)={fit["predicted_lr_256"]:.4g}$.',
                 fontsize=8,va='top',linespacing=1.3)
        (directory/'plot_summary_refined.json').write_text(json.dumps(dict(rows=rows,best_tested=best,fit=fit),indent=2)+'\n')
    for col in range(3):
        lo = min(axes[col].get_ylim()[0] for axes in panel_rows)
        hi = max(axes[col].get_ylim()[1] for axes in panel_rows)
        for axes in panel_rows:
            axes[col].set_ylim(lo, hi)
    for ext in ('png','pdf'):
        path = plot_path(3,f'p31b_adam_rmsprop_lr_sweeps.{ext}')
        fig.savefig(path,dpi=300,bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
