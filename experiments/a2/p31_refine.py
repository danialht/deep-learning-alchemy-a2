"""Refine P3c LR minima on separate CPU sweeps; retain original source fits."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.a2.p31_noise_sweep import DATA as ORIGINAL, SIGMAS, BATCHES, LRS, key, load_rows
from experiments.a2.p31_sgd_sweep import submit

DATA = ORIGINAL.parent / 'p3c_refined'


def plan():
    DATA.mkdir(exist_ok=True)
    path = DATA/'plan.json'
    if path.exists():
        return json.loads(path.read_text())
    groups = {}
    for sigma in SIGMAS:
        for optimizer in ('adam', 'rmsprop'):
            source = ORIGINAL/f'{key(sigma,optimizer)}_summary.json'
            summary = json.loads(source.read_text())
            grids = {}
            for best in summary['best_tested']:
                index = list(LRS).index(best['lr'])
                if index in (0, len(LRS)-1):
                    raise ValueError('Cannot bracket a boundary optimum')
                rates = [*np.geomspace(LRS[index-1], LRS[index], 6)[1:-1],
                         *np.geomspace(LRS[index], LRS[index+1], 6)[1:-1]]
                assert len(rates) == 8 and len(set(rates)) == 8
                assert not any(np.isclose(rate, old, rtol=1e-10, atol=0) for rate in rates for old in LRS)
                grids[str(best['batch'])] = rates
            groups[key(sigma,optimizer)] = dict(sigma=sigma, optimizer=optimizer,
                learning_rates_by_batch=grids, source=str(source))
    path.write_text(json.dumps(groups, indent=2)+'\n')
    return groups


def launch():
    groups = plan()
    path = DATA/'jobs.json'
    jobs = json.loads(path.read_text()) if path.exists() else {}
    for name, group in groups.items():
        if name in jobs:
            continue
        jobs[name] = submit(execute=True, partition='mit_normal,mit_preemptable',
            batches=BATCHES, optimizer=group['optimizer'], sigma=group['sigma'],
            learning_rates_by_batch={int(b): rates for b,rates in group['learning_rates_by_batch'].items()},
            output_group='p3c_refined', settings_per_task=8, max_parallel=10, exclude_nodes=('node1305',))
        path.write_text(json.dumps(jobs, indent=2)+'\n')


def refined_rows(sigma, optimizer):
    rows = load_rows(sigma, optimizer)
    jobs = json.loads((DATA/'jobs.json').read_text())
    directory = Path(jobs[key(sigma,optimizer)]['output_dir'])
    configs = json.loads((directory/'manifest.json').read_text())['configs']
    for i, config in enumerate(configs):
        report = json.loads((directory/f'task_{i:02d}.json').read_text())
        assert report['status'] == 'finite'
        with np.load(directory/f'task_{i:02d}.npz') as raw:
            losses = raw['final_losses']
            assert losses.shape == (512,) and np.isfinite(losses).all()
            loss, se = float(losses.mean()), float(losses.std(ddof=1)/np.sqrt(512))
        rows.append(dict(batch=config['batch_size'],lr=config['learning_rate'],loss=loss,se=se,
                         source=str(directory/f'task_{i:02d}.npz'),seed=config['seed']))
    assert len(rows) == 210 and len({(r['batch'],r['lr']) for r in rows}) == 210
    return rows


def plot(*, data=DATA, row_loader=refined_rows, output_dir=None, model='2d', fit_provider=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator
    from experiments.a2.plot_paths import plot_path
    from experiments.a2.plot_style import apply_style
    from experiments.a2.plot_p31c_exponents import main as plot_exponents, slope_standard_error
    def output(filename):
        if output_dir is None:
            return plot_path(3,filename)
        output_dir.mkdir(parents=True,exist_ok=True)
        return output_dir/filename
    apply_style()
    colors = plt.get_cmap('viridis')([*np.linspace(.12,.88,7),.92,.96,1.])
    markers = ('o','s','^','D','v','P','X','<','>','h')
    for sigma in SIGMAS:
        fig, axes = plt.subplots(2,2,figsize=(7,8))
        fig.subplots_adjust(left=.10,right=.98,top=.85,bottom=.19,hspace=1.35,wspace=.36)
        label = '1D' if model == 'scalar' else '2D'
        fig.suptitle(rf'P3.1(c): {label} LR sweep, $\sigma={sigma}$',fontsize=12,fontweight='bold')
        for row, optimizer in enumerate(('adam','rmsprop')):
            rows = row_loader(sigma,optimizer)
            best = []
            for batch,color,marker in zip(BATCHES,colors,markers):
                group = sorted((r for r in rows if r['batch']==batch),key=lambda r:r['lr'])
                best.append(min(group,key=lambda r:r['loss']))
                axes[row,0].errorbar([r['lr'] for r in group],[r['loss'] for r in group],
                    yerr=[r['se'] for r in group],marker=marker,ls='-',color=color,ms=2,lw=.7,capsize=1)
                axes[row,1].scatter(batch,best[-1]['lr'],color=color,marker=marker,s=20)
            source = best[:7]
            x,y = np.log([r['batch'] for r in source]),np.log([r['lr'] for r in source])
            slope,intercept = np.polyfit(x,y,1)
            r2 = float(1-np.sum((y-intercept-slope*x)**2)/np.sum((y-y.mean())**2))
            fit = dict(sigma=sigma,optimizer=optimizer,n_points=7,batch_sizes=list(BATCHES[:7]),
                source_optima=source,slope=float(slope),intercept=float(intercept),
                coefficient=float(np.exp(intercept)),r_squared=r2,coordinates='natural logarithms')
            if fit_provider is not None:
                fit = fit_provider(sigma,optimizer)
                assert np.allclose([slope,intercept],[fit['slope'],fit['intercept']])
            else:
                (data/f'{key(sigma,optimizer)}_source_fit.json').write_text(json.dumps(fit,indent=2)+'\n')
            se = slope_standard_error(fit)
            reported_fit = dict(fit, slope_standard_error=se,
                                uncertainty='Conditional OLS; excludes LR-selection uncertainty')
            (data/f'{key(sigma,optimizer)}_summary.json').write_text(json.dumps(dict(fit=reported_fit,rows=rows,best_tested=best),indent=2)+'\n')
            for bounds,style in (((1,64),'-'),((64,512),'--')):
                b=np.geomspace(*bounds,100)
                axes[row,1].plot(b,np.exp(intercept)*b**slope,color='#333333',ls=style)
            for col,ax in enumerate(axes[row]):
                ax.set(xscale='log',yscale='log',xlabel=(r'Learning rate $\eta$ (log scale)' if col==0 else r'Batch size $B$ (log scale)'),
                    ylabel=('Mean final loss (log scale)' if col==0 else r'Best tested LR $\eta$ (log scale)'))
                ax.grid(alpha=.15);ax.xaxis.set_minor_locator(NullLocator())
                ax.set_title(('Adam' if optimizer=='adam' else 'RMSProp')+(': LR sweep' if col==0 else ': optimal LR'),loc='left',fontweight='bold')
            axes[row,1].set_xticks(BATCHES,[str(b) for b in BATCHES])
            axes[row,1].tick_params(axis='x',labelsize=7)
            bottom=axes[row,0].get_position().y0
            fig.legend(handles=[Line2D([],[],color=c,marker=m,ls='none',ms=3,label=str(b)) for b,c,m in zip(BATCHES,colors,markers)],
                loc='lower center',bbox_to_anchor=(.54,axes[row,0].get_position().y1+.03),ncol=10,columnspacing=.9,handletextpad=.3,title='Batch size')
            sampling='21 LRs per batch; 512 trajectories per setting.'
            counts={r.get('samples',512) for r in rows}
            larger=sorted({(r['batch'],r.get('samples',512)) for r in rows if r.get('samples',512)>512})
            if len(counts)==1 and next(iter(counts))>512:
                n=next(iter(counts))
                sampling=f'21 LRs per batch; {n} trajectories per LR ({n//512} × 512).'
            elif larger:
                sampling='21 LRs per batch; normally 512 trajectories per setting.'
                sampling+='\n'+', '.join(f'$B={b}$: {n} trajectories ({n//512} × 512)' for b,n in larger)+'.'
            fig.text(.10,bottom-.075,sampling+'\nBars: ±1 standard error of final loss.\nLines connect tested LRs; minima are grid-limited.',fontsize=8,va='top')
            fig.text(.61,bottom-.075,rf'$\ln\eta={intercept:.4f}+({slope:.3f}\pm{se:.3f})\ln B$'+'\n'+rf'$\eta={np.exp(intercept):.3g}B^{{{slope:.4f}}}$; $R^2={r2:.4f}$'+'\n±1 OLS SE; fit $B\leq64$; dashed: extrapolation.',fontsize=8,va='top')
        for column in range(2):
            limits = [ax.get_ylim() for ax in axes[:,column]]
            for ax in axes[:,column]:
                ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
        context = (r'$f(w)=w^2/2$; $w_0\sim\mathcal{N}(0,2)$; noise variance $\sigma^2/B$; $N=8192$.'
                   if model=='scalar' else r'$H=\mathrm{diag}(1,10)$; noise covariance $\sigma^2I/B$; $N=8192$.')
        fig.text(.10,.025,context+' Eight new LRs bracket each original minimum.',fontsize=8)
        for ext in ('png','pdf'):
            path=output(f'p31c_sigma{sigma}.{ext}');fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
        plt.close(fig)
    plot_exponents(data=data, grid_size=21, output_dir=output_dir, model=model)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','submit','plot'))
    args=parser.parse_args()
    if args.action=='plan':
        groups=plan();print(f'{len(groups)} groups, 640 new settings; plan: {DATA / "plan.json"}')
    elif args.action=='submit': launch()
    else: plot()
