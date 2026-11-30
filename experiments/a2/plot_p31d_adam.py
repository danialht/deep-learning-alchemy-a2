"""Adam beta1 sweep panels comparing small and large batches."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from experiments.a2.p31d_adam import DATA, BETAS, BATCHES, load_rows, save, read
from experiments.a2.plot_p31d_sgd import math_number
from experiments.a2.plot_style import apply_style
from experiments.a2.plot_paths import plot_path


def main():
    apply_style()
    fig,axes=plt.subplots(1,len(BETAS),figsize=(3*len(BETAS),5),sharey=True)
    fig.subplots_adjust(left=.055,right=.985,top=.77,bottom=.43,wspace=.23)
    colors=plt.get_cmap('viridis')([.25,.65])
    records=[]
    limits=read(DATA/'extension_plot_limits.json')['ylim'] if (DATA/'extension_active.json').exists() else None
    omitted_count=0
    for index,(ax,beta) in enumerate(zip(axes,BETAS)):
        for j,(batch,color) in enumerate(zip(BATCHES,colors)):
            rows=load_rows(beta,batch)
            best=min(rows,key=lambda r:r['loss'])
            boundary=best['lr'] in (rows[0]['lr'],rows[-1]['lr'])
            omitted=[r for r in rows if limits and r['loss']>limits[1]]
            omitted_count+=len(omitted)
            ax.plot([r['lr'] for r in rows],[float('nan') if r in omitted else r['loss'] for r in rows],color=color,lw=1.2)
            for phase,marker in (('coarse','o'),('local','D')):
                group=[r for r in rows if r['phase']==phase and r not in omitted]
                ax.errorbar([r['lr'] for r in group],[r['loss'] for r in group],
                    yerr=[r['se'] for r in group],fmt=marker,ls='none',color=color,
                    ms=3,capsize=2.5,elinewidth=1,capthick=1)
            report=(rf'$B={batch}$: best tested $\eta={best["lr"]:.4g}$'+'\n'+
                    rf'$L={math_number(best["loss"],4)}\pm{math_number(best["se"])}$ (1 SE)')
            if boundary: report+='\nMinimum at sweep boundary.'
            fig.text(ax.get_position().x0,.32-j*.10,report,color=color,fontsize=8,va='top',linespacing=1.2)
            records.append(dict(beta1=beta,batch=batch,rows=rows,omitted_from_plot=omitted,best_tested=best,boundary_minimum=boundary))
        ax.set(xscale='log',yscale='log',xlabel=r'Learning rate $\eta$ (log scale)')
        ax.set_xticks([1e-4,1e-3,1e-2,.1,1.] if limits and beta in (0.,.9) else [1e-4,1e-3,1e-2,.1])
        ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(alpha=.15,lw=.5)
        ax.set_title(rf'({chr(97+index)}) $\beta_1={beta:g}$',loc='left',fontweight='bold')
    if limits: axes[0].set_ylim(*limits)
    axes[0].set_ylabel('Mean final loss (log scale)')
    handles=[Line2D([],[],color=c,lw=1.5,label=rf'$B={b}$') for b,c in zip(BATCHES,colors)]
    handles += [Line2D([],[],color='#333333',marker=m,ls='none',ms=3,label=l)
                for m,l in (('o','Coarse grid'),('D','Local refinement'))]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.52,.92))
    fig.suptitle(r'P3.1(d): Adam momentum and learning-rate tuning ($\beta_2=0.95$)',fontsize=12,fontweight='bold',y=.99)
    extra=(f'\n{omitted_count} points above the original loss-axis limit ({limits[1]:.3g}) are omitted; raw measurements are retained.' if omitted_count else '')
    fig.text(.055,.10,
        r'$H=\mathrm{diag}(1,10)$; noise covariance $I_2/B$; $N=8192$; bias-corrected Adam, $\epsilon=10^{-8}$.'+'\n'+
        r'4096 independent trajectories per LR; bars: $\pm1$ SE of mean final loss, excluding LR-selection uncertainty.'+'\n'+
        r'Coarse spacing: $\Delta\log_{10}\eta=0.5$; local spacing: $0.1$; lines connect tested LRs. Minima are grid-limited.'+extra,fontsize=8,va='top',linespacing=1.3)
    save(DATA/'plot_summary.json',dict(model='2d',sigma=1,beta2=.95,samples=4096,total_examples=8192,
        ylim=list(axes[0].get_ylim()),metric='mean final loss',uncertainty='one Monte Carlo standard error; excludes LR selection',configurations=records))
    for ext in ('png','pdf'):
        path=plot_path(3,f'p31d_adam_momentum_lr_sweeps.{ext}')
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)

if __name__=='__main__': main()
