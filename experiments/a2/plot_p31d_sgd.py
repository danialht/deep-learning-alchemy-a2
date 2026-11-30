"""Two side-by-side P3.1(d) SGD momentum LR sweeps."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from experiments.a2.p31d_sgd import DATA, CONFIGURATIONS, load_rows, save
from experiments.a2.plot_style import apply_style, COLORS
from experiments.a2.plot_paths import plot_path


def math_number(value, precision=2):
    text=f'{value:.{precision}g}'
    if 'e' in text:
        mantissa,exponent=text.split('e')
        return rf'{mantissa}\times10^{{{int(exponent)}}}'
    return text


def main():
    apply_style()
    fig,axes=plt.subplots(1,2,figsize=(8,5.5),sharey=True)
    fig.subplots_adjust(left=.09,right=.985,top=.79,bottom=.43,wspace=.18)
    records=[]
    sample_counts=set()
    omitted_count=0
    for batch,mu in CONFIGURATIONS:
        index=0 if batch==16 else 1
        ax=axes[index]
        rows=load_rows(batch,mu)
        all_rows=rows
        omitted=[r for r in rows if batch==256 and mu==0 and r['loss']>1e6]
        rows=[r for r in rows if r not in omitted]
        omitted_count+=len(omitted)
        color=COLORS[0] if mu==0 else COLORS[1]
        best=min(rows,key=lambda r:r['loss'])
        sample_counts.update(r.get('samples',512) for r in rows)
        ax.plot([r['lr'] for r in rows],[r['loss'] for r in rows],color=color,lw=1.2)
        for phase,marker in (('coarse','o'),('local','D')):
            group=[r for r in rows if r['phase']==phase]
            x,y=[r['lr'] for r in group],[r['loss'] for r in group]
            ax.plot(x,y,ls='none',marker=marker,color=color,ms=2.5,zorder=3)
            # Keep true SE lengths, but draw caps above markers for visibility.
            ax.errorbar(x,y,yerr=[r['se'] for r in group],fmt='none',
                ecolor='#333333',capsize=3.5,capthick=1.1,elinewidth=1.1,zorder=4)
        ax.set(xscale='log',yscale='log',xlabel=r'Learning rate $\eta$ (log scale)')
        extended=batch==256
        ax.set_xticks([1e-4,1e-3,1e-2,.1,1.] if extended else [1e-4,1e-3,1e-2,.1])
        ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(which='major',alpha=.15,lw=.5)
        ax.set_title(rf'({chr(97+index)}) $B={batch}$',loc='left',fontweight='bold')
        boundary=best['lr'] in (min(r['lr'] for r in rows),max(r['lr'] for r in rows))
        report=(rf'$\mu={mu:g}$: best tested $\eta={best["lr"]:.4g}$'+'\n'
                +rf'$L={math_number(best["loss"],4)}\pm{math_number(best["se"])}$ (1 SE)')
        fig.text(ax.get_position().x0,.33 if mu==0 else .25,report,color=color,fontsize=8,va='top',linespacing=1.3)
        records.append(dict(batch=batch,momentum=mu,rows=all_rows,omitted_from_plot=omitted,best_tested=best,boundary_minimum=boundary))
    axes[0].set_ylabel('Mean final loss (log scale)')
    comparable=axes
    limits=[ax.get_ylim() for ax in comparable]
    for ax in comparable:
        ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
    for i in (1,): axes[i].tick_params(labelleft=False)
    fig.suptitle('P3.1(d): SGD momentum and learning-rate tuning',fontsize=12,fontweight='bold',y=.99)
    handles=[Line2D([],[],color=COLORS[0],lw=1.5,label=r'$\mu=0$'),
             Line2D([],[],color=COLORS[1],lw=1.5,label=r'$\mu=0.9$'),
             Line2D([],[],color='#333333',marker='o',ls='none',ms=2.5,label='Coarse grid'),
             Line2D([],[],color='#333333',marker='D',ls='none',ms=2.5,label='Local refinement')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.91),ncol=4)
    assert len(sample_counts)==1
    samples=next(iter(sample_counts))
    extra=(f'\nPanel (b), $\\mu=0$: omitted {omitted_count} divergent points at '+r'$\eta=0.2512,\,0.3162,\,1$; all measurements are retained.' if omitted_count else '')
    fig.text(.09,.15,
        r'$s_0=0$, $s_{t+1}=\mu s_t+g_t$, $w_{t+1}=w_t-\eta s_{t+1}$; $H=\mathrm{diag}(1,10)$; $N=8192$.'+'\n'
        r'Noise covariance $I_2/B$; coarse spacing $\Delta\log_{10}\eta=0.5$; local spacing $0.1$.'+'\n'
        rf'{samples} independent trajectories per LR; dark bars: $\pm1$ SE of mean final loss.'+'\n'
        r'Lines connect tested LRs. Minima are grid-limited; bars exclude LR-selection uncertainty.'+extra,
        fontsize=8,va='top',linespacing=1.3)
    save(DATA/'plot_summary.json',dict(model='2d',sigma=1,samples=samples,total_examples=8192,
        metric='mean final loss',uncertainty='one Monte Carlo standard error; excludes LR selection',configurations=records))
    for ext in ('png','pdf'):
        path=plot_path(3,f'p31d_sgd_momentum_lr_sweeps.{ext}')
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)


if __name__=='__main__':main()
