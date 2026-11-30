"""Best tested Adam learning rate and corresponding loss versus beta1."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from experiments.a2.p31d_adam import DATA, BETAS, BATCHES, load_rows, save
from experiments.a2.plot_style import apply_style
from experiments.a2.plot_paths import plot_path


def main():
    apply_style()
    fig,axes=plt.subplots(1,2,figsize=(7,4.6))
    fig.subplots_adjust(left=.10,right=.985,bottom=.36,top=.77,wspace=.34)
    colors=plt.get_cmap('viridis')([.25,.65])
    positions=list(range(len(BETAS)))
    records=[]
    for batch,color,marker in zip(BATCHES,colors,('o','D')):
        selected=[]
        for beta in BETAS:
            rows=load_rows(beta,batch)
            best=min(rows,key=lambda r:r['loss'])
            selected.append(best)
            records.append(dict(batch=batch,beta1=beta,best_tested=best,
                tested_learning_rates=[r['lr'] for r in rows],
                boundary_minimum=best['lr'] in (rows[0]['lr'],rows[-1]['lr'])))
        axes[0].plot(positions,[r['lr'] for r in selected],color=color,marker=marker,ms=4)
        axes[1].errorbar(positions,[r['loss'] for r in selected],
            yerr=[r['se'] for r in selected],color=color,marker=marker,ms=4,
            capsize=3,elinewidth=1,capthick=1)
        winner=min(zip(BETAS,selected),key=lambda item:item[1]['loss'])
        fig.text(.10,.27 if batch==16 else .22,
            rf'$B={batch}$: lowest measured loss at $\beta_1={winner[0]:g}$, $\eta={winner[1]["lr"]:.4g}$ ($L={winner[1]["loss"]:.4g}$).',
            color=color,fontsize=8,va='top')
    for ax in axes:
        ax.set_xticks(positions,[f'{beta:g}' for beta in BETAS])
        ax.set_xlabel(r'$\beta_1$ (tested settings)')
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(which='major',alpha=.15,lw=.5)
        ax.margins(x=.08)
    axes[0].set_ylabel(r'Tuned learning rate $\eta^*$ (log scale)')
    axes[1].set_ylabel('Mean final loss at tuned LR (log scale)')
    axes[0].set_title('(a) Tuned learning rate',loc='left',fontweight='bold')
    axes[1].set_title('(b) Loss after LR tuning',loc='left',fontweight='bold')
    handles=[Line2D([],[],color=c,marker=m,label=rf'$B={b}$',ms=4)
             for b,c,m in zip(BATCHES,colors,('o','D'))]
    fig.legend(handles=handles,ncol=2,loc='upper center',bbox_to_anchor=(.54,.91))
    fig.suptitle(r'P3.1(d): Adam after learning-rate tuning ($\beta_2=0.95$)',
                 fontsize=12,fontweight='bold',y=.99)
    fig.text(.10,.15,
        r'$H=\mathrm{diag}(1,10)$; noise covariance $I_2/B$; $N=8192$; 4096 trajectories per LR.'+'\n'+
        r'$\eta^*$ minimizes measured mean final loss over the coarse and refined LR grids.'+'\n'+
        r'Loss bars: $\pm1$ SE; LR-selection uncertainty is not included. No LR error bars estimated.'+'\n'+
        r'$\beta_1$ settings are equally spaced; lines connect measurements, not fitted curves.',
        fontsize=8,va='top',linespacing=1.3)
    save(DATA/'tuned_vs_beta1_summary.json',dict(beta2=.95,model='2d',sigma=1,total_examples=8192,
        samples=4096,metric='mean final loss at minimum-mean-final-loss tested LR',
        uncertainty='one Monte Carlo standard error; excludes LR selection',
        x_axis='categorical beta1 settings, equally spaced',configurations=records))
    for ext in ('png','pdf'):
        path=plot_path(3,f'p31d_adam_tuned_vs_beta1.{ext}')
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)

if __name__=='__main__': main()
