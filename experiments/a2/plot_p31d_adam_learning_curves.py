"""Saved learning curves for tuned Adam versus its tuned no-momentum baseline."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
from experiments.a2.p31d_adam import DATA, BETAS, BATCHES, load_rows, save
from experiments.a2.plot_style import apply_style, COLORS, CHARCOAL
from experiments.a2.plot_paths import plot_path


def history(row,batch):
    curves=[]
    expected=np.arange(8192//batch+1)
    for path in row['sources']:
        with np.load(path) as raw:
            np.testing.assert_array_equal(raw['optimizer_updates'],expected)
            curves.append(raw['mean_loss_history'])
    curves=np.asarray(curves)
    assert curves.shape==(8,len(expected)) and np.isfinite(curves).all()
    mean=curves.mean(axis=0)
    np.testing.assert_allclose(mean[-1],row['loss'],rtol=1e-12)
    return expected*batch,mean,curves.std(axis=0,ddof=1)/np.sqrt(len(curves))


def main():
    apply_style()
    fig,axes=plt.subplots(1,2,figsize=(7,5.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.98,top=.77,bottom=.40,wspace=.18)
    records=[]
    for i,(ax,batch) in enumerate(zip(axes,BATCHES)):
        candidates=[(beta,min(load_rows(beta,batch),key=lambda r:r['loss'])) for beta in BETAS]
        beta,best=min(candidates,key=lambda pair:pair[1]['loss'])
        baseline=candidates[0][1]
        for label,row,color,width,marker in (
            ('No momentum',baseline,CHARCOAL,2.5,'s'),
            ('Best overall',best,COLORS[0],1.4,'o')):
            examples,mean,se=history(row,batch)
            # The B=256 selections are identical: draw one band, with both line encodings.
            if label=='No momentum' or beta!=0:
                ax.fill_between(examples,np.maximum(mean-se,np.finfo(float).tiny),mean+se,color=color,alpha=.13,lw=0)
            ax.plot(examples,mean,color=color,lw=width)
            ax.plot(examples[-1],mean[-1],marker=marker,color=color,ms=4,clip_on=False)
        ax.set(xlabel='Training examples processed',yscale='log')
        ax.set_xticks([0,2048,4096,6144,8192])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(alpha=.15,lw=.5)
        ax.set_title(rf'({chr(97+i)}) $B={batch}$ ({8192//batch} updates)',loc='left',fontweight='bold')
        x=ax.get_position().x0
        fig.text(x,.30,rf'Best: $\beta_1={beta:g}$, $\eta={best["lr"]:.4g}$; $L={best["loss"]:.4g}$.',color=COLORS[0],fontsize=8,va='top')
        fig.text(x,.255,rf'No momentum: $\eta={baseline["lr"]:.4g}$; $L={baseline["loss"]:.4g}$.',color=CHARCOAL,fontsize=8,va='top')
        note=('Selections are identical; curves coincide.' if beta==0 else
              r'$\beta_1=0.95$ and $0.97$ are within sampling uncertainty.')
        fig.text(x,.21,note,fontsize=8,va='top')
        records.append(dict(batch=batch,best_beta1=beta,best=best,baseline=baseline,
            curves_identical=beta==0,examples_processed=examples.tolist()))
    axes[0].set_ylabel('Mean quadratic loss (log scale)')
    fig.suptitle(r'P3.1(d): Tuned Adam learning curves ($\beta_2=0.95$)',fontsize=12,fontweight='bold',y=.99)
    fig.legend(handles=[Line2D([],[],color=COLORS[0],lw=1.4,marker='o',ms=4,label='Best overall'),
        Line2D([],[],color=CHARCOAL,lw=2.5,marker='s',ms=4,label=r'Best no momentum ($\beta_1=0$)')],
        ncol=2,loc='upper center',bbox_to_anchor=(.54,.91))
    fig.text(.10,.14,
        r'$H=\mathrm{diag}(1,10)$; noise covariance $I_2/B$; 8192 examples; 4096 trajectories per setting.'+'\n'+
        r'Selections minimize measured final loss over the tested LR and $\beta_1$ grids.'+'\n'+
        r'Unsmoothed means; bands: $\pm1$ SE across eight independent 512-trajectory means.'+'\n'+
        r'Curves reuse the tuning runs; bands exclude hyperparameter-selection uncertainty.',
        fontsize=8,va='top',linespacing=1.3)
    save(DATA/'learning_curves_summary.json',dict(beta2=.95,samples=4096,model='2d',sigma=1,
        metric='mean quadratic loss at each optimizer update',selection='minimum measured final loss',
        uncertainty='one SE across eight independent 512-trajectory means; excludes selection',configurations=records))
    for ext in ('png','pdf'):
        path=plot_path(3,f'p31d_adam_learning_curves.{ext}')
        fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)

if __name__=='__main__': main()
