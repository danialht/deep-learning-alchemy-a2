"""Scalar sweep figures, prediction checks, and comparison with 2D curvature."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from experiments.a2.p31_scalar.sweep import DATA, PLOTS, ROOT, METHODS, SIGMAS, key, read, save, load_rows, rows_for, fit_source
from experiments.a2.p31_refine import plot as sweep_figures
from experiments.a2.plot_style import apply_style, COLORS
from experiments.a2.plot_p31c_exponents import slope_standard_error


def export(fig, name):
    PLOTS.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        path=PLOTS/f'{name}.{ext}'
        fig.savefig(path,dpi=300,bbox_inches='tight')
        print(path)
    plt.close(fig)


def prediction_tests():
    jobs=read(DATA/'prediction_jobs.json')
    records=[]
    fig,axes=plt.subplots(1,2,figsize=(7,4.7))
    fig.subplots_adjust(left=.10,right=.98,top=.79,bottom=.32,wspace=.4)
    for i,optimizer in enumerate(METHODS):
        group=[]
        for sigma in SIGMAS:
            fit=fit_source(sigma,optimizer)
            if sigma==100 and (DATA/'sigma100_4096/active.json').exists():
                from experiments.a2.p31_scalar.precision import prediction_result
                tested=prediction_result(optimizer)
            else:
                tested=rows_for(jobs[key(sigma,optimizer)])[0]
            assert tested['batch']==256 and np.isclose(tested['lr'],fit['predicted_lr_256'])
            grid=min((r for r in load_rows(sigma,optimizer) if r['batch']==256),key=lambda r:r['loss'])
            gap=tested['loss']-grid['loss']
            se=float(np.hypot(tested['se'],grid['se']))
            result=dict(sigma=sigma,optimizer=optimizer,prediction=tested,grid_best=grid,
                        gap=gap,gap_se=se,fit=fit)
            group.append(result);records.append(result)
        name='Adam' if optimizer=='adam' else 'RMSProp'
        marker='o' if i==0 else 's'
        for field,filled in (('grid_best',True),('prediction',False)):
            axes[0].errorbar(SIGMAS,[r[field]['loss'] for r in group],
                yerr=[r[field]['se'] for r in group],fmt=marker,ms=5,capsize=2,
                color=COLORS[i],mfc=COLORS[i] if filled else 'white',label=f'{name}: '+('tuned' if filled else 'predicted LR'))
        axes[1].errorbar(SIGMAS,[r['gap'] for r in group],yerr=[r['gap_se'] for r in group],
            fmt=marker,ms=5,capsize=2,color=COLORS[i])
    for ax in axes:
        ax.set_xscale('log');ax.set_xticks(SIGMAS,[str(s) for s in SIGMAS])
        ax.xaxis.set_minor_locator(NullLocator());ax.set_xlabel(r'Noise scale $\sigma$ (log scale)');ax.grid(alpha=.15)
    axes[0].set_yscale('log');axes[0].set_ylabel('Mean final loss (log scale)')
    axes[0].set_title('(a) Loss at $B=256$',loc='left',fontweight='bold')
    axes[1].set_ylabel(r'$L_{\mathrm{pred}}-L_{\mathrm{tuned}}$')
    axes[1].set_title('(b) Prediction loss gap',loc='left',fontweight='bold');axes[1].axhline(0,color='#333333',lw=.8)
    fig.suptitle('P3.1(c): 1D tests of predicted learning rates',fontsize=12,fontweight='bold',y=.98)
    handles=[Line2D([],[],marker='o',ls='none',color=COLORS[0],label='Adam'),
             Line2D([],[],marker='s',ls='none',color=COLORS[1],label='RMSProp'),
             Line2D([],[],marker='o',ls='none',color='#333333',label='Tuned LR'),
             Line2D([],[],marker='o',ls='none',color='#333333',mfc='white',label='Predicted LR')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.91),ncol=4)
    sampling=('4096 trajectories/LR at $\sigma=100$; otherwise 512.'
              if (DATA/'sigma100_4096/active.json').exists() else '512 trajectories per setting.')
    fig.text(.10,.20,'Source fits use $B=1$–$64$; predicted LRs are tested in independent $B=256$ runs.\n'
        'Tuned loss is the minimum over 21 LRs; '+sampling+'\n'
        'Bars: ±1 standard error; gap errors combine independent-run errors in quadrature.\n'
        'Errors exclude LR-selection uncertainty; negative gaps can occur with a finite LR grid.\n'
        r'$f(w)=w^2/2$; $w_0\sim\mathcal{N}(0,2)$; gradient-noise variance $\sigma^2/B$; $N=8192$.',fontsize=8,va='top',linespacing=1.3)
    save(DATA/'prediction_comparison.json',records)
    export(fig,'p31c_prediction_tests')


def curvature_comparison():
    fig,axes=plt.subplots(1,2,figsize=(7,5.6),sharey=True)
    fig.subplots_adjust(left=.10,right=.98,top=.78,bottom=.36,wspace=.25)
    records=[]
    for i,optimizer in enumerate(METHODS):
        ax=axes[i]
        for model,folder,color,marker in (('1D',DATA,COLORS[0],'o'),('2D',ROOT/'data/p3c_refined',COLORS[1],'s')):
            fits=[read(folder/f'{key(s,optimizer)}_source_fit.json') for s in SIGMAS]
            errors=[slope_standard_error(f) for f in fits]
            ax.errorbar(SIGMAS,[f['slope'] for f in fits],yerr=errors,color=color,
                        fmt=marker,ms=5,capsize=3,elinewidth=1,label=model)
            records.extend(dict(model=model,optimizer=optimizer,sigma=s,exponent=f['slope'],
                                slope_standard_error=se,n_points=f['n_points']) for s,f,se in zip(SIGMAS,fits,errors))
            values=', '.join(f'{f["slope"]:.3f}' for f in fits)
            fig.text(.10+i*.49,.26-(.045 if model=='2D' else 0),f'{model}: $p=$ {values}',fontsize=8,color=color,va='top')
        ax.set(xscale='log',xlabel=r'Noise scale $\sigma$ (log scale)')
        ax.set_xticks(SIGMAS,[str(s) for s in SIGMAS]);ax.xaxis.set_minor_locator(NullLocator());ax.grid(alpha=.15)
        ax.set_title('Adam' if optimizer=='adam' else 'RMSProp',loc='left',fontweight='bold')
    axes[0].set_ylabel(r'Fitted exponent $p$ in $\eta=C B^p$')
    fig.suptitle('P3.1(c): sensitivity to the curvature model',fontsize=12,fontweight='bold',y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.91),ncol=2)
    weak=read(DATA/'sigma300_rmsprop_source_fit.json')['r_squared']
    sampling=('\n1D: 4096 trajectories/LR at $\sigma=100$ and Adam $(\sigma=300,B=4)$; otherwise 512; 2D: 512.'
              if (DATA/'sigma100_4096/active.json').exists() else '')
    fig.text(.10,.145,r'Values ordered by $\sigma=1,10,100,300$; natural-log fits on $B\leq64$; 21 tested LRs per batch.'+'\n'
        r'1D: $H=1$, $\mathrm{Var}(w_0)=2$. 2D: $H=\mathrm{diag}(1,10)$, initial variances $(1,0.1)$.'+'\n'
        rf'Scalar RMSProp at $\sigma=300$: $R^2={weak:.3f}$; this exponent is not a reliable scaling rule.'+sampling+'\n'
        r'Bars: $\pm1$ conditional OLS slope standard error; excludes uncertainty from selecting the best LR.',fontsize=8,va='top')
    save(DATA/'curvature_comparison.json',records)
    export(fig,'p31c_curvature_comparison')


def main():
    # Fits are frozen before the plot reads held-out results.
    for sigma in SIGMAS:
        for optimizer in METHODS:
            fit_source(sigma,optimizer)
    sweep_figures(data=DATA,row_loader=load_rows,output_dir=PLOTS,model='scalar',fit_provider=fit_source)
    apply_style()
    prediction_tests()
    curvature_comparison()


if __name__=='__main__':main()
