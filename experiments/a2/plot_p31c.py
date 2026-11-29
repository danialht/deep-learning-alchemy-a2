"""P3.1(c): separate two-row figures for noise levels, plus exponent comparison."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, LogLocator, FuncFormatter
import numpy as np
from pathlib import Path
from experiments.a2.p31_noise_sweep import DATA, SIGMAS, BATCHES, LRS, key, fit_source, load_rows
from experiments.a2.plot_paths import plot_path
from experiments.a2.plot_style import apply_style, COLORS

MARKERS=('o','s','^','D','v','P','X','<','>','h')


def prediction_result(sigma,optimizer):
    jobs=json.loads((DATA/'prediction_jobs.json').read_text())
    directory=Path(jobs[key(sigma,optimizer)]['output_dir'])
    report=json.loads((directory/'task_00.json').read_text())
    with np.load(directory/'task_00.npz') as raw:
        losses=raw['final_losses']
        assert losses.shape==(512,) and np.isfinite(losses).all()
        mean=float(losses.mean());se=float(losses.std(ddof=1)/np.sqrt(512))
    return dict(loss=mean,se=se,lr=report['config']['learning_rate'],source=str(directory/'task_00.npz'))


def main():
    apply_style()
    colors=plt.get_cmap('viridis')([*np.linspace(.12,.88,7),.92,.96,1.])
    all_summaries=[]
    for sigma in SIGMAS:
        fig=plt.figure(figsize=(10.5,9.0))
        fig.suptitle(rf'P3.1(c): noise scale $\sigma={sigma}$',y=.985,fontsize=12,fontweight='bold')
        fig.text(.5,.95,r'$H=\mathrm{diag}(1,10)$; noise covariance $\sigma^2 I/B$; $N=8192$; 512 trajectories per setting.',ha='center',fontsize=8.5)
        panel_rows=[]
        for row,optimizer in enumerate(('adam','rmsprop')):
            name='Adam' if optimizer=='adam' else 'RMSProp'
            fit=fit_source(sigma,optimizer)
            rows=load_rows(sigma,optimizer)
            pred=prediction_result(sigma,optimizer)
            assert np.isclose(pred['lr'],fit['predicted_lr_256'])
            bottom=.64-row*.44
            axes=[fig.add_axes([left,bottom,width,.23]) for left,width in ((.065,.29),(.43,.24),(.745,.24))]
            panel_rows.append(axes)
            best=[];handles=[]
            for b,color,marker in zip(BATCHES,colors,MARKERS):
                group=sorted((r for r in rows if r['batch']==b),key=lambda r:r['lr'])
                chosen=min(group,key=lambda r:r['loss']);best.append(chosen)
                axes[0].errorbar([r['lr'] for r in group],[r['loss'] for r in group],
                    yerr=[r['se'] for r in group],color=color,marker=marker,markersize=3,linewidth=.8,elinewidth=.7,capsize=1.5)
                axes[1].errorbar(b,chosen['loss'],yerr=chosen['se'],fmt=marker,color=color,markersize=4.5,capsize=2)
                axes[2].scatter(b,chosen['lr'],color=color,marker=marker,s=25,zorder=3)
                handles.append(Line2D([],[],color=color,marker=marker,linestyle='none',markersize=4,label=f'$B={b}$'))
            axes[1].errorbar(256,pred['loss'],yerr=pred['se'],fmt='o',color='#333333',mfc='white',ms=6,capsize=3,zorder=5)
            axes[2].scatter(256,pred['lr'],marker='o',edgecolors='#333333',facecolors='none',s=40,zorder=5)
            axes[0].set(xscale='log',yscale='log',xlabel=r'Learning rate $\eta$ (log scale)',ylabel='Mean final loss (log scale)')
            axes[1].set(xscale='log',yscale='log',xlabel=r'Batch size $B$ (log scale)',ylabel='Mean final loss (log scale)')
            axes[2].set(xscale='log',yscale='log',xlabel=r'Batch size $B$ (log scale)',ylabel=r'Best tested LR $\eta$ (log scale)')
            for ax in axes[1:]:
                ax.set_xticks(BATCHES,[str(b) for b in BATCHES]);ax.tick_params(axis='x',labelsize=7);ax.set_xlim(.7,600)
            for ax in axes:
                ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator());ax.grid(which='major',alpha=.15,linewidth=.5)
            for j,title in enumerate(('LR sweep','Tuned and predicted LR losses','Best learning rate')):
                axes[j].set_title(f'({chr(97+3*row+j)}) {name}: {title}',loc='left',fontweight='bold',fontsize=8.5)
            for limits,style in (((1,64),'-'),((64,512),'--')):
                x=np.geomspace(*limits,200)
                axes[2].plot(x,fit['coefficient']*x**fit['slope'],color='#333333',ls=style,lw=1.5)
            fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,bottom+.30),ncol=10,columnspacing=1.1,handletextpad=.3)
            target=next(r for r in best if r['batch']==256)
            gap=pred['loss']-target['loss']
            gap_se=float(np.hypot(pred['se'],target['se']))
            fig.text(.065,bottom-.065,
                rf'{name}: $\beta_1={0.9 if optimizer=="adam" else 0:g}$, $\beta_2=0.95$, $\epsilon=10^{{-8}}$.'+'\n'
                '13 LRs: $10^{-6}$ to $1$; bars: ±1 standard error.\n'
                'Lines connect tested LRs; optima are grid-limited.\n'
                'Open circles: predicted LR and its measured loss.',fontsize=8,va='top',linespacing=1.3)
            fig.text(.43,bottom-.065,
                rf'$B=256$: predicted $\eta={pred["lr"]:.4g}$.'+'\n'
                rf'$L_{{\mathrm{{pred}}}}={pred["loss"]:.4g}\pm{pred["se"]:.2g}$'+'\n'
                rf'$L_{{\mathrm{{grid}}}}={target["loss"]:.4g}\pm{target["se"]:.2g}$'+'\n'
                rf'$\Delta L={gap:+.3g}$; selected $\eta={target["lr"]:g}$.'+'\n'
                'Errors exclude LR-selection uncertainty.',fontsize=8,va='top',linespacing=1.3)
            r2='undefined' if fit['r_squared'] is None else f"{fit['r_squared']:.4f}"
            fig.text(.745,bottom-.065,
                rf'$\ln\eta={fit["intercept"]:.4f}{fit["slope"]:+.4f}\ln B$'+'\n'
                rf'$\eta={fit["coefficient"]:.3g} B^{{{fit["slope"]:.4f}}}$; $R^2={r2}$'+'\n'
                'Fit: $B\leq64$; dashed: held-out extrapolation.\n'
                'Slope is measured in natural-log coordinates.',fontsize=8,va='top',linespacing=1.3)
            summary=dict(sigma=sigma,optimizer=optimizer,fit=fit,best_tested=best,prediction_test=pred,
                         batch256_grid_best=target,loss_gap=gap,loss_gap_standard_error=gap_se,
                         grid_boundary_batches=[r['batch'] for r in best if r['lr'] in (min(LRS),max(LRS))])
            all_summaries.append(summary)
            (DATA/f'{key(sigma,optimizer)}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        for col in range(3):
            lo=min(ax[col].get_ylim()[0] for ax in panel_rows);hi=max(ax[col].get_ylim()[1] for ax in panel_rows)
            for ax in panel_rows:
                ax[col].set_ylim(lo,hi)
                if col==1 and hi/lo < 10:
                    ax[col].set_yticks(np.geomspace(lo*1.03,hi/1.03,4))
                    ax[col].yaxis.set_major_formatter(FuncFormatter(lambda value,_: f'{value:.3g}'))
                if col==2:
                    ax[col].yaxis.set_major_locator(LogLocator(base=10,subs=(1.,3.)))
                    ax[col].yaxis.set_major_formatter(FuncFormatter(lambda value,_: f'{value:g}'))
        for ext in ('png','pdf'):
            path=plot_path(3,f'p31c_sigma{sigma}_adam_rmsprop.{ext}');fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
        plt.close(fig)
    exponent_figure(all_summaries)


def exponent_figure(summaries):
    fig,axes=plt.subplots(1,2,figsize=(7,4.3))
    fig.subplots_adjust(left=.10,right=.98,top=.76,bottom=.32,wspace=.4)
    handles=[]
    for optimizer,name,color,marker in (('adam','Adam',COLORS[0],'o'),('rmsprop','RMSProp',COLORS[1],'s')):
        group=[r for r in summaries if r['optimizer']==optimizer]
        sigma=[r['sigma'] for r in group]
        axes[0].scatter(sigma,[r['fit']['slope'] for r in group],color=color,marker=marker,s=55 if optimizer=='adam' else 25)
        axes[1].errorbar(sigma,[r['loss_gap'] for r in group],yerr=[r['loss_gap_standard_error'] for r in group],
                         color=color,fmt=marker,capsize=3,ms=5)
        handles.append(Line2D([],[],color=color,marker=marker,ls='none',label=name))
    axes[0].set_ylabel(r'Fitted exponent $p$');axes[0].set_title('(a) Source power-law exponent',loc='left',fontweight='bold')
    axes[1].set_ylabel(r'$L_{\mathrm{pred}}-L_{\mathrm{grid}}$ at $B=256$');axes[1].set_title('(b) Prediction loss gap',loc='left',fontweight='bold')
    axes[1].axhline(0,color='#333333',lw=.8)
    for ax in axes:
        ax.set_xscale('log');ax.set_xlabel(r'Noise scale $\sigma$ (log scale)');ax.set_xticks(SIGMAS,[str(s) for s in SIGMAS]);ax.xaxis.set_minor_locator(NullLocator());ax.grid(alpha=.15)
    fig.suptitle('P3.1(c): sensitivity to gradient noise',y=.98,fontsize=12,fontweight='bold')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.90),ncol=2)
    fig.text(.10,.20,'Fits use batches 1–64; each loss averages 512 independent trajectories.\n'
             'Gap bars: ±1 standard error from independent runs; excludes LR-selection uncertainty.\n'
             'The reference is the best tested LR, not the exact optimum.\n'
             r'$\mathbb{E}[g_i^2\mid w]=(h_iw_i)^2+\sigma^2/B$: noise changes the adaptive second moment.',fontsize=8,va='top',linespacing=1.3)
    for ext in ('png','pdf'):
        path=plot_path(3,f'p31c_noise_scaling_summary.{ext}');fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)


if __name__=='__main__':main()
