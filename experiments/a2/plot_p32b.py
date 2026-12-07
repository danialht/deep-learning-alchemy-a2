"""P3.2(b) source WD fits and frozen, source-only policy predictions."""
import json,csv
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from experiments.a2.plot_style import apply_style,COLORS
from experiments.a2.plot_paths import plot_path
from experiments.a2.p32_shared_targets import overlay_targets, load_targets

DATA=Path(__file__).resolve().parent/'data/batch_lm'
BATCHES=np.array([8,16,32,64])
COLORS_BATCH=plt.get_cmap('viridis')(np.linspace(.1,.8,4))

def read(name):return json.loads((DATA/name).read_text())
def save(name,data):(DATA/name).write_text(json.dumps(data,indent=2)+'\n')

def export(fig,name):
    for ext in ('png','pdf'):
        path=plot_path(3,f'{name}.{ext}');fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)

def batch_axis(ax,targets=False):
    bs=[8,16,32,64,128,256] if targets else BATCHES
    ax.set_xscale('log');ax.set_xticks(bs,[str(b) for b in bs]);ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'Batch size $B$ (log scale)');ax.margins(x=.10,y=.15)

def main():
    points=read('p32b_source_status.json')
    assert len(points)==11 and all(r['state']=='finished' and r['progress']==1 for r in points)
    for r in read('p32a_lr_plot_points.json')['points']:
        if r['lr']==.0015:
            points.append(dict(batch=r['batch'],wd=.1,val_loss=r['val_loss'],id=r['run_id'],source=r['project']))
    supplied=Path(__file__).resolve().parents[2]/'worksheets/hparam_invariants/data/provided_sweeps.csv'
    with supplied.open() as handle:
        for r in csv.DictReader(handle):
            if int(r['tokens'])==614400000 and float(r['learning_rate'])==.0015 and r['lr_schedule']=='linear' and r['optimizer']=='adamw':
                points.append(dict(batch=int(r['batch_size']),wd=float(r['weight_decay']),val_loss=float(r['final_val_loss']),id=r['run_id'],source=r['run_url']))
    save('p32b_source_points.json',points)
    assert len(points)==17 and len({(r['batch'],r['wd']) for r in points})==17
    fits=[]
    for batch in BATCHES:
        rows=sorted([r for r in points if r['batch']==batch],key=lambda r:r['wd'])
        wd=np.array([r['wd'] for r in rows]);loss=np.array([r['val_loss'] for r in rows])
        x=np.log(wd/.1);a,b,c=np.polyfit(x,loss,2)
        optimum=float(.1*np.exp(-b/(2*a)));minimum=float(c-b*b/(4*a))
        assert a>0 and wd.min()<optimum<wd.max()
        fits.append(dict(batch=int(batch),n_points=len(rows),a=float(a),b=float(b),c=float(c),
            optimal_wd=optimum,minimum_loss=minimum,rmse=float(np.sqrt(np.mean((np.polyval([a,b,c],x)-loss)**2))),
            best_measured=min(rows,key=lambda r:r['val_loss']),points=rows))
    y=np.log([f['optimal_wd']/.1 for f in fits]);x=np.log(BATCHES/8)
    slope,intercept=np.polyfit(x,y,1);r2=float(1-np.sum((y-slope*x-intercept)**2)/np.sum((y-y.mean())**2))
    scale=float(.1*np.exp(intercept))
    wd_power=dict(n_points=4,x='ln(B/8)',y='ln(lambda_star/0.1)',slope=float(slope),intercept=float(intercept),coefficient_at_batch8=scale,r_squared=r2)
    lr_power=read('p32a_lr_batch_powerlaw.json');lr_fits=read('p32a_quadratic_fits.json')
    predictions=[]
    for batch in (128,256):
        predictions.append(dict(batch=batch,lr_policy=dict(learning_rate=lr_power['coefficient_at_batch8']*(batch/8)**lr_power['slope'],weight_decay=.1),
            wd_policy=dict(learning_rate=.0015,weight_decay=scale*(batch/8)**slope)))
    frozen=dict(source_batches=BATCHES.tolist(),target_batches=[128,256],tokens=614400000,lr_powerlaw=lr_power,wd_powerlaw=wd_power,
        predictions=predictions,qualification='Provisional all-point quadratic source fits; no target data used')
    target=DATA/'p32b_frozen_predictions.json'
    if target.exists():
        previous=read(target.name);assert previous['predictions']==predictions,'Predictions changed; preserve the old version before refitting.'
    else:save(target.name,dict(recorded_utc=datetime.now(timezone.utc).isoformat(),**frozen))
    save('p32b_wd_fits.json',dict(coordinate='x=ln(lambda/0.1)',quadratics=fits,powerlaw=wd_power))
    apply_style()
    fig,axes=plt.subplots(1,3,figsize=(14,6.5));fig.subplots_adjust(left=.055,right=.985,top=.81,bottom=.48,wspace=.25)
    for f,color,marker,i in zip(fits,COLORS_BATCH,('o','s','D','^'),range(4)):
        rows=f['points'];wd=np.array([r['wd'] for r in rows]);loss=[r['val_loss'] for r in rows]
        xx=np.linspace(np.log(wd.min()/.1),np.log(wd.max()/.1),300)
        axes[0].plot(wd,loss,ls='none',marker=marker,color=color,ms=4,label=rf'$B={f["batch"]}$')
        axes[0].plot(.1*np.exp(xx),np.polyval([f['a'],f['b'],f['c']],xx),color=color)
        for ax,px,py in ((axes[0],f['optimal_wd'],f['minimum_loss']),(axes[1],f['batch'],f['optimal_wd']),(axes[2],f['batch'],f['minimum_loss'])):
            ax.plot(px,py,marker='*',ls='none',color=color,ms=10,zorder=5)
        reports=[rf'$B={f["batch"]}:\ a={f["a"]:.5f},\ b={f["b"]:.5f},\ c={f["c"]:.5f}$',
                 rf'$B={f["batch"]}:\ \lambda^*={f["optimal_wd"]:.5g}$',
                 rf'$B={f["batch"]}:\ \widehat L^*={f["minimum_loss"]:.5f}$']
        for ax,report in zip(axes,reports):fig.text(ax.get_position().x0,.345-i*.045,report,color=color,fontsize=8,va='top')
    axes[0].set(xscale='log',xlabel=r'Weight decay $\lambda$ (log scale)',ylabel='Final validation loss')
    grid=np.geomspace(8,64,100);axes[1].plot(grid,scale*(grid/8)**slope,color='#333333')
    axes[1].set(yscale='log',ylabel=r'Optimal / best tested WD $\lambda^*$ (log scale)');axes[2].set_ylabel(r'Minimum validation loss')
    for ax in axes[1:]:batch_axis(ax)
    for ax,title in zip(axes,('(a) Quadratic fits in log WD','(b) Optimal / best tested weight decay','(c) Fitted / best tested loss')):
        ax.set_title(title,loc='left',fontweight='bold');ax.grid(alpha=.15,lw=.5)
    equations=[r'$\widehat L=ax^2+bx+c,\quad x=\ln(\lambda/0.1)$'+'\n'+r'$d\widehat L/dx=2ax+b$',
               r'$\lambda^*=0.1\exp[-b/(2a)]$'+'\n'+'Stars: fitted minima, not new training runs.',
               r'$\widehat L^*=c-b^2/(4a)$'+'\n'+'Predicted minima of the fitted quadratics.']
    for ax,equation in zip(axes,equations):fig.text(ax.get_position().x0,.405,equation,fontsize=8,va='top')
    fig.text(axes[1].get_position().x0,.18,rf'$\lambda^*={scale:.5g}(B/8)^{{{slope:.4f}}},\quad R^2={r2:.4f}$'+'\n'+rf'$\ln(\lambda^*/0.1)={intercept:.4f}+{slope:.4f}\ln(B/8)$',fontsize=8,va='top')
    overlay_targets(fig, axes, 'wd')
    future=np.geomspace(64,256,100)
    axes[1].plot(future,scale*(future/8)**slope,color='#333333',ls='--')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.93),ncol=6)
    fig.suptitle(r'P3.2(b): Weight-decay tuning ($\eta=0.0015$, 614.4M tokens)',fontsize=12,fontweight='bold',y=.99)
    fig.text(.055,.025,'d8; AdamW (0.9, 0.95); linear decay, 1% warmup; seeds 42. Final validation loss; fits use B=8–64 only. Dashed line: extrapolation.'+'\n'+
        'Quadratic fit RMSE (B=8,16,32,64): '+', '.join(f'{f["rmse"]:.4f}' for f in fits)+'. Broad-grid predictions are provisional.'+'\n'+
        'Diamonds: best tested targets (not fitted optima). Targets: shared W&B runs; one run per setting.',fontsize=8,va='top',linespacing=1.3)
    export(fig,'p32b_wd_tuning')

    fig,axes=plt.subplots(1,2,figsize=(10,6.6));fig.subplots_adjust(left=.055,right=.985,top=.80,bottom=.46,wspace=.28)
    for i,(power,values,color,label) in enumerate(((lr_power,[r['optimal_lr'] for r in lr_fits],COLORS[0],'Scale LR; WD=0.1'),(wd_power,[f['optimal_wd'] for f in fits],COLORS[1],'Scale WD; LR=0.0015'))):
        ax=axes[i];coef=power['coefficient_at_batch8'];exponent=power['slope']
        ax.plot(BATCHES,values,ls='none',marker='*',color=color,ms=10)
        ax.plot(grid,coef*(grid/8)**exponent,color=color)
        future=np.geomspace(64,256,100);ax.plot(future,coef*(future/8)**exponent,color=color,ls='--')
        ax.plot([128,256],[coef*(b/8)**exponent for b in (128,256)],ls='none',marker='o',mfc='white',mec=color,ms=6)
        ax.set_yscale('log');batch_axis(ax,True)
        symbol=r'\eta' if i==0 else r'\lambda';reference='.001' if i==0 else '.1'
        details=(rf'${symbol}^*={coef:.5g}(B/8)^{{{exponent:.4f}}},\quad R^2={power["r_squared"]:.4f}$'+'\n'+
                 rf'$\ln({symbol}^*/{reference})={power["intercept"]:.4f}+{exponent:.4f}\ln(B/8)$'+'\n'+
                 rf'$B=128:\ {symbol}={coef*16**exponent:.5g}$'+'\n'+rf'$B=256:\ {symbol}={coef*32**exponent:.5g}$')
        fig.text(ax.get_position().x0,.36,details,color=color,fontsize=8,va='top',linespacing=1.5)
        policy='lr' if i==0 else 'wd'
        targets=[r for r in load_targets() if r['policy']==policy]
        for j,batch in enumerate((128,256)):
            rows=[r for r in targets if r['batch']==batch]
            best=min(rows,key=lambda r:r['val_loss'])
            ax.plot([batch]*len(rows),[r[policy] for r in rows],ls='none',marker='.',color=color,alpha=.5,ms=7)
            ax.plot(batch,best[policy],ls='none',marker='D',color=color,ms=6,zorder=6)
            fig.text(ax.get_position().x0,.225-j*.032,
                rf'$B={batch}:$ best tested ${symbol}={best[policy]:.5g},\ L={best["val_loss"]:.5f}$',color=color,fontsize=8,va='top')
    axes[0].set_ylabel(r'Optimal LR $\eta^*$ (log scale)');axes[1].set_ylabel(r'Optimal WD $\lambda^*$ (log scale)')
    for ax,title in zip(axes,('(a) Scale LR at WD=0.1','(b) Scale WD at LR=0.0015')):
        ax.set_title(title,loc='left',fontweight='bold');ax.grid(alpha=.15,lw=.5)
    fig.legend(handles=[Line2D([],[],color='#333333',ls='none',marker='*',label='Source fitted optimum'),
        Line2D([],[],color='#333333',ls='--',marker='o',mfc='white',label='Prediction'),
        Line2D([],[],color='#333333',ls='none',marker='.',alpha=.5,label='Tested targets'),
        Line2D([],[],color='#333333',ls='none',marker='D',label='Best tested target')],loc='upper center',bbox_to_anchor=(.54,.93),ncol=4)
    fig.suptitle('P3.2(b): Source predictions and held-out larger batches',fontsize=12,fontweight='bold',y=.99)
    fig.text(.055,.12,'614.4M tokens; d8; AdamW (0.9, 0.95); linear decay, 1% warmup; seeds 42.'+'\n'+
        'Power laws use B=8–64 only; predictions were recorded before inspecting shared target results.'+'\n'+
        'Targets test nearby settings, not exact predictions. Best LR is at each target grid’s lower edge.\nWD source fits are provisional; target WD tuning yields lower loss than LR tuning at both batch sizes.',fontsize=8,va='top',linespacing=1.3)
    export(fig,'p32b_policy_comparison')
    print(json.dumps(predictions,indent=2))

if __name__=='__main__':main()
