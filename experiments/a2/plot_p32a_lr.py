"""P3.2(a): final validation loss versus LR, using completed compatible runs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiments.a2.plot_style import apply_style
from experiments.a2.plot_paths import plot_path
from experiments.a2.p32_shared_targets import overlay_targets

DATA=Path(__file__).resolve().parent/'data/batch_lm'
# Canonical original sweeps: exclude later repetitions and ablations.
SOURCE_IDS=('1fc6774d','b46188af','1571ac33','b2df8840','b0cb4a64',
            'a105a0bb','de18fe9d','e37c546f','53278bce','747ba040')


def main():
    old=json.loads((DATA/'dla1_inventory.json').read_text())
    selected=[dict(r,project='dla-1') for r in old if r['id'] in SOURCE_IDS]
    assert len(selected)==len(SOURCE_IDS)
    selected+=json.loads((DATA/'p32a_results.json').read_text())
    points=[]
    for r in selected:
        c,s=r['config'],r['summary']
        assert r['state']=='finished' and s['progress']==1
        assert c['train_tokens']==614400000 and c['weight_decay']==.1
        assert c['beta1']==.9 and c['beta2']==.95 and c['lr_schedule']=='linear'
        assert c['warmup_percent']==.01 and c['model_seed']==c['data_seed']==42
        assert c['num_micro_batches']==1 and c['optimizer_name']=='adamw'
        points.append(dict(batch=c['batch_size'],lr=c['learning_rate'],val_loss=s['val_loss'],
                           train_loss=s['train_loss'],run_id=r['id'],project=r['project']))
    assert len({(r['batch'],r['lr']) for r in points})==len(points)
    apply_style()
    fig,(ax,optax,lossax)=plt.subplots(1,3,figsize=(14,6.5))
    fig.subplots_adjust(left=.055,right=.985,top=.81,bottom=.48,wspace=.25)
    minima=[]
    fits=[]
    for i,(batch,color,marker) in enumerate(zip((8,16,32,64),plt.get_cmap('viridis')(np.linspace(.1,.8,4)),('o','s','D','^'))):
        rows=sorted([r for r in points if r['batch']==batch],key=lambda r:r['lr'])
        lr=np.array([r['lr'] for r in rows]);loss=np.array([r['val_loss'] for r in rows])
        x=np.log(lr/.001)
        a,b,c=np.polyfit(x,loss,2)
        assert a>0, 'Quadratic has no finite minimum'
        xstar=-b/(2*a);eta=float(.001*np.exp(xstar));lstar=float(np.polyval([a,b,c],xstar))
        inside=bool(lr.min()<=eta<=lr.max())
        assert inside, 'Fitted minimum outside measured range; requires explicit extrapolation treatment'
        ax.plot(lr,loss,ls='none',color=color,marker=marker,ms=4,label=rf'$B={batch}$')
        grid=np.linspace(x.min(),x.max(),300)
        ax.plot(.001*np.exp(grid),np.polyval([a,b,c],grid),color=color,lw=1.5)
        ax.plot(eta,lstar,marker='*',ls='none',color=color,ms=11,zorder=5)
        optax.plot(batch,eta,marker='*',ls='none',color=color,ms=11,zorder=5)
        lossax.plot(batch,lstar,marker='*',ls='none',color=color,ms=11,zorder=5)
        best=min(rows,key=lambda r:r['val_loss']);minima.append(best)
        fits.append(dict(batch=batch,n_points=len(rows),coordinate='x=ln(eta/0.001)',
                         a=float(a),b=float(b),c=float(c),optimal_lr=eta,
                         predicted_minimum_loss=lstar,minimum_within_sweep=inside))
        y=.345-i*.045
        fig.text(ax.get_position().x0,y,
            rf'$B={batch}:\quad a={a:.5f},\ b={b:.5f},\ c={c:.5f}$',
            color=color,fontsize=8,va='top')
        fig.text(optax.get_position().x0,y,
            rf'$B={batch}:\quad \eta^*={eta:.5g}$',
            color=color,fontsize=8,va='top')
        fig.text(lossax.get_position().x0,y,
            rf'$B={batch}:\quad \widehat L^*={lstar:.5f}$',
            color=color,fontsize=8,va='top')
    log_batch=np.log(np.array([f['batch'] for f in fits])/8.)
    log_lr=np.log(np.array([f['optimal_lr'] for f in fits])/.001)
    slope,intercept=np.polyfit(log_batch,log_lr,1)
    residuals=log_lr-(slope*log_batch+intercept)
    r2=float(1-np.sum(residuals**2)/np.sum((log_lr-log_lr.mean())**2))
    coefficient=float(.001*np.exp(intercept))
    batch_grid=np.geomspace(8,64,200)
    optax.plot(batch_grid,coefficient*(batch_grid/8.)**slope,color='#333333',lw=1.5,zorder=2)
    fig.text(optax.get_position().x0,.18,
        rf'$\ln(\eta^*/0.001)={intercept:.4f}+{slope:.4f}\ln(B/8)$'+'\n'+
        rf'$\eta^*={coefficient:.5g}(B/8)^{{{slope:.4f}}},\quad R^2={r2:.4f}$',
        color='#333333',fontsize=8,va='top',linespacing=1.3)
    (DATA/'p32a_lr_batch_powerlaw.json').write_text(json.dumps(dict(n_points=len(fits),
        batch_sizes=[f['batch'] for f in fits],optimal_lrs=[f['optimal_lr'] for f in fits],
        x='ln(B/8)',y='ln(eta_star/0.001)',slope=float(slope),intercept=float(intercept),
        coefficient_at_batch8=coefficient,r_squared=r2),indent=2)+'\n')
    ax.set(xscale='log',xlabel=r'Peak learning rate $\eta$ (log scale)',ylabel='Final validation loss')
    optax.set(xscale='log',yscale='log',xlabel=r'Batch size $B$ (log scale)',ylabel=r'Optimal / best tested LR $\eta^*$ (log scale)')
    optax.set_xticks([8,16,32,64],['8','16','32','64'])
    from matplotlib.ticker import NullLocator
    optax.xaxis.set_minor_locator(NullLocator())
    optax.margins(x=.12,y=.20)
    lossax.set(xscale='log',xlabel=r'Batch size $B$ (log scale)',ylabel=r'Minimum validation loss')
    lossax.set_xticks([8,16,32,64],['8','16','32','64'])
    lossax.xaxis.set_minor_locator(NullLocator())
    lossax.margins(x=.12,y=.20)
    for axis in (ax,optax,lossax):axis.grid(which='major',alpha=.15,lw=.5)
    ax.set_title('(a) Quadratic fits in log LR',loc='left',fontweight='bold')
    optax.set_title('(b) Optimal / best tested learning rate',loc='left',fontweight='bold')
    lossax.set_title('(c) Fitted / best tested loss',loc='left',fontweight='bold')
    fig.text(lossax.get_position().x0,.405,
        r'$\widehat L^*=c-b^2/(4a)$'+'\n'+'Predicted minima of the fitted quadratics.',fontsize=8,va='top')
    fig.text(ax.get_position().x0,.405,
        r'$\widehat L=ax^2+bx+c,\quad x=\ln(\eta/0.001)$'+'\n'+r'$d\widehat L/dx=2ax+b$',fontsize=8,va='top')
    fig.text(optax.get_position().x0,.405,
        r'$\eta^*=0.001\exp[-b/(2a)]$'+'\n'+r'Stars: fitted minima, not additional training runs.',fontsize=8,va='top')
    overlay_targets(fig, (ax,optax,lossax), 'lr')
    future=np.geomspace(64,256,100)
    optax.plot(future,coefficient*(future/8.)**slope,color='#333333',ls='--')
    fig.legend(*ax.get_legend_handles_labels(),ncol=6,loc='upper center',bbox_to_anchor=(.54,.93))
    fig.suptitle(r'P3.2(a): Learning-rate tuning ($\lambda=0.1$, 614.4M tokens)',fontsize=12,fontweight='bold',y=.99)
    fig.text(.055,.025,
        r'd8; AdamW $(\beta_1,\beta_2)=(0.9,0.95)$; linear decay with 1% warmup; seeds 42.'+'\n'+
        'Fits use B=8–64 only; dashed line: extrapolation. Diamonds: best tested targets (not fitted optima).'+'\n'+
        'Targets: shared W&B runs; one run per setting. Lowest tested LR wins at both targets; minima are not bracketed.',
        fontsize=8,va='top',linespacing=1.3)
    (DATA/'p32a_lr_plot_points.json').write_text(json.dumps(dict(tokens=614400000,weight_decay=.1,
        metric='final logged validation loss',points=points,best_tested=minima),indent=2)+'\n')
    (DATA/'p32a_quadratic_fits.json').write_text(json.dumps(fits,indent=2)+'\n')
    for ext in ('png','pdf'):
        path=plot_path(3,f'p32a_loss_vs_lr.{ext}');fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)

if __name__=='__main__':main()
