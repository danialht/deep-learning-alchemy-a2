"""Final validation loss versus WD at fixed peak LR=.0015."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiments.a2.plot_style import apply_style
from experiments.a2.plot_paths import plot_path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/lr0015_wd'

def main():
    rows=[]
    for r in csv.DictReader((ROOT.parents[1]/'worksheets/hparam_invariants/data/provided_sweeps.csv').open()):
        if float(r['learning_rate'])==.0015 and r['optimizer']=='adamw' and r['lr_schedule']=='linear':
            rows.append(dict(tokens=int(r['tokens']),batch=int(r['batch_size']),wd=float(r['weight_decay']),loss=float(r['final_val_loss']),source=r['run_url'],id=r['run_id']))
    for r in json.loads((DATA/'wandb_inventory.json').read_text()):
        c,s=r['config'],r['summary']
        if c.get('optimizer_builder') or c.get('optimizer_kwargs') or c.get('model_seed')!=42 or c.get('data_seed')!=42:continue
        if c.get('beta1')!=.9 or c.get('beta2')!=.95 or c.get('lr_schedule')!='linear' or c.get('warmup_percent')!=.01 or s.get('progress')!=1:continue
        if c.get('model_name') not in ('d8','a2-d8') or c.get('optimizer_name')!='adamw':continue
        rows.append(dict(tokens=c['train_tokens'],batch=c['batch_size'],wd=c['weight_decay'],loss=s['val_loss'],source=r['project'],id=r['id']))
    rows=[r for r in rows if r['tokens']==153_600_000 and r['batch']==64]
    apply_style()
    fig,ax=plt.subplots(figsize=(7,4.8))
    fig.subplots_adjust(left=.10,right=.98,top=.73,bottom=.28)
    groups=[(d,[r for r in rows if r['tokens']==d and r['batch']==64])
            for d in sorted({r['tokens'] for r in rows if r['batch']==64})]
    groups=[(key,rs) for key,rs in groups if len(rs)>1]
    plotted=[]
    for (key,rs),color,marker in zip(groups,plt.get_cmap('viridis')(np.linspace(.1,.8,len(groups))),('o','s','D','^','v')):
        rs=sorted(rs,key=lambda r:r['wd']);plotted.extend(rs)
        ax.plot([r['wd'] for r in rs],[r['loss'] for r in rs],color=color,marker=marker,ms=4,label=f'{key/1e9:g}B tokens')
    ax.set_xscale('log');ax.set_xlabel(r'Weight decay $\lambda$ (log scale)')
    ax.set_ylabel('Final validation loss')
    ax.grid(which='major',alpha=.15,lw=.5)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.88),ncol=3,fontsize=8)
    fig.suptitle(r'Weight-decay sweep: 153.6M tokens, $\eta=0.0015$, $B=64$',fontsize=12,fontweight='bold',y=.99)
    fig.text(.10,.17,
        r'd8; AdamW $(\beta_1,\beta_2)=(0.9,0.95)$; linear LR decay, 1% warmup; seeds 42.'+'\n'+
        'Final validation loss; lines connect measurements. One run per setting; no uncertainty estimated.'+'\n'+
        'Sources: course sweeps and completed dla-2 runs; ordinary decay only.'+'\n'+
        'Measured WD values: 0.1, 0.4, 1.6, 6.4; no interpolation or fitted optimum.',fontsize=8,va='top',linespacing=1.3)
    (DATA/'plot_points.json').write_text(json.dumps(plotted,indent=2)+'\n')
    for ext in ('png','pdf'):
        path=plot_path(2,f'loss_vs_wd_lr0015.{ext}');fig.savefig(path,dpi=300,bbox_inches='tight');print(path)
    plt.close(fig)

if __name__=='__main__':main()
