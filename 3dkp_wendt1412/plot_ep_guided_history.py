"""Plot recorded best-profit improvements; use stepwise carry-forward, never interpolation."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'experiments/ep_slow_guided_600s'
OUT=RUN/'plots'
OUT.mkdir(exist_ok=True)
rows=json.loads((RUN/'results.json').read_text())['results']
VARIANTS=[('slow_random','Random swaps','#2563eb'),('slow_guided80','80% guided swaps','#d97706')]
PAPER=550375
for row in rows:
    h=np.array(row['history'])
    assert h[0,0]==0 and h[-1,0]<=row['seconds']
    assert np.all(np.diff(h[:,0])>=0) and np.all(np.diff(h[:,1])>0)
    assert h[-1,1]==row['objective']

def sample(row,times):
    h=np.asarray(row['history'])
    return h[np.searchsorted(h[:,0],times,side='right')-1,1]

grid=np.unique(np.r_[0.,600.,*[np.asarray(r['history'])[:,0] for r in rows]])
assert grid[-1]<=600
stats={}
for v,_,_ in VARIANTS:
    group=sorted([r for r in rows if r['variant']==v],key=lambda r:r['seed'])
    curves=np.vstack([sample(r,grid) for r in group])
    stats[v]=(curves.mean(axis=0),*np.percentile(curves,[25,75],axis=0))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'savefig.facecolor':'white'})
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax in axes:
    for v,label,color in VARIANTS:
        mean,lo,hi=stats[v]
        ax.fill_between(grid,lo,hi,step='post',color=color,alpha=.13,linewidth=0)
        ax.step(grid,mean,where='post',color=color,lw=2,label=label)
    ax.axhline(PAPER,color='#64748b',ls='--',lw=1.2,label='Paper best: 550,375')
    ax.set_xlabel('Elapsed time per run (seconds)')
    ax.set_ylabel('Best-so-far profit')
    ax.ticklabel_format(axis='y',style='plain')
axes[0].set(xlim=(0,600),ylim=(0,580000),title='Complete run')
minimum=min(np.min(stats[v][1][grid>=30]) for v,_,_ in VARIANTS)
axes[1].set(xlim=(30,600),ylim=(np.floor((minimum-3000)/5000)*5000,560000),title='Later search: 30–600 seconds (zoom)')
axes[0].legend(loc='lower right',frameon=False)
fig.suptitle('EP-60: improvement over time\nMean of 10 seeds; shaded bands show the middle 50% of seeds',fontsize=14)
for suffix in ['png','pdf','svg']:
    fig.savefig(OUT/f'mean_progress.{suffix}',dpi=180)
plt.close(fig)

fig,axes=plt.subplots(5,2,figsize=(13,13),sharex=True,sharey=True,layout='constrained')
lo=min(sample(r,np.array([30.]))[0] for r in rows)
for seed,ax in enumerate(axes.flat,1):
    for v,label,color in VARIANTS:
        r=next(r for r in rows if r['seed']==seed and r['variant']==v)
        h=np.asarray(r['history']);t=np.r_[h[:,0],600];profit=np.r_[h[:,1],r['objective']]
        ax.step(t,profit,where='post',color=color,lw=1.5,label=label)
    ax.axhline(PAPER,color='#64748b',ls='--',lw=.9)
    ax.set_title(f'Seed {seed}',loc='left',fontsize=10)
    ax.set(xlim=(30,600),ylim=(np.floor((lo-3000)/5000)*5000,565000))
    ax.ticklabel_format(axis='y',style='plain')
axes[0,0].legend(frameon=False,fontsize=9)
fig.supxlabel('Elapsed time per run (seconds)')
fig.supylabel('Best-so-far profit')
fig.suptitle('EP-60: paired seed histories\n30–600 seconds; dashed line = paper best (550,375)',fontsize=14)
for suffix in ['png','pdf']:
    fig.savefig(OUT/f'paired_seed_progress.{suffix}',dpi=160)
plt.close(fig)

checkpoints=[0,1,5,10,30,60,120,300,600]
with (OUT/'checkpoints.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['seconds','variant','mean','median','q25','q75','min','max'])
    writer.writeheader()
    for t in checkpoints:
        for v,_,_ in VARIANTS:
            values=[sample(r,np.array([t]))[0] for r in rows if r['variant']==v]
            writer.writerow(dict(seconds=t,variant=v,mean=np.mean(values),median=np.median(values),
                                 q25=np.percentile(values,25),q75=np.percentile(values,75),min=min(values),max=max(values)))
            if t in [30,60,120,300,600]:print(t,v,round(np.mean(values),1))
(OUT/'README.md').write_text('''# Recorded best-profit histories

Figures use every recorded best-so-far improvement, including the initial value
at time zero. Stepwise carry-forward aligns runs at common timestamps; no linear
interpolation or curve smoothing is used. The mean chart's shaded region is the
25th–75th percentile across ten seeds, not a confidence interval. Individual
panels pair the same initialization seed across variants, with divergent random
streams thereafter. Paper best is a reference value, not a time trajectory.

The full mean panel includes 0–600 seconds. The second mean panel and individual
seed panels intentionally zoom to 30–600 seconds with truncated y axes.

These are best-so-far profit histories, not current-state profit traces. Temporary
SA deteriorations were counted in acceptance bins but not saved individually.
Reproduce with `.venv/bin/python plot_ep_guided_history.py` from the project root.
''')
