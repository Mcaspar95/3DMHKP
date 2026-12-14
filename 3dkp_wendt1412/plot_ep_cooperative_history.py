"""Plots of saved cooperative-population histories and sampled current profits."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'experiments/ep_cooperative_600s';OUT=RUN/'plots';OUT.mkdir(exist_ok=True)
rows=json.loads((RUN/'results.json').read_text())['results']
assert len(rows)==80
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'savefig.facecolor':'white'})
colors={False:'#2563eb',True:'#d97706'}

def group(pop,rot,coop):
 return sorted([r for r in rows if (r['population'],r['rotations_allowed'],r['cooperate'])==(pop,rot,coop)],key=lambda r:r['seed'])

def sample(row,t):
 h=np.asarray(row['history']);assert np.all(np.diff(h[:,0])>=0) and np.all(np.diff(h[:,1])>0)
 assert h[-1,1]==row['objective']
 return h[np.searchsorted(h[:,0],t,side='right')-1,1]

# Align exact event times with previous-value carry-forward, without smoothing.
grid=np.unique(np.r_[0,600,*[np.asarray(r['history'])[:,0] for r in rows]])
assert grid[-1]<=600
for zoom in [False,True]:
 fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True,layout='constrained')
 for rowidx,pop in enumerate([5,10]):
  for colidx,rot in enumerate([False,True]):
   ax=axes[rowidx,colidx]
   for coop in [False,True]:
    data=np.vstack([sample(r,grid) for r in group(pop,rot,coop)])
    mean=data.mean(axis=0);lo,hi=np.percentile(data,[25,75],axis=0)
    ax.fill_between(grid,lo,hi,step='post',color=colors[coop],alpha=.13,lw=0)
    ax.step(grid,mean,where='post',color=colors[coop],lw=2,label='Cooperative' if coop else 'Independent')
   ax.set_title(f'Population {pop} · Rotations {"on" if rot else "off"}',loc='left')
   if not rot:ax.axhline(550375,color='#64748b',ls='--',lw=1,label='Paper best (fixed orientations)')
   ax.set_xlim(300 if zoom else 0,600);ax.set_ylim((500000,575000) if zoom else (0,590000))
   ax.ticklabel_format(axis='y',style='plain')
 axes[0,0].legend(frameon=False,loc='lower right',fontsize=9)
 fig.supxlabel('Elapsed time per population (seconds)');fig.supylabel('Population best-so-far profit')
 fig.suptitle('EP-60: cooperative versus independent populations\nMean of 10 seeds; bands = middle 50%'+(' · 300–600 s zoom' if zoom else ''),fontsize=14)
 name='mean_progress_late' if zoom else 'mean_progress'
 for suffix in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{suffix}',dpi=160)
 plt.close(fig)

# A prespecified seed shows genuine fluctuations that population averages hide.
fig,axes=plt.subplots(4,2,figsize=(14,14),sharex=True,sharey=True,layout='constrained')
all_values=[]
for rowidx,(pop,rot) in enumerate([(5,False),(5,True),(10,False),(10,True)]):
 for colidx,coop in enumerate([False,True]):
  ax=axes[rowidx,colidx];r=group(pop,rot,coop)[0];assert r['seed']==1
  t=np.array([x['seconds'] for x in r['trace']]);profits=np.array([x['current_profits'] for x in r['trace']]);best=np.array([x['best'] for x in r['trace']])
  assert profits.shape[1]==pop and np.all(profits.max(axis=1)<=best)
  selected=(t>=5)&(t<=120);all_values.extend(profits[selected].ravel())
  for k in range(pop):ax.plot(t,profits[:,k],color=colors[coop],alpha=.25,lw=.7,label='Individual chains' if k==0 else None)
  ax.plot(t,profits.mean(axis=1),color=colors[coop],lw=1.7,label='Current population mean')
  ax.plot(t,best,color='#334155',ls='--',lw=1.2,label='Best-so-far archive')
  ax.set_title(f'P{pop} · Rotations {"on" if rot else "off"} · {"Cooperative" if coop else "Independent"}',loc='left',fontsize=10)
  ax.set_xlim(5,120);ax.ticklabel_format(axis='y',style='plain')
axes[0,0].set_ylim(max(0,np.floor((min(all_values)-10000)/25000)*25000),550000)
axes[0,0].legend(frameon=False,fontsize=8,loc='lower right')
fig.supxlabel('Elapsed time per population (seconds)');fig.supylabel('Profit')
fig.suptitle('Actual SA fluctuations · seed 1 in every configuration\nCurrent profits sampled approximately once per second; first 5–120 seconds',fontsize=14)
for suffix in ['png','pdf']:fig.savefig(OUT/f'current_profit_seed1.{suffix}',dpi=160)
plt.close(fig)

with (OUT/'checkpoints.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seconds','population','rotations','cooperation','mean_best','q25','q75'])
 for t in [0,30,60,120,300,600]:
  for p in [5,10]:
   for rot in [False,True]:
    for coop in [False,True]:
     values=[sample(r,np.array([t]))[0] for r in group(p,rot,coop)]
     w.writerow([t,p,rot,coop,np.mean(values),*np.percentile(values,[25,75])])
(OUT/'README.md').write_text('''# Progress plots

Mean figures show each population's best-so-far archive, averaged over ten
experiment seeds. Bands are 25th–75th percentiles, not confidence intervals.
Exact improvement events are aligned using previous-value carry-forward;
there is no smoothing or linear interpolation of the archived histories.
The late view intentionally zooms to 300–600 s and profit 500000–575000.

The current-profit figure uses seed 1, selected in advance, for all eight
configurations. Thin lines are individual chains, thick colored lines their
current mean, and dashed lines the best-so-far archive. Lines connect saved
approximately one-second samples and cannot recover transitions between them.
The 5–120 s window emphasizes early annealing fluctuations; complete samples
through 600 s remain in results.json.

All budgets are 600 seconds per whole population, not per member. Rotation
variants have different feasible sets. The paper reference appears only in
fixed-orientation panels.

Reproduce: `.venv/bin/python plot_ep_cooperative_history.py`.
''')
print('Saved figures and checkpoint CSV to',OUT)
