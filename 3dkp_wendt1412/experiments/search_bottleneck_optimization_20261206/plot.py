from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
names=['ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-C-50']
fig,axes=plt.subplots(4,3,figsize=(14,11),sharex=True)
for row,(model,rotate) in enumerate([(m,rot) for m in ['decomposed','integrated'] for rot in [False,True]]):
 for col,name in enumerate(names):
  ax=axes[row,col]
  for backend,color,label in [('before','#777777','Previous search'),('after','#006bb6','Optimized search')]:
   folder=R/'decomposed_v2' if model=='decomposed' else R
   a=json.loads((folder/'runs'/f'{name}.rot{int(rotate)}.{model}.{backend}.json').read_text());offset=a['wall_seconds']-a['result']['seconds']
   events=[(e['elapsed']+offset,(e['upper_bound']-e['lower_bound'])/max(1,e['lower_bound'])*100) for e in a['result']['events']]
   events.extend([(a['wall_seconds'],a['gap']*100),(max(61,a['wall_seconds']),a['gap']*100)])
   ax.step([e[0] for e in events],[e[1] for e in events],where='post',color=color,lw=1.6,label=label)
  ax.set_title(f'{name} | {model}, {"rotations" if rotate else "fixed"}',fontsize=9)
  ax.set_ylim(bottom=0);ax.set_xlim(0,61);ax.grid(alpha=.2)
  if col==0:ax.set_ylabel('Certified gap (%)')
  if row==3:ax.set_xlabel('End-to-end search time (s)')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.5,.967),frameon=False)
fig.suptitle('End-to-end search convergence — equal 60-second budgets',fontsize=15,y=.995)
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(R/'results/gap_convergence.png',dpi=180);fig.savefig(R/'results/gap_convergence.svg')
