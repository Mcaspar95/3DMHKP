"""Independent scalar geometry audit and population comparison."""
import json,sys,hashlib,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent;out=Path(sys.argv[1]);manifest=json.loads((out/'manifest.json').read_text());seconds=manifest['seconds']
s=json.loads((root/'instances/BL40.json').read_text());ids=sorted(map(int,s['items']));d=[s['items'][str(i)] for i in ids];c=s['containers']['1'];pairs=[(i,j) for i in range(40) for j in range(i+1,40)]
modes=manifest['modes'];datasets={mode:[json.loads((out/mode/f'seed{seed}.json').read_text()) for seed in range(1,5)] for mode in modes}
for seed in range(4):
 a,b=[datasets[m][seed]['initial_extents'] for m in modes]
 assert a==b
for name,digest in manifest['source_hashes'].items():assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
rows=[];solutions=[];audited=0
for mode,results in datasets.items():
 for r in results:
  assert len(r['best'])==r['population']
  for chain,b in enumerate(r['best']):
   p=b['positions'];assert len(p)==40 and all(len(row)==3 for row in p)
   assert all(isinstance(x,int) and x>=0 for row in p for x in row)
   ext=[max(p[i][a]+d[i][a] for i in range(40)) for a in range(3)];assert ext==b['extents']
   for k,(i,j) in enumerate(pairs):
    assert any(p[i][a]+d[i][a]<=p[j][a] or p[j][a]+d[j][a]<=p[i][a] for a in range(3))
    relation=b['relations'][k];axis=relation//2;u,v=(i,j) if relation%2==0 else (j,i)
    assert 0<=relation<6 and p[u][axis]+d[u][axis]<=p[v][axis]
   score=sum(max(0,ext[a]/c[a]-1)**2 for a in range(3));assert abs(score-b['overflow'])<1e-12
   feasible=all(ext[a]<=c[a] for a in range(3));assert feasible==(r['hits'][chain] is not None)
   if feasible:solutions.append({'mode':mode,'seed':r['seed'],'chain':chain,'positions':p,'revenue':45331})
   audited+=1
  winner=min(r['best'],key=lambda b:b['overflow']);values=[b['overflow'] for b in r['best']]
  previous=min(r['history'],key=lambda h:abs(h['seconds']-.8*seconds))
  rows.append({'mode':mode,'seed':r['seed'],'best':min(values),'median':float(np.median(values)),'mean':float(np.mean(values)),'extents':winner['extents'],'feasible':sum(t is not None for t in r['hits']),'diversity':r['history'][-1]['diversity'],'iterations':r['iterations'],'cpu_seconds':r['cpu_seconds'],'late_best_gain':min(previous['best_overflow'])-min(values),'late_median_gain':float(np.median(previous['best_overflow'])-np.median(values))})
fig,axes=plt.subplots(2,2,figsize=(12,8));grid=np.linspace(0,seconds,301)
for color,(mode,results) in enumerate(datasets.items()):
 curves=[[],[],[]]
 for r in results:
  t=np.array([h['seconds'] for h in r['history']]);idx=np.clip(np.searchsorted(t,grid,side='right')-1,0,len(t)-1)
  for slot,key in enumerate(['best','median','diversity']):
   vals=[min(h['best_overflow']) if key=='best' else float(np.median(h['best_overflow'])) if key=='median' else h['diversity'] for h in r['history']]
   curves[slot].append(np.array(vals)[idx])
 for ax,values in zip(axes.flat,curves):
  ax.plot(grid,np.maximum(np.mean(values,axis=0),1e-9),label=mode,color=f'C{color}')
 finals=[row['best'] for row in rows if row['mode']==mode]
 axes[1,1].scatter([color]*4,finals,color=f'C{color}')
for ax,title in zip(list(axes.flat)[:3],['Mean seed-best excess','Mean seed-median excess','Mean sampled relation diversity']):
 ax.set(title=title,xlabel='Seconds');ax.grid(alpha=.25);ax.legend(fontsize=8)
axes[0,0].set_yscale('log');axes[0,1].set_yscale('log');axes[1,0].set_ylim(0,1)
axes[1,1].set(title='Final best excess, four seeds',xticks=range(len(modes)),xticklabels=modes);axes[1,1].set_yscale('log');axes[1,1].grid(alpha=.25)
fig.suptitle(f'BL40 gradient-guided versus random moves · {seconds:g}s per seed · four seeds per arm')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
revenue_packings=[]
for row in rows:
 result=datasets[row['mode']][row['seed']-1];scores=[];keeps=[]
 for b in result['best']:
  p=b['positions'];keep=[i for i in range(40) if all(0<=p[i][a] and p[i][a]+d[i][a]<=c[a] for a in range(3))]
  scores.append(sum(s['revenues'][str(ids[i])] for i in keep));keeps.append(keep)
 index=int(np.argmax(scores));row['best_extracted_revenue']=scores[index];row['mean_extracted_revenue']=float(np.mean(scores))
 revenue_packings.append({'mode':row['mode'],'seed':row['seed'],'chain':index,'revenue':scores[index],'packing':[{'customer':ids[i],'position':result['best'][index]['positions'][i],'dims':d[i]} for i in keeps[index]]})
report=f'''# BL40 gradient-guided discrete moves

Two arms, population20, four seeds each, {seconds:g} wall seconds/run, four workers.
Same initial populations, discrete extent objective, cooling schedule and outer
acceptance. Random20 uses existing 50% pair / 35% box / 15% group proposals.
Guided20 replaces half the one-box proposals (~17.5% of all moves) with gradient
guidance; all other moves remain random. All extra guidance cost counts against
the budget. Fresh starts; fixed orientations, all boxes selected, no exact oracle
or optimal-certificate initialization. The certificate is only a unit control.

Guidance uses normalized coordinates, squared smooth penetration (soft minimum
of axis penetration, then softplus; temperature 0.02; smoothed absolute distance)
plus squared wall violations. Analytic gradient checked by finite differences.
Choose a box with probability proportional to its gradient norm, descend along
its normalized negative gradient. Test normalized distances .01,.03,.1,.3 and
up to four nearest positive face/contact events; project candidates into walls.
Choose the lowest local surrogate energy, retaining current position as an
option. Rebuild only incident separation relations. The surrogate never replaces
the discrete objective or acceptance rule. Non-overlap is enforced by relation
reconstruction; container extent excess is still the outer objective.

This tests a specific gradient-guidance policy, not whether all possible gradients
are useful. Move choice, direction and length change together. A surrogate decrease
need not survive the discrete relation conversion. There is no continuous inclusion.

| Arm | Seed | Best excess | Median excess | Required extents | Feasible /20 | Extracted revenue | CPU s | Proposals |
|---|---:|---:|---:|---|---:|---:|---:|---:|
'''
for row in rows:report+=f"| {row['mode']} | {row['seed']} | {row['best']:.6f} | {row['median']:.6f} | {row['extents']} | {row['feasible']} | {row['best_extracted_revenue']} | {row['cpu_seconds']:.1f} | {row['iterations']} |\n"
report+='\n| Arm | Mean seed-best excess | Best excess | Mean seed-median | Mean seed-best revenue | Best revenue |\n|---|---:|---:|---:|---:|---:|\n'
for mode in modes:
 rr=[r for r in rows if r['mode']==mode]
 report+=f"| {mode} | {np.mean([r['best'] for r in rr]):.6f} | {min(r['best'] for r in rr):.6f} | {np.mean([r['median'] for r in rr]):.6f} | {np.mean([r['best_extracted_revenue'] for r in rr]):.2f} | {max(r['best_extracted_revenue'] for r in rr)} |\n"
stats={mode:{kind:{key:sum(r['move_stats'][kind][key] for r in dataset) for key in dataset[0]['move_stats'][kind]} for kind in dataset[0]['move_stats']} for mode,dataset in datasets.items()}
report+='\nMove statistics: accepted includes unchanged proposals; improvements are strict candidate-archive improvements.\n\n```json\n'+json.dumps(stats,indent=2)+'\n```\n'
report+=f'\nAll {audited} archives audited for pair separation, saved relations and exact extent/wall checks. Extracted revenue deletes every wall-crossing box at fixed coordinates, then selects the best archive per seed; it is not optimized by the search. Positive excess means infeasible, not revenue gap. Source hashes and matching initial populations verified. Four seeds are exploratory.\n'
(out/'REPORT.md').write_text(report);(out/'summary.json').write_text(json.dumps({'rows':rows,'move_stats':stats,'audited':audited,'solutions':solutions},indent=2));(out/'revenue_packings.json').write_text(json.dumps(revenue_packings,indent=2));print(report)
