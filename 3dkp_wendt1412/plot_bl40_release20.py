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
 a,b,z=[datasets[m][seed]['initial_extents'] for m in modes]
 assert a==b and b==z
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
axes[1,1].set(title='Final best excess, four seeds',xticks=range(3),xticklabels=modes);axes[1,1].set_yscale('log');axes[1,1].grid(alpha=.25)
fig.suptitle(f'BL40 group-transfer repair, population 20 · {seconds:g}s per seed · four seeds per arm')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
report=f'''# BL40 group-transfer repair comparison at population 20

Three arms, four seeds each, {seconds:g} wall seconds per run, four CPU workers
at a time. Equal allocated worker time per arm; actual CPU seconds are reported.
Mode order rotates across seeds. All arms use the same local block-move mixture,
objective and cooling schedule. All 20 initial candidates match across all arms. Search RNG is
seeded separately from initialization. These are fresh runs, not continuations.

All arms have 20 candidates. Compact20 uses the original compactness group
selector. Released20 uses exactly the same group selection and transfer rules,
then performs up to 32 additional relation proposals before outer acceptance.
Donor group internal relations stay fixed. The repair selects an edge from an
overfull longest path outside those frozen internals, favoring outside-to-outside
edges with probability 0.7 when available. It reassigns axis/direction, rejects
cycles, and uses a short Metropolis walk with temperature max(outer_temperature,
0.002), returning the best encountered state including the initial transfer.
No constraints are permanently removed: every output still has one separation
relation per box pair. Repair work counts against the 300-second budget; no
packing oracle, rotations, box deletion or certificate warm start is used.

Both cooperative arms protect four independent explorers and attempt transfers
on 10% of proposals for the other 16 candidates. Identical elite selection and
outer acceptance. Independent20 is the cheaper block-move baseline. Fresh runs.

Score is squared relative extent excess, with a small extent tie-break during
search. Only zero excess is feasible; positive scores are not revenue gaps.
Diversity is the mean relation mismatch fraction over a fixed sample of archive
pairs; it is a diagnostic, not a measure of proximity to a feasible packing.

| Arm | Seed | Best excess | Median excess | Required extents | Feasible | CPU seconds |
|---|---:|---:|---:|---|---:|---:|
'''
for row in rows:report+=f"| {row['mode']} | {row['seed']} | {row['best']:.6f} | {row['median']:.6f} | {row['extents']} | {row['feasible']} | {row['cpu_seconds']:.1f} |\n"
report+='\n| Arm | Mean seed-best | Best overall | Mean seed-median | Total feasible | Final mean diversity |\n|---|---:|---:|---:|---:|---:|\n'
for mode in modes:
 rr=[r for r in rows if r['mode']==mode]
 report+=f"| {mode} | {np.mean([r['best'] for r in rr]):.6f} | {min(r['best'] for r in rr):.6f} | {np.mean([r['median'] for r in rr]):.6f} | {sum(r['feasible'] for r in rr)} | {np.mean([r['diversity'] for r in rr]):.4f} |\n"
transfer={}
for mode in ['compact20','released20']:
 transfer[mode]={key:sum(r['move_stats']['transfer'][key] for r in datasets[mode]) for key in datasets[mode][0]['move_stats']['transfer']}
report+='\nTransfer statistics (acceptance includes unchanged/neutral proposals):\n\n```json\n'+json.dumps(transfer,indent=2)+'\n```\n'
repair={key:sum(r['repair_stats'][key] for r in datasets['released20']) for key in datasets['released20'][0]['repair_stats']}
report+='\nRepair totals (accepted counts are inner steps; improved means better than the initial transfer, not necessarily better than the recipient):\n\n```json\n'+json.dumps(repair,indent=2)+'\n```\n'
report+=f'\nIndependent audit passed {audited} archives: all saved relations, pairwise separation, extents and wall-feasibility classifications. Source hashes and matching initial populations verified. Target container [50,30,30]. Four seeds provide exploratory evidence, not statistical proof of superiority.\n'
(out/'REPORT.md').write_text(report);(out/'summary.json').write_text(json.dumps({'rows':rows,'transfers':transfer,'repair':repair,'audited':audited,'solutions':solutions},indent=2));print(report)
