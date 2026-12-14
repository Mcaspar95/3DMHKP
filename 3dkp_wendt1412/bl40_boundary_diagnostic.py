"""Paired boundary intervention on frozen archives; not an optimizer benchmark."""
import itertools,json,random,time,hashlib,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bl40_groups20 import data,evaluate,transfer,choose_elites,from_positions,audit
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments/BL40_boundary_diagnostic'

def check(p,d,c):
    assert all(isinstance(x,int) and x>=0 for row in p for x in row)
    for i in range(len(d)):
        for j in range(i):
            assert any(p[i][a]+d[i][a]<=p[j][a] or p[j][a]+d[j][a]<=p[i][a] for a in range(3))
    return all(p[i][a]+d[i][a]<=c[a] for i in range(len(d)) for a in range(3))

def main():
 OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source_snapshot.py')
 ids,d,c=data();pairs=list(itertools.combinations(range(40),2));records=[];winners=[];started=time.perf_counter()
 bks=hashlib.sha256((ROOT/'instances/BL40.bks.json').read_bytes()).hexdigest()
 for mode in ['compact20','targeted20']:
  for seed in range(1,5):
   src=ROOT/'experiments/BL40_groups20_300s'/mode/f'seed{seed}.json';s=json.loads(src.read_text())
   states=[[b['relations'],evaluate(b['relations'],pairs,d,c)] for b in s['best']];elites=choose_elites(states);rng=random.Random(9000+seed)
   for attempt in range(100):
    recipient=rng.randrange(16);donor=rng.choice([i for i in elites if i!=recipient]);r,ev=states[recipient];dr,de=states[donor]
    proposal,group=transfer(r,ev,states[donor],pairs,d,c,rng,targeted=mode=='targeted20')
    rec={'mode':mode,'seed':seed,'attempt':attempt,'recipient':recipient,'donor':donor,'group':group,'recipient_excess':ev[1]}
    if not group: records.append(rec);continue
    g=set(group);internal=[k for k,(i,j) in enumerate(pairs) if i in g and j in g];cross=[k for k,(i,j) in enumerate(pairs) if (i in g)!=(j in g)];keep=[k for k in range(len(pairs)) if k not in set(cross)]
    original=evaluate(proposal,pairs,d,c);assert original is not None
    oldboundary=r.copy()
    for k in internal:oldboundary[k]=dr[k]
    old=evaluate(oldboundary,pairs,d,c)
    # Remove every boundary edge: longest paths are a rigorous relaxation bound.
    relaxed=evaluate([oldboundary[k] for k in keep],[pairs[k] for k in keep],d,c);assert relaxed is not None
    lo=[min(de[2][j][a] for j in group) for a in range(3)];span=[max(de[2][j][a]+d[j][a] for j in group)-lo[a] for a in range(3)]
    offsets=[list(x) for x in itertools.product(*[(0,c[a]-span[a]) for a in range(3)])]
    offsets.append([min(max(min(ev[2][j][a] for j in group),0),c[a]-span[a]) for a in range(3)])
    for _ in range(7):
     offset=[]
     for a in range(3):
      j=rng.choice([j for j in range(40) if j not in g]);v=rng.choice([ev[2][j][a]+d[j][a],ev[2][j][a]-span[a]])
      offset.append(min(max(v,0),c[a]-span[a]))
     offsets.append(offset)
    best_r=proposal;best=original
    for offset in offsets:
     p=[row.copy() for row in ev[2]]
     for j in group:p[j]=[de[2][j][a]-lo[a]+offset[a] for a in range(3)]
     candidate=oldboundary.copy()
     for k,v in zip(cross,from_positions(p,d,[pairs[k] for k in cross])):candidate[k]=v
     trial=evaluate(candidate,pairs,d,c);assert trial is not None
     if trial[0]<best[0]:best=trial;best_r=candidate
    assert all(best_r[k]==dr[k] for k in internal)
    assert all(best_r[k]==r[k] for k in keep if k not in internal)
    assert relaxed[1]<=best[1]+1e-12
    feasible=check(best[2],d,c)
    rec.update(original_excess=original[1],old_boundary_excess=None if old is None else old[1],old_boundary_cycle=old is None,relaxed_lower_bound=relaxed[1],best_boundary_excess=best[1],best_extents=best[3],feasible=feasible)
    records.append(rec)
    winners.append({'record_index':len(records)-1,'relations':best_r,'positions':best[2]})
   print(mode,seed,'complete',flush=True)
 (OUT/'records.json').write_text(json.dumps(records));(OUT/'winners.json').write_text(json.dumps(winners))
 summary={}
 for mode in ['compact20','targeted20']:
  allr=[r for r in records if r['mode']==mode];valid=[r for r in allr if r['group']]
  summary[mode]={'attempts':len(allr),'valid_groups':len(valid),'empty':len(allr)-len(valid),
   'old_boundary_cycles':sum(r['old_boundary_cycle'] for r in valid),
   'lower_bound_infeasible':sum(r['relaxed_lower_bound']>0 for r in valid),
   'lower_bound_prevents_excess_improvement':sum(r['relaxed_lower_bound']>=r['recipient_excess']-1e-12 for r in valid),
   'original_improves_recipient':sum(r['original_excess']<r['recipient_excess']-1e-12 for r in valid),
   'boundary_search_improves_recipient':sum(r['best_boundary_excess']<r['recipient_excess']-1e-12 for r in valid),
   'boundary_search_improves_original':sum(r['best_boundary_excess']<r['original_excess']-1e-12 for r in valid),
   'feasible':sum(r['feasible'] for r in valid),
   'median_original_delta':float(np.median([r['original_excess']-r['recipient_excess'] for r in valid])),
   'median_boundary_delta':float(np.median([r['best_boundary_excess']-r['recipient_excess'] for r in valid]))}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
 fig,axes=plt.subplots(1,2,figsize=(11,4.5))
 for ax,mode in zip(axes,summary):
  valid=[r for r in records if r['mode']==mode and r['group']]
  ax.scatter([r['original_excess']-r['recipient_excess'] for r in valid],[r['best_boundary_excess']-r['recipient_excess'] for r in valid],s=12,alpha=.5)
  ax.axhline(0,color='black',lw=.7);ax.axvline(0,color='black',lw=.7);ax.set(title=mode,xlabel='Original transfer excess minus recipient',ylabel='Best boundary variant excess minus recipient');ax.grid(alpha=.2)
 fig.suptitle('Same transferred group: original versus 16 additional boundary placements')
 fig.tight_layout();fig.savefig(OUT/'boundary_comparison.png',dpi=160);plt.close(fig)
 report='''# BL40 boundary compatibility diagnostic

Frozen final archives from the population-20 experiment; 100 sampled transfers
per seed per selector, 800 total attempts. This is a paired diagnostic, not an
equal-time optimization benchmark. Donor and recipient archives are unchanged.
For each nonempty group, compare original transfer, donor internal relations
with recipient boundary relations retained, and best of original plus 16 new
boundary placements (eight container corners, recipient group origin, seven
random face combinations). Internal donor and outside-to-outside recipient
relations remain fixed. No boundary repair oracle is used.

Removing all group-to-rest constraints gives a rigorous lower bound on required
extents. If this relaxed layout already exceeds a wall, no choice of boundary
relations can make this particular donor group and fixed remainder feasible.
This does not rule out changing additional boxes or their internal relations.
A lower bound at least as large as recipient excess rules out a strict excess
improvement (though the search tie-break could change). The bound says nothing
about feasibility when zero; omitted separation constraints still need restoring.

Counts below are among nonempty groups. Best boundary geometries independently
checked for pair separation and wall feasibility; all copied/frozen relations
and relaxation-bound inequalities asserted. Positive excess is infeasible, not
a revenue gap. Final archives are selected states, not the original live search
states; results cannot be interpreted as transfer success probabilities during
search. Best-of-17 has more evaluations and selection advantage by construction.

'''
 report+='```json\n'+json.dumps(summary,indent=2)+'\n```\n'
 (OUT/'REPORT.md').write_text(report)
 assert bks==hashlib.sha256((ROOT/'instances/BL40.bks.json').read_bytes()).hexdigest()
 (OUT/'completion.json').write_text(json.dumps({'status':'complete','seconds':time.perf_counter()-started,'audited':len(winners),'bks_unchanged':True}))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
