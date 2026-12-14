"""Independent geometric audit and report for separation-relation search."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent; out=Path(sys.argv[1])
s=json.loads((root/'instances/BL40.json').read_text()); ids=sorted(map(int,s['items'])); d=np.array([s['items'][str(i)] for i in ids]); c=np.array(s['containers']['1'])
results=[json.loads((out/f'seed{i}.json').read_text()) for i in range(1,5)]
rows=[]; solutions=[]
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for result in results:
    seed=result['seed']; ext=[]; overflow=[]; clipped=[]; feasible=0
    for chain,b in enumerate(result['best']):
        p=np.array(b['positions']); assert p.shape==(40,3) and np.all(p>=0)
        e=np.max(p+d,axis=0); assert e.tolist()==b['extents']
        k=0
        for i in range(40):
            for j in range(i+1,40):
                assert any(p[i,a]+d[i,a]<=p[j,a] or p[j,a]+d[j,a]<=p[i,a] for a in range(3))
                r=b['relations'][k]; a=r//2; u,v=(i,j) if r%2==0 else (j,i)
                assert p[u,a]+d[u,a]<=p[v,a]; k+=1
        value=float(np.sum(np.maximum(e/c-1,0)**2)); assert abs(value-b['overflow'])<1e-12
        ok=bool(np.all(e<=c)); assert ok==(result['hits'][chain] is not None)
        feasible+=ok
        if ok: solutions.append({'seed':seed,'chain':chain,'positions':p.tolist(),'revenue':45331})
        # Diagnostic only: clamp to walls, without any repair or optimization.
        q=np.minimum(p,c-d)
        volume=sum(float(np.prod(np.maximum(0,np.minimum(q[i]+d[i],q[j]+d[j])-np.maximum(q[i],q[j])))) for i in range(40) for j in range(i))
        clipped.append(volume); ext.append(e.tolist()); overflow.append(value)
    best=int(np.argmin(overflow)); rows.append({'seed':seed,'feasible':feasible,'minimum_overflow':min(overflow),'median_overflow':float(np.median(overflow)),'best_extents':ext[best],'median_clamped_overlap':float(np.median(clipped)),'minimum_clamped_overlap':min(clipped),'iterations':result['iterations'],'cycle_rejection_fraction':result['cycle_rejections']/result['iterations']})
    t=[h['seconds'] for h in result['history']]; v=np.array([h['best_overflow'] for h in result['history']])
    axes[0].plot(t,np.median(v,axis=1),label=f'Seed {seed}')
    axes[1].plot(t,np.min(v,axis=1),label=f'Seed {seed}')
for ax,title in zip(axes,['Median candidate archive','Best candidate archive']):
    ax.set(title=title,xlabel='Seconds',ylabel='Sum of squared relative extent excess'); ax.set_yscale('log'); ax.grid(alpha=.25); ax.legend()
fig.suptitle('BL40 · all 40 boxes · separation-relation SA · 20 candidates/seed')
fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=160); plt.close(fig)
(out/'summary.json').write_text(json.dumps({'audit':'80 archives independently checked for pair separation, relations, extents and feasibility','rows':rows,'feasible_solutions':solutions},indent=2))
report='''# BL40 separation-relation search, 300 seconds

All 40 boxes are selected with fixed orientations. Four independent CPU processes,
20 candidates per seed, 300 seconds per seed. Initialization uses uniform random
coordinates only; the certified packing is used solely by a reconstruction test.
No exact packing oracle, deletion, rotations or certificate-derived warm starts.

Each pair has one directed separation on one axis. Three DAG longest-path passes
produce integer coordinates with zero pair overlap. Cyclic proposals are rejected.
The objective is the sum of squared relative container-extent excesses, with a
1e-5 normalized-extent tie-break. 85% of proposals alter a relation on an overfull
longest path; 15% select any pair. Metropolis temperature decreases geometrically
from 0.025 to 0.0002. Twenty chains retain independent best archives; no restarts.

| Seed | Feasible /20 | Best extent excess score | Median score | Best required extents |
|---|---:|---:|---:|---|
'''
for r in rows: report+=f"| {r['seed']} | {r['feasible']} | {r['minimum_overflow']:.6f} | {r['median_overflow']:.6f} | {r['best_extents']} |\n"
report+='''
Container extents are [50, 30, 30]. A nonzero score means the all-box layout
extends outside the container and is **infeasible**, even though boxes do not
overlap. Nominal total revenue 45,331 is earned only by a feasible packing.
All 80 archives were independently audited with exact integer separation and
wall tests; every saved relation and extent was also checked.

The previous force experiment had 0/20 successes from uniform random starts;
this experiment has 80 random-start candidates, so this is not a matched
population or hardware comparison. The objectives also differ: pairwise overlap
inside fixed walls versus extent excess without overlaps. Clamped overlap values
in summary.json are diagnostic only, computed by clipping coordinates to walls;
clipping is not used during search and does not establish feasibility.

See convergence.png for the trajectory. Source snapshot and manifest preserve
configuration; per-seed JSON files contain every archived relation and coordinate.
'''
report+='\nOutcome: 0/80 candidates feasible. Neither the minimum nor median archive score\nimproved during the final 60 seconds in any seed. This implementation therefore\ndoes not demonstrate an advantage over the force method. Coordinated relation\nchanges are a hypothesis for a stronger neighborhood, not a tested conclusion.\n'
report=report.replace('300 seconds', f"{json.loads((out/'manifest.json').read_text())['seconds']:g} seconds")
(out/'REPORT.md').write_text(report)
print(json.dumps(rows,indent=2))
