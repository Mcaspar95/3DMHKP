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
fig.suptitle('BL40 · coordinated relation SA · 20 candidates/seed')
fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=160); plt.close(fig)
(out/'summary.json').write_text(json.dumps({'audit':'80 archives independently checked for pair separation, relations, extents and feasibility','rows':rows,'feasible_solutions':solutions},indent=2))
baseline=root/'experiments/BL40_relations_block_300s'
base=[json.loads((baseline/f'seed{i}.json').read_text()) for i in range(1,5)]
for a,b in zip(base,results):
    assert a['initial_extents']==b['initial_extents'], 'Initial populations differ'
fig,axes=plt.subplots(1,2,figsize=(12,4.7))
for method,dataset,style in [('300s block moves',base,'--'),('1800s block moves',results,'-')]:
    for idx,result in enumerate(dataset):
        t=[h['seconds'] for h in result['history']]; v=np.array([h['best_overflow'] for h in result['history']])
        for ax,curve in zip(axes,[np.median(v,axis=1),np.min(v,axis=1)]):
            ax.plot(t,np.maximum(curve,1e-8),style,color=f'C{idx}',label=f'{method}, seed {idx+1}')
for ax,title in zip(axes,['Median candidate archive','Best candidate archive']):
    ax.set(title=title,xlabel='Seconds',ylabel='Squared relative extent excess (log scale)');ax.set_yscale('log');ax.grid(alpha=.25)
axes[1].legend(fontsize=8,ncol=2)
fig.suptitle('BL40 block moves: 300s versus 1800s · fresh runs, stretched cooling')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
report='''# BL40 coordinated relation search

Four parallel CPU workers, seeds 1–4, 20 candidates per seed, 300 seconds each.
Identical random initial populations and objective to the 300-second block-move experiment.
Fresh runs, not continuations; cooling stretched to 1800 seconds. All 40 boxes selected, fixed orientations, no packing
oracle or certificate-derived initialization. The certificate is used only for
reconstruction validation. No optimal BKS modification.

Move mixture: 50% single-pair; 35% reposition one box and reassign its incident
relations; 15% reposition 2–4 boxes and jointly reassign their incident relations.
Selection is biased toward overfull critical paths. Proposed positions are
uniform within individual wall bounds or against another box face with random
transverse coordinates. Relations use the largest normalized separation margin.
Existing relations between untouched boxes remain unchanged. Cyclic proposals
are rejected; entire moves are accepted/rejected using the baseline Metropolis
schedule (temperature 0.025 to 0.0002). No restart or postprocessing repair.

The objective is sum(max(0,extent/container-1)^2), plus a 1e-5 normalized-extent
tie-break. Smaller is better; only zero excess is feasible. Three longest-path
passes give non-overlapping integer coordinates; exceeding any wall is failure.

| Seed | Block 300s best score | Block 1800s best score | Coordinated median | Best required extents | Feasible /20 |
|---|---:|---:|---:|---|---:|
'''
for r,b in zip(rows,base):
    report+=f"| {r['seed']} | {min(x['overflow'] for x in b['best']):.6f} | {r['minimum_overflow']:.6f} | {r['median_overflow']:.6f} | {r['best_extents']} | {r['feasible']} |\n"
report+='\nTarget extents: [50,30,30]. Nominal revenue 45,331 is achieved only upon feasibility.\n\n'
report+='All 80 archives independently audited for pairwise separation, each saved relation,\nrequired extents and wall feasibility. Initial extents match baseline seed by seed.\n\n'
report+='| Move | Proposals | Acceptance | Cyclic | Archive improvements | Mean relations changed |\n|---|---:|---:|---:|---:|---:|\n'
for name in ['single','box','group']:
    totals={key:sum(r['move_stats'][name][key] for r in results) for key in results[0]['move_stats'][name]}
    n=totals['proposals']; report+=f"| {name} | {n} | {totals['accepted']/n:.2%} | {totals['cycles']/n:.2%} | {totals['improvements']} | {totals['changed_relations']/n:.2f} |\n"
report+='\nAcceptance includes neutral or unchanged proposals; archive improvements count strict score improvements.\n\nFinal-five-minute changes in minimum/median archive score (positive means improvement):\n\n'
for result in results:
    old=min(result['history'],key=lambda h:abs(h['seconds']-1500));last=result['history'][-1]
    report+=f"- Seed {result['seed']}: {min(old['best_overflow'])-min(last['best_overflow']):.6g} / {np.median(old['best_overflow'])-np.median(last['best_overflow']):.6g}.\n"
report+='\nThese are four runs of one chosen move mixture, not a parameter sweep or proof of convergence.\nThe time budget is six times longer; proposal mixture and geometry rules are unchanged.\nSee comparison.png for solid 1800-second versus dashed 300-second trajectories.\n'
report=report.replace('300 seconds each', f"{json.loads((out/'manifest.json').read_text())['seconds']:g} seconds each")
(out/'REPORT.md').write_text(report)
print(report)
