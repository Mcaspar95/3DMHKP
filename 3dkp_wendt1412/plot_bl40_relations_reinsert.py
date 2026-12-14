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
fig.suptitle('BL40 · best-of-eight reinsertion · 20 candidates/seed')
fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=160); plt.close(fig)
(out/'summary.json').write_text(json.dumps({'audit':'80 archives independently checked for pair separation, relations, extents and feasibility','rows':rows,'feasible_solutions':solutions},indent=2))
base=[json.loads((root/'experiments/BL40_relations_block_300s'/f'seed{i}.json').read_text()) for i in range(1,5)]
for b,r in zip(base,results): assert b['initial_extents']==r['initial_extents']
fig,axes=plt.subplots(1,2,figsize=(12,4.8))
for name,dataset,style in [('Previous block moves',base,'--'),('Best-of-eight reinsertion',results,'-')]:
    for i,result in enumerate(dataset):
        t=[h['seconds'] for h in result['history']]; v=np.array([h['best_overflow'] for h in result['history']])
        for ax,curve in zip(axes,[np.median(v,axis=1),np.min(v,axis=1)]):
            ax.plot(t,np.maximum(curve,1e-8),style,color=f'C{i}',label=f'{name}, seed {i+1}')
for ax,title in zip(axes,['Median candidate archive','Best candidate archive']):
    ax.set(title=title,xlabel='Seconds',ylabel='Squared relative extent excess (log scale)');ax.set_yscale('log');ax.grid(alpha=.25);ax.axvline(300,color='gray',alpha=.4)
axes[1].legend(fontsize=7,ncol=2)
fig.suptitle('BL40 · one-box reinsertion, 600s versus previous block moves, 300s')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
report='''# BL40 best-of-eight one-box reinsertion

Four parallel CPU workers; four seeds, 20 candidates each, 600 seconds per seed.
Fresh starts with the same initial populations as earlier experiments. Cooling
is stretched over 600 seconds, not resumed from earlier runs; the 300-second
checkpoint therefore uses a warmer temperature than the old 300-second endpoint.
This compares implementations under wall-time budgets, not a controlled ablation
of one change: move proportions, move construction and schedule differ.
All 40 boxes remain selected, fixed orientations, no exact packing oracle or
certificate-derived warm start. The optimal BKS remains unchanged.

25% of proposals use the original single-pair move. 75% remove all relations
incident to one box, compact the other 39 using their unchanged DAG relations,
and evaluate eight reinsertion targets. Targets include the previous clipped
position, a uniform random position, and six combinations of wall/box-face
coordinates. Every incident relation is recomputed using normalized separation
margin. The best of eight proposals is accepted by the existing Metropolis rule.
This is an optimization heuristic; the asymmetric best-of-eight proposal is not
claimed to sample a Boltzmann equilibrium distribution. Selection favors boxes
on overfull critical paths. No restarts or group moves.

Objective is sum(max(0,extent/container-1)^2), with the same 1e-5 extent tie-break.
Only zero excess is feasible. Positive scores are not revenue gaps.

| Seed | Previous block 300s best | New at ~300s | New 600s best | New median | Required extents | Feasible /20 |
|---|---:|---:|---:|---:|---|---:|
'''
for row,result,b in zip(rows,results,base):
    checkpoint=max((h for h in result['history'] if h['seconds']<=300),key=lambda h:h['seconds'])
    row['at_300_seconds']=checkpoint['seconds'];row['at_300_best']=min(checkpoint['best_overflow'])
    report+=f"| {row['seed']} | {min(x['overflow'] for x in b['best']):.6f} | {row['at_300_best']:.6f} | {row['minimum_overflow']:.6f} | {row['median_overflow']:.6f} | {row['best_extents']} | {row['feasible']} |\n"
report+='\nTarget: [50,30,30]. All archives independently audited for separation, saved relations, extents and walls.\n\n'
report+='| Move | Proposals | Graph evaluations | Acceptance | Strict archive improvements | Mean changed relations |\n|---|---:|---:|---:|---:|---:|\n'
for name in ['single','reinsert']:
    totals={key:sum(r['move_stats'][name][key] for r in results) for key in results[0]['move_stats'][name]};n=totals['proposals']
    report+=f"| {name} | {n} | {totals['evaluations']} | {totals['accepted']/n:.2%} | {totals['improvements']} | {totals['changed_relations']/n:.2f} |\n"
report+='\nAcceptance includes neutral/unchanged proposals. Reinsertion uses nine graph evaluations: one compaction and eight candidate layouts.\n\nLast-minute improvement in best / median score:\n\n'
for result in results:
    old=min(result['history'],key=lambda h:abs(h['seconds']-540));last=result['history'][-1]
    report+=f"- Seed {result['seed']}: {min(old['best_overflow'])-min(last['best_overflow']):.6g} / {np.median(old['best_overflow'])-np.median(last['best_overflow']):.6g}.\n"
report+='\nSee comparison.png (solid=new, dashed=previous). Four seeds do not establish universal superiority or failure.\n'
(out/'REPORT.md').write_text(report)
(out/'summary.json').write_text(json.dumps({'audit':'80 archives independently checked','rows':rows,'feasible_solutions':solutions},indent=2))
print(report)
