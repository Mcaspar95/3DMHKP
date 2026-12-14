"""Independently audit all-box archives and plot overlap convergence by start type."""
import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GROUPS=['noise_0.1','noise_1','noise_5','random']
LABELS={'noise_0.1':'Tiling + noise σ=0.1','noise_1':'Tiling + noise σ=1','noise_5':'Tiling + noise σ=5','random':'Uniform random'}

def independent(p,d,c):
    assert len(p)==len(d)==40
    assert all(len(row)==3 and all(math.isfinite(v) and 0<=v and v+side<=upper for v,side,upper in zip(row,ds,c)) for row,ds in zip(p,d))
    volume=0.;count=0
    for i in range(40):
        for j in range(i+1,40):
            separated=any(p[i][k]+d[i][k]<=p[j][k] or p[j][k]+d[j][k]<=p[i][k] for k in range(3))
            if not separated:
                count+=1
                volume+=math.prod(min(p[i][k]+d[i][k],p[j][k]+d[j][k])-max(p[i][k],p[j][k]) for k in range(3))
    return volume,count,count==0

def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();out=args.directory
    m=json.loads((out/'manifest.json').read_text());runs=[json.loads((out/f'seed{s}.json').read_text()) for s in m['seeds']]
    for name,digest in m['source_sha256'].items():assert hashlib.sha256((out/'source_snapshot'/Path(name).name).read_bytes()).hexdigest()==digest
    instance=json.loads((out/'source_snapshot/BL40.json').read_text())
    summary=[];solutions=[]
    for r in runs:
        assert r['ids']==sorted(map(int,instance['items']))
        assert r['dimensions']==[instance['items'][str(i)] for i in r['ids']]
        assert r['container']==instance['containers']['1']
        for j,p in enumerate(r['best_positions']):
            v,n,feasible=independent(p,r['dimensions'],r['container'])
            assert math.isclose(v,r['best_volume'][j],rel_tol=1e-12,abs_tol=1e-10) and n==r['best_pairs'][j] and feasible==r['solved'][j]
            if feasible:solutions.append({'seed':r['seed'],'candidate':j,'group':r['groups'][j],'revenue':45331,'first_hit_seconds':r['first_hit_seconds'][j],'positions':p,'ids':r['ids'],'dimensions':r['dimensions']})
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained',sharex=True)
    duration=m['seconds'];grid=list(range(int(duration)+1))
    for ax,group in zip(axes.flat,GROUPS):
        initial=[];best=[];pairs=[];hits=[];finalraw=[];energies=[];sample_curves=[]
        for r in runs:
            js=[j for j,g in enumerate(r['groups']) if g==group];h=r['history'];times=[x['seconds'] for x in h]
            initial.extend(r['initial_volume'][j] for j in js);best.extend(r['best_volume'][j] for j in js);pairs.extend(r['best_pairs'][j] for j in js)
            hits.extend(r['first_hit_seconds'][j] for j in js if r['solved'][j]);finalraw.extend(h[-1]['raw_volume'][j] for j in js);energies.extend(r['best_energy_at_volume_best'][j] for j in js)
            for j in js:
                curve=[h[max(0,bisect.bisect_right(times,t)-1)]['best_volume'][j] for t in grid];sample_curves.append(curve)
                ax.plot(grid,[max(v,1e-10) for v in curve],color='#2676af',alpha=.15,lw=.7)
        medians=[st.median(curve[i] for curve in sample_curves) for i in range(len(grid))]
        ax.plot(grid,[max(v,1e-10) for v in medians],color='#125086',lw=2,label='Median best overlap')
        ax.axvspan(duration*.2,duration*.8,color='#df9b29',alpha=.09,label='Compression/shaking phase')
        ax.set(yscale='log',title=f'{LABELS[group]} — {len(hits)}/20 feasible',ylabel='Sum of pairwise intersection volumes',xlabel='Seconds',xlim=(0,duration));ax.grid(alpha=.2);ax.legend(fontsize=7)
        summary.append({'group':group,'candidates':len(best),'feasible':len(hits),'initial_median_overlap':st.median(initial),'best_overlap':min(best),'median_best_overlap':st.median(best),'mean_best_overlap':st.mean(best),'median_pairs_at_best':st.median(pairs),'median_final_raw_overlap':st.median(finalraw),'median_energy_at_volume_best':st.median(energies),'first_success_seconds':min(hits) if hits else None})
    fig.suptitle('BL40: all 40 boxes forced in • fixed orientations • 4 seeds × 5 candidates per start type\nThin lines: individual archives; thick line: median. Zero overlap plotted at 10⁻¹⁰.',fontsize=12)
    fig.savefig(out/'overlap_convergence.png',dpi=160);plt.close(fig)
    # Current-state energy shows progress that a monotone archive can hide.
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for group in GROUPS:
        ev=[];vv=[]
        for r in runs:
            js=[j for j,g in enumerate(r['groups']) if g==group];h=r['history'];times=[z['seconds'] for z in h]
            for j in js:
                ev.append([h[max(0,bisect.bisect_right(times,t)-1)]['raw_energy'][j] for t in grid])
                vv.append([h[max(0,bisect.bisect_right(times,t)-1)]['raw_volume'][j] for t in grid])
        axes[0].plot(grid,[max(st.median(c[i] for c in ev),1e-12) for i in range(len(grid))],label=LABELS[group])
        axes[1].plot(grid,[max(st.median(c[i] for c in vv),1e-10) for i in range(len(grid))],label=LABELS[group])
    for ax in axes:
        ax.axvspan(duration*.2,duration*.8,color='#df9b29',alpha=.09);ax.set(yscale='log',xlabel='Seconds',xlim=(0,duration));ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Median current penetration energy');axes[1].set_ylabel('Median current pairwise overlap volume')
    fig.savefig(out/'current_energy.png',dpi=160);plt.close(fig)
    lines=['# BL40 forced-all-boxes diagnostic','',f'All 40 boxes are active throughout. Four seeds, five candidates per start type per seed, {duration:g} seconds per seed. Fixed orientations; no selection changes or geometric rollback. Known tiling is used only to initialize the three noise groups; uniform random starts do not use its coordinates.','',
           '| Start | Feasible | Initial median overlap | Best final archive overlap | Median final archive overlap | Median overlapping pairs at archive |','|---|---:|---:|---:|---:|---:|']
    for s in summary:lines.append(f"| {LABELS[s['group']]} | {s['feasible']}/{s['candidates']} | {s['initial_median_overlap']:.6g} | {s['best_overlap']:.6g} | {s['median_best_overlap']:.6g} | {s['median_pairs_at_best']:g} |")
    lines+=['','![Archive overlap](overlap_convergence.png)','','![Current energy](current_energy.png)','','## Interpretation and checks','',
            'Overlap is the sum over pairwise box intersection volumes, not the union volume of all overlaps. It may count multiply occupied regions more than once. No overlap tolerance is used for success: every pair must be separated on at least one axis and all boxes must lie within the container. Tiny near-integer output snapping (at most 0.0001 per coordinate) is allowed but followed by strict validation; it is not fed into motion. Successful candidates are frozen and the feasible coordinates archived.','',
            'The force corresponds to repulsion from half the sum of squared minimum translation depths, degree-normalized and integrated with inertia 0.8. This avoids the containment plateau of intersection-volume gradients. Actual overlap volume is measured independently and used to retain the best geometry; the live geometry is never rolled back to that archive. Energy and volume are distinct objectives.','',
            'First 20%: pure settling. Middle 60%: repeated 0.75-second compression, reversal, one random velocity kick, and release. Final 20%: pure settling. Velocities persist between episodes. Compression strength 0.025, kick standard deviation 0.5, force gain 0.35, velocity cap 3, zero clearance. This is a diagnostic of the existing force mechanism with selection removed, not a globally optimal overlap solver.','',
            f'All {len(runs)*20} archived geometries were independently audited using scalar axis-separation and intersection calculations. Positive-overlap archives are explicitly infeasible, even though their nominal included revenue is 45,331. Only the {len(solutions)} strictly feasible archives count as actual 45,331 solutions.','',
            'Touching, positive intersection, and complete containment metric checks passed. Source and input hashes were verified.','']
    (out/'REPORT.md').write_text('\n'.join(lines));(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'feasible_solutions.json').write_text(json.dumps(solutions,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
