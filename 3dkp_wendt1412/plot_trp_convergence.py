"""Audit saved geometry and plot comparable best-of-population convergence."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS={'continuous':'Adam','binary_sa':'Binary SA','cycles':'Compression–release'}
COLORS={'continuous':'#386cb0','binary_sa':'#d98220','cycles':'#28916a'}

def audit(boxes,instance):
    ids=[b['i'] for b in boxes];assert len(set(ids))==len(ids)
    for b in boxes:
        assert b['dims']==instance['items'][str(b['i'])]
        assert all(0<=p and p+d<=c for p,d,c in zip(b['pos'],b['dims'],instance['container']))
    for i,a in enumerate(boxes):
        for b in boxes[i+1:]:
            assert any(a['pos'][k]+a['dims'][k]<=b['pos'][k] or b['pos'][k]+b['dims'][k]<=a['pos'][k] for k in range(3))
    return sum(instance['revenues'][str(i)] for i in ids)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();out=args.directory
    manifest=json.loads((out/'manifest.json').read_text());instance=json.loads((out/'source_snapshot/instance.json').read_text())
    for name,digest in manifest['source_sha256'].items():assert hashlib.sha256((out/'source_snapshot'/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((out/'source_snapshot/instance.json').read_bytes()).hexdigest()==manifest['instance_sha256']
    runs={};summary=[]
    for method in LABELS:
        runs[method]=[]
        for seed in manifest['seeds']:
            r=json.loads((out/f'{method}_seed{seed}.json').read_text())
            if method=='cycles':
                for pp,aa,rr in zip(r['best_positions'],r['best_active'],r['best_revenues']):
                    boxes=[{'i':i,'pos':p,'dims':d} for i,p,d,a in zip(r['ids'],pp,r['dimensions'],aa) if a]
                    assert audit(boxes,instance)==rr
                curve=[(h['seconds'],max(h['best_revenues'])) for h in r['history']]
                r['profit']=max(r['best_revenues'])
            else:
                assert audit(r['packing']['1'],instance)==r['profit']
                curve=[(h['seconds'],h['profit']) for h in r['history']]
            assert all(b[1]>=a[1] for a,b in zip(curve,curve[1:]));assert r['profit']<=2900
            r['curve']=curve;r['seed']=seed;runs[method].append(r)
        values=[r['profit'] for r in runs[method]]
        summary.append({'method':method,'revenues':values,'mean':st.mean(values),'best':max(values),'mean_gap_percent':100*(2900-st.mean(values))/2900,'optimum_runs':values.count(2900)})
    winners=[]
    for r in runs['cycles']:
        index=r['best_revenues'].index(r['profit'])
        boxes=[{'i':i,'pos':p,'dims':d} for i,p,d,a in zip(r['ids'],r['best_positions'][index],r['dimensions'],r['best_active'][index]) if a]
        winners.append({'seed':r['seed'],'chain':index,'revenue':r['profit'],'first_optimum_seconds':next((h['seconds'] for h in r['history'] if max(h['best_revenues'])==2900),None),'strictly_feasible':True,'packing':boxes})
    (out/'dynamics_best_packings.json').write_text(json.dumps(winners,indent=2))
    duration=manifest['seconds_per_run'];grid=list(range(int(duration)+1))
    def at(curve,t):
        i=bisect.bisect_right([x[0] for x in curve],t)-1
        return curve[max(0,i)][1]
    fig,axes=plt.subplots(2,1,figsize=(10,8),layout='constrained',sharex=True)
    for method,rows in runs.items():
        samples=[[at(r['curve'],t) for r in rows] for t in grid]
        axes[0].step(grid,[st.mean(v) for v in samples],where='post',color=COLORS[method],label=LABELS[method],lw=2)
        axes[0].fill_between(grid,[min(v) for v in samples],[max(v) for v in samples],step='post',color=COLORS[method],alpha=.13)
        for r in rows:axes[0].step([x[0] for x in r['curve']]+[duration],[x[1] for x in r['curve']]+[r['profit']],where='post',color=COLORS[method],alpha=.22,lw=.7)
    axes[0].set(title='Mean of four run incumbents (each run searches 20 candidates); shading = seed range',ylabel='Best feasible revenue per run')
    for r in runs['cycles']:
        h=r['history'];axes[1].step([x['seconds'] for x in h],[st.mean(x['best_revenues']) for x in h],where='post',label=f"Seed {r['seed']}")
    axes[1].set(title='Compression–release: mean of all 20 chain incumbents in each run',ylabel='Population-mean feasible revenue',xlabel='Elapsed seconds per run')
    for ax in axes:
        ax.axhline(2900,color='#444',ls='--',lw=1,label='Certified optimum 2,900');ax.set_xlim(0,duration);ax.set_ylim(0,3000);ax.grid(alpha=.18);ax.legend(fontsize=8,loc='lower right')
    fig.suptitle('TRP20 • fixed orientations • four seeds • 300 seconds per method and seed',fontsize=13)
    fig.savefig(out/'convergence.png',dpi=160);plt.close(fig)
    lines=['# Certified TRP20 convergence','', 'Four seeds, 20 candidates per seed, 300 seconds per method and seed. Four worker processes share the Metal GPU. All runs start fresh; certificate coordinates are used only in a separate feasibility regression check.','', '| Method | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | Best | Mean gap | Optimum hits |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:lines.append('| '+LABELS[s['method']]+' | '+' | '.join(f'{v:,.0f}' for v in s['revenues'])+f" | {s['mean']:,.2f} | {s['best']:,.0f} | {s['mean_gap_percent']:.2f}% | {s['optimum_runs']}/4 |")
    lines+=['','![Convergence](convergence.png)','','## Interpretation and protocol','','The upper chart averages each run’s best feasible packing across four seeds; it is not a mean over individual candidates. The lower chart shows individual-chain archive means for compression–release. Exact optimality is certified at 2,900 by the separate volume/revenue-density proof and verified tiling. Fixed orientations are those recorded in the generated instance.','','Adam and binary SA retain their existing threshold/deletion extraction, which is not fed back into search. Compression–release starts from the same random initialization’s feasible subsets, then requires each entire proposed selection to be feasible before accepting it. Thus these are comparisons of complete search pipelines, not an isolated optimizer ablation.','','Numerical contact handling: all methods may snap coordinates within 0.0001 of an integer during extraction, followed by strict geometry checking. This is a tiny coordinate correction, not an overlap tolerance; real remaining overlaps are rejected or handled by the pre-existing deletion extractor. Compression–release uses zero clearance and zero GPU feasibility margin, since any positive clearance excludes the perfect tiling. Snapped accepted positions feed back into the dynamics search; extraction does not feed back into Adam/SA. No optimal positions are supplied to any solver.','','Dynamics retains 0.75-second insertion/replacement episodes, inertia 0.8, force gain 0.35, compression 0.025, random-corner reversal and shaking 0.5, then release. Selection temperature is scaled to this instance’s revenue: 5% of total revenue, cooling to 2% of that initial temperature. Full-span dimensions and much smaller container dimensions change the relative scale of the unchanged spatial parameters.','','## Timing and final-window changes','', '| Method | Mean at 60s | Mean at 180s | Mean at 240s | Mean at 300s | Last-minute gain |','|---|---:|---:|---:|---:|---:|']
    for method,rows in runs.items():
        vs=[st.mean(at(r['curve'],t) for r in rows) for t in [60,180,240,300]]
        lines.append('| '+LABELS[method]+' | '+' | '.join(f'{v:,.2f}' for v in vs)+f' | {vs[-1]-vs[-2]:,.2f} |')
    lines+=['','## Additional diagnostics','']
    for method in ['continuous','binary_sa']:
        lines.append(f"- {LABELS[method]} raw feasible archive revenues (without deletion, but with shared numerical snapping/wall handling): "+', '.join(str(r['raw_feasible_profit']) for r in runs[method])+'.')
    for r in runs['cycles']:
        h=r['history'];old=next(x for x in reversed(h) if x['seconds']<=240)
        lines.append(f"- Dynamics seed {r['seed']}: final population mean {st.mean(r['best_revenues']):.2f}; last-minute mean gain {st.mean(r['best_revenues'])-st.mean(old['best_revenues']):.2f}; {r['attempts']} attempts, {r['steps']} motion steps, {r['roundoff_rejections']} GPU/CPU disagreements rejected.")
    lines+=['','All saved Adam/SA winning packings and all 80 dynamics chain archives were independently checked by exact axis-disjunction separation, wall bounds, dimensions, unique IDs, and revenue recomputation. Curves are monotone archives: a flat interval alone is not proof of local or global convergence.','']
    lines+=['## Time to the certified optimum','']
    for winner in winners:
        hit=winner['first_optimum_seconds']
        lines.append(f"- Seed {winner['seed']}: "+(f'{hit:.2f} seconds.' if hit is not None else 'not reached within 300 seconds.'))
    lines+=['','[Winning dynamics packings, with full coordinates](dynamics_best_packings.json)','']
    diagnostic=out/'certificate_gradient_diagnostic.json'
    if diagnostic.exists():
        checks=json.loads(diagnostic.read_text())
        lines+=['## Surrogate check at the certified optimum','',
                'A separate diagnostic evaluates the original ten boxes at the certified 2,900 tiling; it does not initialize or feed coordinates into any solver. With the initial smoothing temperature 0.03 and integrality weight 0, all ten inclusion gradients are positive: gradient descent reduces inclusion even at this feasible optimum. With final temperature 0.0001 and integrality weight 0.5, all ten gradients are negative. The initial smooth contact penalty therefore creates an incentive to discard boxes even when their faces only touch. This identifies an objective/schedule issue; it does not establish the sole cause of failure in the random-start runs.','',
                '| Box | Initial inclusion gradient | Final inclusion gradient |','|---|---:|---:|']
        for i,a,b in zip(checks[0]['ids'],checks[0]['inclusion_gradients'],checks[1]['inclusion_gradients']):
            lines.append(f'| {i} | {a:.6f} | {b:.6f} |')
        lines+=['','Positive means reducing inclusion decreases the minimized loss. Gradients use revenues normalized by 800. Reproduce with `trp_certificate_gradient.py`.','']
    (out/'REPORT.md').write_text('\n'.join(lines));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
