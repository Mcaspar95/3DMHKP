"""Audit and plot the three-method benchmark against a supplied certified optimum."""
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

LABELS={'continuous':'Adam','binary_sa':'Binary SA','cycles':'Compression–release'}
COLORS={'continuous':'#386cb0','binary_sa':'#d98220','cycles':'#28916a'}

def audit(boxes,instance):
    container=instance.get('container',instance.get('containers',{}).get('1'))
    ids=[b['i'] for b in boxes];assert len(set(ids))==len(ids)
    for b in boxes:
        assert b['dims']==instance['items'][str(b['i'])]
        assert all(math.isfinite(v) and 0<=v and v+d<=c for v,d,c in zip(b['pos'],b['dims'],container))
    for i,a in enumerate(boxes):
        for b in boxes[i+1:]:
            assert any(a['pos'][k]+a['dims'][k]<=b['pos'][k] or b['pos'][k]+b['dims'][k]<=a['pos'][k] for k in range(3))
    return sum(instance['revenues'][str(i)] for i in ids)

def at(curve,t):
    index=bisect.bisect_right([p[0] for p in curve],t)-1
    return curve[max(0,index)][1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();out=args.directory
    manifest=json.loads((out/'manifest.json').read_text());instance=json.loads((out/'source_snapshot/instance.json').read_text())
    optimum=manifest['optimum'];label=manifest.get('label','TRP20');duration=manifest['seconds_per_run'];seeds=manifest['seeds']
    for name,digest in manifest['source_sha256'].items():assert hashlib.sha256((out/'source_snapshot'/name).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((out/'source_snapshot/instance.json').read_bytes()).hexdigest()==manifest['instance_sha256']
    runs={};summary=[];winners=[];audited=0
    for method in LABELS:
        runs[method]=[]
        for seed in seeds:
            r=json.loads((out/f'{method}_seed{seed}.json').read_text())
            if method=='cycles':
                for pp,aa,rr in zip(r['best_positions'],r['best_active'],r['best_revenues']):
                    boxes=[{'i':i,'pos':p,'dims':d} for i,p,d,a in zip(r['ids'],pp,r['dimensions'],aa) if a]
                    assert audit(boxes,instance)==rr;audited+=1
                curve=[(h['seconds'],max(h['best_revenues'])) for h in r['history']]
                r['profit']=max(r['best_revenues'])
                index=r['best_revenues'].index(r['profit'])
                boxes=[{'i':i,'pos':p,'dims':d} for i,p,d,a in zip(r['ids'],r['best_positions'][index],r['dimensions'],r['best_active'][index]) if a]
                for a,b in zip(r['history'],r['history'][1:]):assert all(y>=x for x,y in zip(a['best_revenues'],b['best_revenues']))
            else:
                boxes=r['packing']['1'];assert audit(boxes,instance)==r['profit'];audited+=1
                curve=[(h['seconds'],h['profit']) for h in r['history']]
            assert all(b[1]>=a[1] for a,b in zip(curve,curve[1:]));assert r['profit']<=optimum
            assert curve[-1][1]==r['profit']
            r['curve']=curve;r['seed']=seed;runs[method].append(r)
            winners.append({'method':method,'seed':seed,'revenue':r['profit'],'strictly_feasible':True,'first_optimum_seconds':next((t for t,v in curve if v==optimum),None),'packing':boxes})
        values=[r['profit'] for r in runs[method]]
        summary.append({'method':method,'revenues':values,'mean':st.mean(values),'best':max(values),'mean_gap_percent':100*(optimum-st.mean(values))/optimum,'best_gap_percent':100*(optimum-max(values))/optimum,'optimum_runs':values.count(optimum)})
    grid=list(range(int(duration)+1))
    fig,axes=plt.subplots(2,1,figsize=(10,8),layout='constrained',sharex=True)
    for method,rows in runs.items():
        samples=[[at(r['curve'],t) for r in rows] for t in grid]
        axes[0].step(grid,[st.mean(v) for v in samples],where='post',color=COLORS[method],label=LABELS[method],lw=2)
        axes[0].fill_between(grid,[min(v) for v in samples],[max(v) for v in samples],step='post',color=COLORS[method],alpha=.13)
        for r in rows:
            axes[0].step([x[0] for x in r['curve']]+[duration],[x[1] for x in r['curve']]+[r['profit']],where='post',color=COLORS[method],alpha=.22,lw=.7)
    axes[0].set(title='Mean of four run incumbents (20 candidates per run); shading = seed range',ylabel='Best feasible revenue per run')
    for r in runs['cycles']:
        h=r['history'];axes[1].step([x['seconds'] for x in h],[st.mean(x['best_revenues']) for x in h],where='post',label=f"Seed {r['seed']}")
    axes[1].set(title='Compression–release: mean of all 20 chain incumbents in each run',ylabel='Population-mean feasible revenue',xlabel='Elapsed seconds per run')
    for ax in axes:
        ax.axhline(optimum,color='#444',ls='--',lw=1,label=f'Certified optimum {optimum:,}')
        ax.set_xlim(0,duration);ax.set_ylim(0,optimum*1.06);ax.grid(alpha=.18);ax.legend(fontsize=8,loc='lower right')
    fig.suptitle(f'{label} • fixed orientations • four seeds • {duration:g} seconds per method and seed',fontsize=13)
    fig.savefig(out/'convergence.png',dpi=160);plt.close(fig)
    window=min(300.,duration/5)
    checkpoints=[min(300.,duration/5),duration/2,duration-window,duration]
    lines=[f'# {label} convergence against a certified optimum','',f'Four seeds, 20 candidates per seed, {duration:g} seconds per method and seed. Four workers share the Metal GPU. All runs start fresh without the optimal packing or BKS. Certified target: **{optimum:,}**.','',
           '| Method | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | Best | Mean gap | Optimum hits |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:lines.append('| '+LABELS[s['method']]+' | '+' | '.join(f'{v:,.0f}' for v in s['revenues'])+f" | {s['mean']:,.2f} | {s['best']:,.0f} | {s['mean_gap_percent']:.2f}% | {s['optimum_runs']}/4 |")
    lines+=['','Gap here is `(certified optimum − revenue) / certified optimum`. The mean is across each run’s best packing, not across its population.','','![Convergence](convergence.png)','','## Protocol','',
            'Same three search pipelines and parameters as the TRP20 comparison. Original input orientations are fixed. Adam and binary SA use their existing threshold/deletion extraction, without feeding repaired subsets back into search. Dynamics initializes from the same random candidates’ feasible subsets, then requires the whole proposed selection to be feasible. This compares complete pipelines rather than isolating optimizer effects.','',
            'All methods snap coordinates within 0.0001 of an integer during extraction and then require strict geometry. Dynamics uses zero clearance and zero GPU feasibility margin. Accepted snapped positions feed back only into dynamics. No certificate positions or stored BKS are provided to search.','',
            'Dynamics uses 0.75-second episodes, inertia 0.8, force gain 0.35, compression 0.025, random-corner reversal, one velocity kick with standard deviation 0.5, and release. Initial selection temperature is 5% of total revenue and cools to 2% of that. Adam and SA retain their existing schedules; they have not been tuned specifically for this instance. Wall-clock timing includes host extraction; a short shape-specific kernel warmup precedes each run.','',
            '## Progress','', '| Method | '+' | '.join(f'Mean at {t:g}s' for t in checkpoints)+f' | Last {window/60:g}-minute gain |','|---|---:|---:|---:|---:|---:|']
    for method,rows in runs.items():
        vs=[st.mean(at(r['curve'],t) for r in rows) for t in checkpoints]
        lines.append('| '+LABELS[method]+' | '+' | '.join(f'{v:,.2f}' for v in vs)+f' | {vs[-1]-vs[-2]:,.2f} |')
    lines+=['','## Diagnostics','']
    for method in ['continuous','binary_sa']:
        lines.append(f"- {LABELS[method]} raw feasible archive revenues without deletion (shared numerical snapping/wall handling still applies): "+', '.join(str(r['raw_feasible_profit']) for r in runs[method])+'.')
        lines.append(f"- {LABELS[method]} last incumbent improvement times: "+', '.join(f"{r['curve'][-1][0]:.2f}s" for r in runs[method])+'.')
    for r in runs['cycles']:
        h=r['history'];old=next(x for x in reversed(h) if x['seconds']<=max(0,duration-window)) if duration>window else h[0]
        lines.append(f"- Dynamics seed {r['seed']}: mean {st.mean(r['best_revenues']):.2f}, last-{window/60:g}-minute mean gain {st.mean(r['best_revenues'])-st.mean(old['best_revenues']):.2f}; {r['attempts']} attempts, {r['steps']} motion steps, {r['roundoff_rejections']} numerical feasibility disagreements rejected.")
    lines+=['',f'All **{audited}** saved winning/archived packings independently passed exact axis-disjunction separation, wall containment, original dimension order, ID uniqueness and revenue recomputation. Snapshots and instance hashes were checked. Flat incumbent curves do not prove local or global convergence.','',
            '[All 12 winning packings with coordinates](winning_packings.json) · [Machine-readable summary](summary.json)','']
    reference=out/'reference.json'
    if reference.exists():
        ref=json.loads(reference.read_text())
        lines+=['## Exact reference','',f"The preceding fixed-orientation exact Benders run found and proved {ref['optimum']:,} in {ref['exact_benders_seconds']:.3f} seconds with {ref['exact_benders_workers']} workers. This is a separate single run, not a four-seed timing average. Its packing is archived as `optimum_certificate.bks.json` and was not used to initialize the heuristic runs.",'']
    diagnostic=out/'optimum_gradient_diagnostic.json'
    if diagnostic.exists():
        checks=json.loads(diagnostic.read_text())
        lines+=['## Separate objective diagnostic','',
                f"At the verified optimal packing, a scalar evaluation of Adam's inclusion derivatives finds {checks[0]['gradient_positive_count']} positive derivatives at the initial smoothing settings and {checks[-1]['gradient_positive_count']} at the final settings. Positive means reducing inclusion lowers the minimized loss, despite the layout being feasible. This diagnoses the contact surrogate at this particular optimal layout; it is not a proof that all optimal layouts have these derivatives or the sole explanation for the random-start failures. The diagnostic never feeds coordinates into search. Reproduce with `check_optimum_gradient.py` in this directory.",'']
    (out/'REPORT.md').write_text('\n'.join(lines));(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'winning_packings.json').write_text(json.dumps(winners,indent=2))
    (out/'verification.json').write_text(json.dumps({'packings_audited':audited,'strict_geometry':True,'fixed_orientations':True,'revenue_recomputed':True,'hashes_verified':True},indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
