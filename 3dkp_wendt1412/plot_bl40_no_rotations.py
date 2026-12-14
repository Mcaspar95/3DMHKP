"""Audit and report the comprehensive no-rotation benchmark."""
import json
import sys
import hashlib
from pathlib import Path
from statistics import mean,median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from benchmark_bl40_no_rotations import audit,atomic,OPTIMUM,ROOT
from instance_io import load_instance

out=Path(sys.argv[1]); manifest=json.loads((out/'manifest.json').read_text())
data=load_instance(ROOT/'instances/BL40.json',m=1,gamma=0)
assert hashlib.sha256((ROOT/'instances/BL40.bks.json').read_bytes()).hexdigest()==manifest['bks_sha256']
rows=[];results=[];failures=[];unscored=[];audited_runs=0
for method in manifest['methods']:
    runs=[json.loads((out/method/f'seed{seed}.json').read_text()) for seed in manifest['seeds']]
    good=[r for r in runs if r['status'] in ('complete','guard_stopped')]
    for r in runs:
        if r not in good:failures.append({'method':method,'seed':r['seed'],'error':r.get('error','')})
    for r in good:
        assert audit(data,r['packing'])==r['revenue']
        assert all(h['seconds']<=manifest['seconds'] for h in r['history'])
    audited_runs += len(good)
    missing = [r for r in good if 'last_callback_seconds' not in r and len(r['history']) == 1 and r.get('late_results',0)]
    unscored.extend(dict(method=r['method'],seed=r['seed'],cpu_seconds=r.get('cpu_seconds'),reason='No within-budget solver publication; only the empty fallback was recorded') for r in missing)
    good = [r for r in good if r not in missing]
    if good:
        revenues=[r['revenue'] for r in good]
        rows.append(dict(method=method,n=len(good),best=max(revenues),mean=mean(revenues),median=median(revenues),
            worst=min(revenues),best_gap=100*(OPTIMUM-max(revenues))/OPTIMUM,mean_gap=100*(OPTIMUM-mean(revenues))/OPTIMUM,
            mean_cpu=mean(r.get('cpu_seconds',0) for r in good),optimal_runs=sum(x==OPTIMUM for x in revenues),
            late_gain=mean(r['revenue']-max(h['revenue'] for h in r['history'] if h['seconds']<=.8*manifest['seconds']) for r in good)))
        results.extend(good)
rows.sort(key=lambda r:(-r['mean'],-r['best']))
constructors=json.loads((out/'constructors.json').read_text())
for r in constructors:assert audit(data,r['packing'])==r['revenue']
atomic(out/'summary.json',dict(rows=rows,failures=failures,unscored=unscored,audited=audited_runs+len(constructors)))
fig,(ax,bx)=plt.subplots(1,2,figsize=(16,8),gridspec_kw={'width_ratios':[1,1.5]})
names=[r['method'] for r in rows];x=np.arange(len(names))
ax.barh(x,[r['mean'] for r in rows],color='#5787b5',label='Mean of seeds')
ax.scatter([r['best'] for r in rows],x,color='#cf5d29',label='Best seed',zorder=3)
ax.axvline(OPTIMUM,color='black',linestyle='--',label='Certified optimum 45,331')
ax.set(yticks=x,yticklabels=names,xlabel='Audited feasible revenue');ax.invert_yaxis();ax.legend(fontsize=8)
grid=np.linspace(0,manifest['seconds'],301)
for row in rows:
    curves=[]
    for r in results:
        if r['method']!=row['method']:continue
        times=[h['seconds'] for h in r['history']];values=np.array([h['revenue'] for h in r['history']])
        curves.append(values[np.searchsorted(times,grid,side='right')-1])
    bx.plot(grid,np.mean(curves,axis=0),label=row['method'])
bx.axhline(OPTIMUM,color='black',linestyle='--');bx.set(xlabel='Wall seconds (initialization included)',ylabel='Mean best feasible revenue');bx.legend(fontsize=7,ncol=2,loc='lower right');bx.grid(alpha=.2)
fig.suptitle(f'BL40 • no rotations • {manifest["seconds"]:g}s/run • {len(manifest["seeds"])} seeds • 20 candidates where applicable')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
lines=['# BL40 comprehensive comparison without rotations','',
'All scored packings were independently checked for original dimensions, unique item IDs, container bounds and pairwise non-overlap. The certified optimum is 45,331; the optimal BKS was neither used as a warm start nor modified. Each timed run starts fresh.', '',
f'Budget: {manifest["seconds"]:g} wall seconds per seed, {len(manifest["seeds"])} seeds per method, four concurrent processes. Each CPU run uses one solver worker; GPU runs share Metal. Population size is 20 wherever available, including sandwich inner populations. Single-state methods retain their native structure. Iteration/generation caps are raised so the time limit governs; other search parameters retain defaults. This is an exploratory configuration comparison, not parameter tuning or an equal evaluation-count test.', '',
'Budget timing begins after Python imports and includes initialization and historical C compilation. Only incumbents published within the budget count; final results arriving after the deadline do not receive extra time. CPU time includes child C processes but not GPU execution. A process guard retains previously audited checkpoints if a method exceeds its shutdown allowance. Exact methods may terminate early on proof.', '',
'Historical Hybrid has no truck reassignment choices on BL40: its one local C-GA receives almost the whole budget (two seconds reserved for setup/finalization), so it is structurally redundant with Historical C GA. Constructors below are single calls, not 300-second searches. Gurobi results, when available, round its integer-grid-equivalent coordinates and then pass the same exact scalar geometry audit.', '',
'| Method | Runs | Best revenue | Mean revenue | Median revenue | Best gap | Mean gap | Optimal runs | Mean CPU s | Mean gain in last 20% |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['method']} | {r['n']} | {r['best']:,.0f} | {r['mean']:,.2f} | {r['median']:,.2f} | {r['best_gap']:.2f}% | {r['mean_gap']:.2f}% | {r['optimal_runs']} | {r['mean_cpu']:.1f} | {r['late_gain']:.2f} |")
lines+=['','## One-shot constructors','','| Constructor | Best revenue | Mean revenue | Mean seconds |','|---|---:|---:|---:|']
for name in dict.fromkeys(r['method'] for r in constructors):
    group=[r for r in constructors if r['method']==name]
    lines.append(f"| {name} | {max(r['revenue'] for r in group):,.0f} | {mean(r['revenue'] for r in group):,.2f} | {mean(r['seconds'] for r in group):.3f} |")
lines+=['','## Earlier experimental methods','','The prior fixed-orientation 300-second experiments used different representations, initialization and scheduling. These are historical reference values, not fresh runs in this benchmark: Adam best 28,300 / mean 27,420.5; binary SA best 38,958 / mean 37,673.25; compression–release best 37,361 / mean 35,760.5. See ../BL40_convergence_300s and CONTINUOUS_3DKP.md for their protocols. Do not confuse infeasible all-box revenues or extent excess with feasible revenue gaps.','','## Failures / unavailable methods','']
lines += [f"- {f['method']}, seed {f['seed']}: `{f['error'].splitlines()[-1] if f['error'] else 'unknown'}`" for f in failures] or ['None.']
if unscored:
    lines += ['', 'Historical Hybrid is **unscored**, rather than ranked at zero: all four runs produced their first outer callback only after 300 seconds. Its C-GA uses CPU-clock timing (298 CPU seconds), which exceeded the wall budget under contention; the outer wrapper does not forward local progress. The wall stop ended the local run, but its result reached the outer callback after the deadline. The recorded empty fallback is valid but provides no useful performance estimate. Raw results and source snapshots are preserved; no late packing was scored and no extra experiment was run. Mean CPU time was 290.5 seconds per run.']
lines += [f'- {m}: {reason}.' for m,reason in manifest.get('unavailable',{}).items()]
lines+=['','![Comparison](comparison.png)','']
(out/'REPORT.md').write_text('\n'.join(lines))
atomic(out/'completion.json',dict(status='complete' if not failures else 'needs_attention',completed_runs=audited_runs,scored_runs=len(results),unscored_runs=len(unscored),failed_runs=len(failures),audited_packings=audited_runs+len(constructors)))
