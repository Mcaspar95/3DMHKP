"""Audit and report the comprehensive rotation-enabled benchmark."""
import json
import sys
import hashlib
from pathlib import Path
from statistics import mean,median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from benchmark_anchor_schedules import audit,atomic,OPTIMUM,ROOT,INSTANCE,BKS
from instance_io import load_instance

out=Path(sys.argv[1]); manifest=json.loads((out/'manifest.json').read_text())
data=load_instance(INSTANCE,m=1,gamma=0)
assert hashlib.sha256((BKS).read_bytes()).hexdigest()==manifest['bks_sha256']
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
constructor_failures=json.loads((out/'constructor_failures.json').read_text())
for r in constructors:assert audit(data,r['packing'])==r['revenue']
atomic(out/'summary.json',dict(rows=rows,failures=failures,constructor_failures=constructor_failures,unscored=unscored,audited=audited_runs+len(constructors)))
fig,(ax,bx)=plt.subplots(1,2,figsize=(16,8),gridspec_kw={'width_ratios':[1,1.5]})
names=[r['method'] for r in rows];x=np.arange(len(names))
ax.barh(x,[r['mean'] for r in rows],color='#5787b5',label='Mean of seeds')
ax.scatter([r['best'] for r in rows],x,color='#cf5d29',label='Best seed',zorder=3)
ax.axvline(OPTIMUM,color='black',linestyle='--',label=f'Fractional volume upper bound {OPTIMUM:,.0f}')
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
fig.suptitle(f'EP60 Anchor schedules • rotations enabled • {manifest["seconds"]:g}s/run • {len(manifest["seeds"])} seeds • 20 candidates where applicable')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
lines=['# EP60 Anchor-Repair SA schedules, rotations enabled','',
'All scored packings were independently checked for permitted dimension permutations, unique item IDs, container bounds and pairwise non-overlap. The optimum is not certified. Gaps are to the fractional volume upper bound, not optimality gaps. The stored BKS allows rotations and is not used as a certified optimum or warm start; it remains unchanged. Each timed run starts fresh.', '',
f'Budget: {manifest["seconds"]:g} wall seconds per seed, {len(manifest["seeds"])} seeds per method, four concurrent processes. Each run uses one CPU worker. Population size is 20 wherever available, for every arm. Single-state methods retain their native structure. Iteration/generation caps are raised so the time limit governs; other search parameters retain defaults. This is an exploratory configuration comparison, not parameter tuning or an equal evaluation-count test.', '',
'Budget timing begins after Python imports and includes initialization . Only incumbents published within the budget count; final results arriving after the deadline do not receive extra time. CPU time is recorded separately. A process guard retains previously audited checkpoints if a method exceeds its shutdown allowance. Exact methods may terminate early on proof.', '',
 'Default: .9995 per sweep. Stretched4: .9995**.25 per sweep. Hour geometric: T0 to .001*T0 over the full budget. Reheat4: four equally long geometric cooldowns to .001*T0, reheating to T0 at each cycle boundary without resetting the population. All start fresh with identical seed-paired initialization; no BKS warm starts. Best-ever feasible checkpoints are exposed by Anchor SA to prevent loss of records between reports. Historical 900s comparisons used the older current-state-only callback, so direct comparisons have this additional limitation.', '',
'| Method | Runs | Best revenue | Mean revenue | Median revenue | Best UB gap | Mean UB gap | UB hits | Mean CPU s | Mean gain in last 20% |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['method']} | {r['n']} | {r['best']:,.0f} | {r['mean']:,.2f} | {r['median']:,.2f} | {r['best_gap']:.2f}% | {r['mean_gap']:.2f}% | {r['optimal_runs']} | {r['mean_cpu']:.1f} | {r['late_gain']:.2f} |")
lines+=['','## Failures / unavailable methods','']
lines += [f"- {f['method']}, seed {f['seed']}: `{f['error'].splitlines()[-1] if f['error'] else 'unknown'}`" for f in failures] or ['None.']
if unscored:
    lines += ['', f'{len(unscored)} runs had no within-budget publication and are unscored; see summary.json.']
lines += [f"- Constructor {r['method']}, seed {r['seed']}: rejected by validation ({r['error']}); no revenue credited." for r in constructor_failures]
lines += [f'- {m}: {reason}.' for m,reason in manifest.get('unavailable',{}).items()]
lines+=['','![Comparison](comparison.png)','']
lines += ['', f'Fractional volume upper bound used: {OPTIMUM:,.0f}. This is a valid relaxation bound, not a certified optimum.']
(out/'REPORT.md').write_text('\n'.join(lines))

fig,axes=plt.subplots(1,2,figsize=(12,4))
for color_index, method in enumerate(manifest['methods']):
    for seed in manifest['seeds']:
        r=json.loads((out/method/f'seed{seed}.json').read_text());ds=r.get('diagnostics',[])
        ds=[d for d in ds if d['temperature'] is not None]
        if not ds:continue
        color=f'C{color_index}'
        label=method if seed==manifest['seeds'][0] else None
        axes[0].plot([d['seconds'] for d in ds],[d['temperature']/ds[0]['temperature'] for d in ds],color=color,alpha=.65,label=label)
        axes[1].plot([d['seconds'] for d in ds],[d['acceptance_rate'] for d in ds],color=color,alpha=.65,label=label)
axes[0].set(ylabel='Temperature / initial temperature',xlabel='Elapsed seconds')
axes[1].set(ylabel='Cumulative acceptance rate',xlabel='Elapsed seconds')
for ax in axes:ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(out/'cooling.png',dpi=160);plt.close(fig)

atomic(out/'completion.json',dict(status='complete' if not failures else 'needs_attention',completed_runs=audited_runs,scored_runs=len(results),unscored_runs=len(unscored),failed_runs=len(failures),audited_packings=audited_runs+len(constructors)))
