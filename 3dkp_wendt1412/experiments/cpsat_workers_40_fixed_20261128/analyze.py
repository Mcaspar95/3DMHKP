"""Audit the finished experiment and compare proof, bounds, and target times."""
import hashlib, json, statistics
from pathlib import Path
import run

ROOT=Path(__file__).resolve().parent

def main():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    status=json.loads((ROOT/'status.json').read_text())
    assert status['state']=='complete'
    for rel,digest in protocol['sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,rel
    rows=json.loads((ROOT/'results.json').read_text())
    assert len(rows)==8
    for r in rows:
        assert r==json.loads((ROOT/'runs'/(r['key']+'.json')).read_text())
        assert run.exact.validate_packing(run.exact.prepare(run.load(r['name'])),r['packing'])==r['lower_bound']<=r['upper_bound']
        assert r['status'] in ('OPTIMAL','FEASIBLE','UNKNOWN')
        assert r['solver_seconds']<=run.LIMIT+5
        events=r['events']
        assert all(a['elapsed']<=b['elapsed'] and a['lower_bound']<=b['lower_bound'] and a['upper_bound']>=b['upper_bound'] for a,b in zip(events,events[1:]))
        assert all(e['lower_bound']<=e['upper_bound'] for e in events)
    summaries=[]
    for name in run.NAMES:
        own=[r for r in rows if r['name']==name]
        assert {(r['workers'],r['repeat']) for r in own}=={(w,i) for w in (1,3) for i in (1,2)}
        assert len({r['model_sha256'] for r in own})==1
        assert len({json.dumps(r['initial_packing'],sort_keys=True) for r in own})==1
        metrics={}
        for workers in (1,3):
            group=[r for r in own if r['workers']==workers]
            hits=[r['target_seconds'] for r in group]
            snapshots=[]
            for seconds in (10,30,60,120,180):
                bounds=[]
                for r in group:
                    e=next(e for e in reversed(r['events']) if e['elapsed']<=seconds)
                    bounds.append(dict(lower=e['lower_bound'],upper=e['upper_bound'],gap_percent=100*(e['upper_bound']-e['lower_bound'])/e['lower_bound']))
                snapshots.append(dict(seconds=seconds,runs=bounds))
            metrics[str(workers)]=dict(repeats=2,optimal=sum(r['status']=='OPTIMAL' for r in group),
                lower_bounds=[r['lower_bound'] for r in group],upper_bounds=[r['upper_bound'] for r in group],
                final_gap_percent=[100*r['gap'] for r in group],median_gap_percent=statistics.median(100*r['gap'] for r in group),
                target_seconds=hits,median_target_seconds=statistics.median(hits) if all(t is not None for t in hits) else None,
                median_solver_seconds=statistics.median(r['solver_seconds'] for r in group),
                median_cpu_seconds=statistics.median(r['cpu_seconds'] for r in group),snapshots=snapshots)
        a,b=metrics['1'],metrics['3']
        proof_speedup=a['median_solver_seconds']/b['median_solver_seconds'] if a['optimal']==b['optimal']==2 else None
        target_speedup=a['median_target_seconds']/b['median_target_seconds'] if a['median_target_seconds'] is not None and b['median_target_seconds'] is not None else None
        summaries.append(dict(name=name,target=run.TARGETS[name],workers=metrics,
            proof_speedup=proof_speedup,target_speedup=target_speedup))
    result=dict(validation='8/8 packings valid; frozen source, input and model hashes unchanged; complete repeat grid and monotone bound traces',
                seconds_per_run=run.LIMIT,repeats=2,comparisons=summaries)
    run.write(ROOT/'comparison.json',result)
    lines=['40-box CP-SAT worker comparison',
           'Two repeats per setting; 180 seconds per solve; sequential fresh processes.',
           'Identical frozen models, initial packings and initial bounds; fixed orientations; full bound stack; seed 0.',
           'Target times measure time to a predeclared feasible objective, NOT time to prove optimality.',
           'Gap = 100(UB-LB)/LB. Two repeats provide preliminary evidence, not a robust general speedup estimate.',
           '',result['validation'],'']
    for s in summaries:
        lines.append(s['name'])
        for workers,m in s['workers'].items():
            lines.append(f"  {workers} worker(s): lower={m['lower_bounds']}, upper={m['upper_bounds']}, gaps={m['final_gap_percent']}, target times={m['target_seconds']}")
        lines.append(f"  Target {s['target']}; median time-to-target speedup={s['target_speedup']}; proof speedup={s['proof_speedup']}")
    (ROOT/'report.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':main()
