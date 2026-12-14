"""Audit the matched one-hour solves and compare their anytime performance."""
import hashlib,json
from pathlib import Path
import run

ROOT=Path(__file__).resolve().parent

def main():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    plan=json.loads((ROOT/'analysis_plan.json').read_text())
    assert json.loads((ROOT/'status.json').read_text())['state']=='complete'
    for rel,expected in protocol['sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,rel
    run.prepare()
    rows=json.loads((ROOT/'results.json').read_text())
    assert len(rows)==2 and {r['workers'] for r in rows}=={1,3}
    assert len({r['model_sha256'] for r in rows})==1
    assert len({json.dumps(r['initial_packing'],sort_keys=True) for r in rows})==1
    comparisons=[]
    for r in sorted(rows,key=lambda r:r['workers']):
        assert r==json.loads((ROOT/'runs'/(r['key']+'.json')).read_text())
        payload=run.exact.prepare(run.load(r['name']))
        assert run.exact.validate_packing(payload,r['packing'])==r['lower_bound']<=r['upper_bound']
        assert r['solver_seconds']<=3605
        assert r['status'] in ('OPTIMAL','FEASIBLE','UNKNOWN')
        if r['status']=='OPTIMAL':assert r['lower_bound']==r['upper_bound']
        events=r['events']
        assert all(a['elapsed']<=b['elapsed'] and a['lower_bound']<=b['lower_bound'] and a['upper_bound']>=b['upper_bound'] for a,b in zip(events,events[1:]))
        assert all(e['lower_bound']<=e['upper_bound'] for e in events)
        thresholds={str(v):next((e['elapsed'] for e in events if e['lower_bound']>=v),None) for v in plan['thresholds']}
        snapshots=[]
        for t in plan['snapshots_seconds']:
            e=next(e for e in reversed(events) if e['elapsed']<=t)
            # A final bound reported just after the cap belongs to the final result,
            # not to an earlier time snapshot.
            snapshots.append(dict(seconds=t,lower_bound=e['lower_bound'],upper_bound=e['upper_bound'],gap_percent=100*(e['upper_bound']-e['lower_bound'])/e['lower_bound']))
        comparisons.append(dict(workers=r['workers'],status=r['status'],lower_bound=r['lower_bound'],upper_bound=r['upper_bound'],
            gap_percent=100*r['gap'],solver_seconds=r['solver_seconds'],cpu_seconds=r['cpu_seconds'],
            target_seconds=thresholds,snapshots=snapshots))
    a,b=comparisons
    speedups={str(v):(a['target_seconds'][str(v)]/b['target_seconds'][str(v)] if a['target_seconds'][str(v)] is not None and b['target_seconds'][str(v)] is not None else None) for v in plan['thresholds']}
    proof_speedup=a['solver_seconds']/b['solver_seconds'] if a['status']==b['status']=='OPTIMAL' else None
    result=dict(instance='ep3-40-U-R-90',solver_limit_seconds=3600,seed=0,model_sha256=rows[0]['model_sha256'],
        validation='Both final packings valid; source/input/model hashes unchanged; identical initial hints and bounds; monotone progress traces',
        comparisons=comparisons,target_speedups=speedups,proof_speedup=proof_speedup,
        caveat='One run per worker count. Target speedups measure time to feasible objective values, not time to proof.')
    run.write(ROOT/'comparison.json',result)
    lines=['CP-SAT: one hour each with 1 versus 3 workers','Instance: ep3-40-U-R-90; fixed orientations; full bound stack.',
           'Sequential runs from the identical frozen model and cold greedy hint used in the 180-second benchmark; seed 0.',
           'Each run had 3600 solver wall seconds, excluding model loading. One run per setting.',
           'Gap = 100(UB-LB)/LB. CPU time sums CPU use across threads.', '',result['validation'],'']
    for c in comparisons:
        lines.append(f"{c['workers']} worker(s): {c['status']}; best={c['lower_bound']:,}; UB={c['upper_bound']:,}; gap={c['gap_percent']:.3f}%; wall={c['solver_seconds']:.3f}s; CPU={c['cpu_seconds']:.3f}s")
        for s in c['snapshots']:lines.append(f"  {s['seconds']:4d}s: best={s['lower_bound']:,}; UB={s['upper_bound']:,}; gap={s['gap_percent']:.3f}%")
    lines.extend(['','Time-to-target comparisons (feasible solutions, not optimality proofs):'])
    for v in plan['thresholds']:
        x=a['target_seconds'][str(v)];y=b['target_seconds'][str(v)]
        fmt=lambda t:f'{t:.3f}s' if t is not None else 'not reached'
        speed=speedups[str(v)]
        lines.append(f"  {v:,}: 1 worker {fmt(x)}, 3 workers {fmt(y)}; speedup={f'{speed:.3f}x' if speed is not None else 'not established'}")
    lines.append('Proof speedup: '+(f'{proof_speedup:.3f}x' if proof_speedup is not None else 'not established'))
    report='\n'.join(lines)+'\n'
    (ROOT/'report.txt').write_text(report)
    print(report)

if __name__=='__main__':main()
