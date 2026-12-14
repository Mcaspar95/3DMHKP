"""Single-chain EP60 baseline replaying the saved per-seed pooled schedule.

Runs never read a BKS as initialization and never update BKS files.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import time
import traceback
from pathlib import Path
from statistics import mean
from benchmark_anchor_population import ROOT, INSTANCE, atomic, audit
from instance_io import load_instance

BASE = ROOT/'experiments/EP60_anchor_shared_temperature_10800s'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def schedule(path):
    events=[]
    initial=None
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            if initial is None:
                initial=row['temperature_before']
            if row['temperature_after'] != row['temperature_before']:
                events.append(dict(seconds=row['seconds'],temperature=row['temperature_after'],version=row['version']))
    assert initial is not None
    assert all(e['version']==i+1 for i,e in enumerate(events))
    return initial,events

def run_worker(*args):
    import benchmark_anchor_shared_temperature as shared
    shared.SIZES=(1,)
    shared.worker(*args,cooperation=0)

def report(out):
    manifest=json.loads((out/'manifest.json').read_text())
    data=load_instance(INSTANCE,m=1,gamma=0)
    checks=[];replay_checks=[]
    rows={}
    for n in (1,2,5,10):
        for seed in manifest['seeds']:
            root=out if n==1 else BASE
            r=json.loads((root/f'p{n}/seed{seed}.json').read_text())
            assert r['status']=='complete'
            assert audit(data,r['packing'])==r['revenue']
            if n==1:
                assert r['stop_reason']=='wall_time_limit'
                assert all(h['seconds']<=manifest['seconds'] for h in r['history'])
                assert all(d['seconds']<=manifest['seconds'] for d in r['diagnostics'])
                assert all(v==0 for v in r['final_search_metrics']['moves']['cooperation'].values())
                assert r['final_search_metrics']['moves']['local']['attempts']==r['steps']
                expected={0:manifest['schedules'][str(seed)]['initial']}
                expected.update({e['version']:e['temperature'] for e in manifest['schedules'][str(seed)]['events']})
                assert all(a['temperature']==expected[a['version']] for a in r['temperature_applications'])
                events=manifest['schedules'][str(seed)]['events']
                due={e['version']:e['seconds'] for e in events if e['seconds']<manifest['seconds']}
                applications=r['temperature_applications']
                assert all(a['seconds']>=due[a['version']] for a in applications if a['version'])
                applied={a['version'] for a in applications}
                dispatch=json.loads((out/f'seed{seed}.replay.json').read_text())
                assert [e['version'] for e in dispatch]==list(due)
                replay_checks.append(dict(seed=seed,skipped_versions=sorted(set(due)-applied),
                    max_dispatch_lag=max((e['lag_seconds'] for e in dispatch),default=0),
                    max_application_lag=max((a['seconds']-due[a['version']] for a in applications if a['version']),default=0)))
            for cutoff in (300,900):
                if manifest['seconds']>=cutoff:
                    c=json.loads((root/f'p{n}/seed{seed}.checkpoint{cutoff}.json').read_text())
                    assert audit(data,c['packing'])==c['revenue']
                    assert all(h['seconds']<=cutoff for h in c['history'])
                    rows[n,seed,cutoff]=c['revenue']
            rows[n,seed,'final']=r
            checks.append(dict(population=n,seed=seed,revenue=r['revenue'],geometry=True))
    assert digest(INSTANCE)==manifest['instance_sha256']
    for name,value in manifest['bks_hashes'].items():
        assert digest(ROOT/name)==value
    for name,value in manifest['source_hashes'].items():
        assert digest(out/'source_snapshot'/name)==value
    for name,value in manifest['reference_hashes'].items():
        assert digest(BASE/name)==value
    atomic(out/'final_review.json',dict(status='passed',runs=checks,hashes_verified=True,replay=replay_checks))
    lines=['# EP60 single SA versus cooperating populations','',
        'N1 uses zero cooperation and replays each seed’s saved N2/5/10 pooled temperature schedule. Initialization is excluded; rotations are enabled. N1 never contributes to the cooling decisions. Historical N2/5/10 use 30% within-arm cooperation.','',
        'Four concurrent N1 workers differ from the three concurrent historical workers. CPU time and proposal counts are reported to assess throughput. The same seed labels do not imply identical random trajectories. Four seeds are exploratory; this comparison changes both population size and cooperation. The historical controller was influenced most strongly by N10.','',
        '| Budget | N | '+ ' | '.join('Seed '+str(s) for s in manifest['seeds'])+' | Mean | Best |',
        '|---|---|'+ '---|'*len(manifest['seeds'])+'---|---|']
    for cutoff in [c for c in (300,900) if manifest['seconds']>=c]+['final']:
        for n in (1,2,5,10):
            values=[rows[n,s,'final']['revenue'] if cutoff=='final' else rows[n,s,cutoff] for s in manifest['seeds']]
            label=str(manifest['seconds']) if cutoff=='final' and n==1 else ('10800' if cutoff=='final' else str(cutoff))
            lines.append(f'| {label} | {n} | '+' | '.join(f'{v:g}' for v in values)+f' | {mean(values):.2f} | {max(values):g} |')
    lines+=['','| N1 minus | '+ ' | '.join('Seed '+str(s) for s in manifest['seeds'])+' | Mean final difference | N1 wins |','|---|'+ '---|'*len(manifest['seeds'])+'---|---|']
    for n in (2,5,10):
        diffs=[rows[1,s,'final']['revenue']-rows[n,s,'final']['revenue'] for s in manifest['seeds']]
        lines.append(f'| N{n} | '+' | '.join(f'{d:+g}' for d in diffs)+f' | {mean(diffs):+.2f} | {sum(d>0 for d in diffs)}/{len(diffs)} |')
    lines+=['','| N | Mean CPU seconds | Mean sweeps | Mean proposals |','|---|---|---|---|']
    for n in (1,2,5,10):
        rs=[rows[n,s,'final'] for s in manifest['seeds']]
        proposals=[sum(m['attempts'] for m in r['final_search_metrics']['moves'].values()) for r in rs]
        lines.append(f"| {n} | {mean(r['cpu_seconds'] for r in rs):.2f} | {mean(r['steps'] for r in rs):.2f} | {mean(proposals):.2f} |")
    lines+=['','All final and applicable checkpoint packings passed independent geometry/revenue audits. BKS, source snapshots, reference files and instance hashes were verified. Final counters include shutdown overhead; scored histories remain within budget. No BKS was changed by this run. The volume relaxation bound 604880 is not a known optimum.']
    lines+=['','| Seed | Maximum dispatch lag (s) | Maximum sweep application lag (s) | Skipped versions |','|---|---|---|---|']
    for check in replay_checks:
        lines.append(f"| {check['seed']} | {check['max_dispatch_lag']:.4f} | {check['max_application_lag']:.4f} | {len(check['skipped_versions'])} |")
    if manifest['seconds']!=10800:
        lines.insert(2,'SMOKE TEST ONLY: unequal final budgets; differences are not research conclusions.')
    (out/'FULL_COMPARISON.md').write_text('\n'.join(lines)+'\n')

def main(args):
    out=Path(args.output).resolve()
    if out.exists():
        raise RuntimeError('Output exists; refusing to overwrite')
    out.mkdir(parents=True)
    snap=out/'source_snapshot';snap.mkdir()
    hashes={}
    for f in [*ROOT.glob('*.py'),ROOT/'native_decoder.c']:
        shutil.copy2(f,snap/f.name);hashes[f.name]=digest(f)
    shutil.copy2(INSTANCE,out/'instance.json')
    seeds=list(range(1,args.seeds+1))
    schedules={};reference={}
    for seed in seeds:
        initial,events=schedule(BASE/f'seed{seed}.controller.jsonl')
        schedules[str(seed)]=dict(initial=initial,events=events)
        for f in [BASE/f'seed{seed}.controller.jsonl',*[BASE/f'p{n}/seed{seed}{suffix}.json' for n in (2,5,10) for suffix in ('','.checkpoint300','.checkpoint900')]]:
            reference[str(f.relative_to(BASE))]=digest(f)
    atomic(out/'manifest.json',dict(population=1,cooperation=0,seeds=seeds,seconds=args.seconds,concurrent_workers=len(seeds),initialization_excluded=True,reference=str(BASE),schedules=schedules,reference_hashes=reference,source_hashes=hashes,instance_sha256=digest(INSTANCE),bks_hashes={str(f.relative_to(ROOT)):digest(f) for f in INSTANCE.parent.glob('*.bks.json')},definition='Replay historical pooled wall-time temperature changes independently for each seed; apply at sweep boundaries. Four fresh single-chain SA runs, zero cooperation, no stagnation stop.'))
    ctx=mp.get_context('spawn');start=ctx.Value('d',0);abort=ctx.Event();states=[];ps=[]
    try:
        for seed in seeds:
            temp=ctx.Value('d',schedules[str(seed)]['initial']);version=ctx.Value('i',0)
            means=ctx.Array('d',1);stamps=ctx.Array('d',1);ready=ctx.Array('i',1)
            p=ctx.Process(target=run_worker,args=(str(out),seed,0,args.seconds,start,temp,means,stamps,ready,abort,version))
            states.append(dict(seed=seed,temp=temp,version=version,ready=ready,means=means,stamps=stamps,next=0,applied=[]))
            ps.append(p);p.start()
        deadline=time.monotonic()+60
        while not all(s['ready'][0] for s in states):
            if abort.is_set() or any(p.exitcode is not None for p in ps) or time.monotonic()>deadline:
                raise RuntimeError('Initialization failed')
            time.sleep(.01)
        start.value=time.monotonic()
        atomic(out/'status.json',dict(status='running',seeds=seeds,seconds=args.seconds,started_unix=time.time()))
        while time.monotonic()-start.value<args.seconds:
            if abort.is_set() or any(p.exitcode not in (None,0) for p in ps):
                raise RuntimeError('Worker failed')
            e=time.monotonic()-start.value
            for s in states:
                events=schedules[str(s['seed'])]['events']
                while s['next']<len(events) and events[s['next']]['seconds']<=e:
                    event=events[s['next']]
                    with s['temp'].get_lock():
                        s['temp'].value=event['temperature'];s['version'].value=event['version']
                    s['applied'].append(dict(event,applied_seconds=e,lag_seconds=e-event['seconds']))
                    s['next']+=1
            time.sleep(.005)
        for p in ps:p.join(30)
        if any(p.is_alive() or p.exitcode!=0 for p in ps):raise RuntimeError('Worker shutdown failed')
        for s in states:atomic(out/f"seed{s['seed']}.replay.json",s['applied'])
        report(out)
        atomic(out/'completion.json',dict(status='complete',runs=len(seeds),audit='passed'))
        atomic(out/'status.json',dict(status='complete'))
    except BaseException:
        abort.set()
        for p in ps:
            p.join(5)
            if p.is_alive():p.terminate();p.join()
        atomic(out/'failure.json',dict(error=traceback.format_exc()))
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--seconds',type=float,default=10800)
    parser.add_argument('--seeds',type=int,choices=range(1,5),default=4)
    main(parser.parse_args())
