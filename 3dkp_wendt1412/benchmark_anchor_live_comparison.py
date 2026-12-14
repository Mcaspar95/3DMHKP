"""Concurrent standalone-SA/cooling/cooperation comparison; BKS read only for hashes."""
import argparse
import json
import multiprocessing as mp
import shutil
import time
import traceback
from pathlib import Path
from statistics import mean
from benchmark_anchor_population import ROOT, INSTANCE, atomic, audit
from benchmark_anchor_single_replay import BASE, digest, schedule
from adaptive_anchor_temperature import PopulationPlateauCooling
from instance_io import load_instance

CONFIGS = [('n1_live',1,0.,'live'), ('n1_replay',1,0.,'replay'),
           ('n2_c0_live',2,0.,'live'), ('n2_c30_live',2,.3,'live')]

def worker(out, seed, index, seconds, start, temp, means, stamps, ready, abort, version):
    import benchmark_anchor_shared_temperature as shared
    name,n,cooperation,mode=CONFIGS[index]
    shared.SIZES=(n,)
    shared.worker(str(Path(out)/name),seed,0,seconds,start,temp,means,stamps,ready,abort,version,cooperation)

def verify_seed(out,seed,seconds):
    data=load_instance(INSTANCE,m=1,gamma=0)
    results=[]
    for name,n,coop,mode in CONFIGS:
        path=out/name/f'p{n}'/f'seed{seed}.json'
        r=json.loads(path.read_text())
        assert r['status']=='complete' and r['stop_reason']=='wall_time_limit'
        assert audit(data,r['packing'])==r['revenue']
        assert all(h['seconds']<=seconds for h in r['history'])
        assert all(d['seconds']<=seconds for d in r['diagnostics'])
        assert r['final_search_metrics']['moves']['local']['attempts']==n*r['steps']
        if coop==0:assert all(v==0 for v in r['final_search_metrics']['moves']['cooperation'].values())
        for cutoff in (300,900):
            if cutoff<=seconds:
                c=json.loads(path.with_name(f'seed{seed}.checkpoint{cutoff}.json').read_text())
                assert audit(data,c['packing'])==c['revenue']
                assert all(h['seconds']<=cutoff for h in c['history'])
        results.append(r)
    return results

def verify_controller(out,seed,manifest,results):
    controllers=[PopulationPlateauCooling(100,3,.95) for _ in CONFIGS]
    reference=manifest['replay'][str(seed)]
    temperatures=[reference['initial']]*4;versions=[0]*4;next_event=0
    events=reference['events'];applications=[{0:(0,reference['initial'])} for _ in CONFIGS]
    previous_time=0.;count=0;max_ages=[0.]*4
    with (out/f'seed{seed}.controller.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);count+=1
            assert row['sample']==count and previous_time<row['seconds']<manifest['seconds']
            previous_time=row['seconds']
            for i,(_,_,_,mode) in enumerate(CONFIGS):
                old=temperatures[i]
                assert row['before'][i]==old
                if mode=='live':
                    new=controllers[i](count,row['means'][i],old)
                    if new!=old:versions[i]+=1
                else:
                    new=old
                    while next_event<len(events) and events[next_event]['seconds']<=row['seconds']:
                        event=events[next_event];new=event['temperature'];versions[i]=event['version'];next_event+=1
                assert new==row['after'][i] and versions[i]==row['versions'][i]
                if new!=old:applications[i][versions[i]]=(row['seconds'],new)
                temperatures[i]=new;max_ages[i]=max(max_ages[i],row['ages'][i])
    checks=[]
    for i,(name,n,coop,mode) in enumerate(CONFIGS):
        if mode=='live':assert controllers[i].windows==json.loads((out/name/f'seed{seed}.cooling.json').read_text())
        observed=results[i]['temperature_applications'];lags=[]
        for a in observed:
            when,value=applications[i][a['version']]
            assert a['temperature']==value and a['seconds']>=when
            lags.append(a['seconds']-when)
        checks.append(dict(arm=name,samples=count,mean_sample_interval=previous_time/count,
            cooling_versions=versions[i],skipped_versions=sorted(set(applications[i])-{a['version'] for a in observed}),
            max_application_lag=max(lags,default=0),max_measurement_age=max_ages[i]))
    return checks

def report(out):
    manifest=json.loads((out/'manifest.json').read_text());seeds=manifest['seeds']
    rows={};checks={}
    for seed in seeds:
        results=verify_seed(out,seed,manifest['seconds'])
        checks[seed]=verify_controller(out,seed,manifest,results)
        for cfg,r in zip(CONFIGS,results):rows[cfg[0],seed]=r
    assert digest(INSTANCE)==manifest['instance_sha256']
    for name,h in manifest['bks_hashes'].items():assert digest(ROOT/name)==h
    for name,h in manifest['source_hashes'].items():assert digest(out/'source_snapshot'/name)==h
    for name,h in manifest['reference_hashes'].items():assert digest(BASE/name)==h
    atomic(out/'final_review.json',dict(status='passed',runs=len(rows),controllers=checks,hashes_verified=True))
    lines=['# EP60: standalone SA, replay cooling, and cooperation','',
        'Four arms run concurrently for each seed; four seed batches run sequentially. Each arm receives the same search wall budget, excluding initialization. No BKS initialization, no stagnation stop, rotations enabled.','',
        'Each live controller samples only its own arm’s latest mean on a common nominal 0.01-second clock. A window contains 100 samples; three stale windows trigger T × 0.95 and reset. Missed deadlines are not backfilled. Replay uses the historical per-seed N2/5/10 pooled schedule. Temperatures apply at sweep boundaries.','',
        'N1 live versus N1 replay tests whether the historical schedule helps under contemporaneous load. N2 with 0% versus 30% cooperation tests the total effect under independently responding controllers, including schedule feedback; it does not isolate the direct move effect at fixed temperature. N1 versus N2 at 0% measures the population strategy under the same controller rule. Four seeds remain exploratory.','',
        '| Budget (s) | Arm | '+ ' | '.join(f'Seed {s}' for s in seeds)+' | Mean | Best |',
        '|---|---|'+ '---|'*len(seeds)+'---|---|']
    for cutoff in [c for c in (300,900) if c<=manifest['seconds']]+[manifest['seconds']]:
        for name,n,coop,mode in CONFIGS:
            values=[]
            for seed in seeds:
                r=rows[name,seed] if cutoff==manifest['seconds'] else json.loads((out/name/f'p{n}/seed{seed}.checkpoint{cutoff}.json').read_text())
                values.append(r['revenue'])
            lines.append(f'| {cutoff:g} | {name} | '+' | '.join(f'{v:g}' for v in values)+f' | {mean(values):.2f} | {max(values):g} |')
    lines+=['','| Paired final difference | '+ ' | '.join(f'Seed {s}' for s in seeds)+' | Mean difference | Wins |','|---|'+ '---|'*len(seeds)+'---|---|']
    for a,b in [('n1_live','n1_replay'),('n2_c30_live','n2_c0_live'),('n1_live','n2_c0_live'),('n1_live','n2_c30_live')]:
        ds=[rows[a,s]['revenue']-rows[b,s]['revenue'] for s in seeds]
        lines.append(f'| {a} − {b} | '+' | '.join(f'{d:+g}' for d in ds)+f' | {mean(ds):+.2f} | {sum(d>0 for d in ds)}/{len(ds)} |')
    lines+=['','| Arm | Mean CPU s | Mean sweeps | Mean proposals | Mean last-20% gain |','|---|---|---|---|---|']
    for name,n,coop,mode in CONFIGS:
        rs=[rows[name,s] for s in seeds]
        proposals=[sum(m['attempts'] for m in r['final_search_metrics']['moves'].values()) for r in rs]
        gains=[r['revenue']-max(h['revenue'] for h in r['history'] if h['seconds']<=.8*manifest['seconds']) for r in rs]
        lines.append(f"| {name} | {mean(r['cpu_seconds'] for r in rs):.2f} | {mean(r['steps'] for r in rs):.2f} | {mean(proposals):.2f} | {mean(gains):.2f} |")
    lines+=['','All final/checkpoint geometry and revenues, cutoffs, zero-cooperation counters, controller replay, temperature applications and saved hashes passed audits. Final counters include shutdown overhead. See final_review.json for cooling counts, actual sampling cadence, measurement age and application lag. Existing BKS files remain unchanged. Bound 604880 is a relaxation, not a known optimum.']
    (out/'FULL_COMPARISON.md').write_text('\n'.join(lines)+'\n')

def main(args):
    out=Path(args.output).resolve()
    if out.exists():raise RuntimeError('Output exists; refusing overwrite')
    out.mkdir(parents=True);snap=out/'source_snapshot';snap.mkdir()
    hashes={}
    for f in [*ROOT.glob('*.py'),ROOT/'native_decoder.c']:
        shutil.copy2(f,snap/f.name);hashes[f.name]=digest(f)
    shutil.copy2(INSTANCE,out/'instance.json')
    seeds=list(range(1,args.seeds+1));replay={};references={}
    for seed in seeds:
        path=BASE/f'seed{seed}.controller.jsonl';initial,events=schedule(path)
        replay[str(seed)]=dict(initial=initial,events=events);references[path.name]=digest(path)
    atomic(out/'manifest.json',dict(configs=CONFIGS,seeds=seeds,seconds=args.seconds,sample_seconds=.01,window_samples=100,patience=3,factor=.95,initialization_excluded=True,concurrent_workers=4,replay=replay,reference_hashes=references,source_hashes=hashes,instance_sha256=digest(INSTANCE),bks_hashes={str(f.relative_to(ROOT)):digest(f) for f in INSTANCE.parent.glob('*.bks.json')}))
    ctx=mp.get_context('spawn');ps=[];abort=ctx.Event()
    try:
        for seed in seeds:
            # Spawn imports the current workspace: reject edits between batches.
            for name,h in hashes.items():
                if digest(ROOT/name)!=h:raise RuntimeError(f'Source changed before seed {seed}: {name}')
            start=ctx.Value('d',0);abort=ctx.Event();states=[];ps=[]
            initial=replay[str(seed)]['initial'];events=replay[str(seed)]['events'];next_event=0
            for i,cfg in enumerate(CONFIGS):
                temp=ctx.Value('d',initial);version=ctx.Value('i',0);means=ctx.Array('d',1);stamps=ctx.Array('d',1);ready=ctx.Array('i',1)
                states.append(dict(temp=temp,version=version,means=means,stamps=stamps,ready=ready,controller=PopulationPlateauCooling(100,3,.95)))
                p=ctx.Process(target=worker,args=(str(out),seed,i,args.seconds,start,temp,means,stamps,ready,abort,version));ps.append(p);p.start()
            deadline=time.monotonic()+60
            while not all(s['ready'][0] for s in states):
                if abort.is_set() or any(p.exitcode is not None for p in ps) or time.monotonic()>deadline:raise RuntimeError('Initialization failed')
                time.sleep(.01)
            start.value=time.monotonic();count=0;next_sample=start.value+.01
            atomic(out/'status.json',dict(status='running',seed=seed,total_seeds=len(seeds),seconds_per_batch=args.seconds,batch_started_unix=time.time()))
            with (out/f'seed{seed}.controller.jsonl').open('w') as log:
                while time.monotonic()-start.value<args.seconds:
                    if abort.is_set() or any(p.exitcode not in (None,0) for p in ps):raise RuntimeError('Worker failed')
                    time.sleep(max(0,next_sample-time.monotonic()));now=time.monotonic();e=now-start.value
                    if e>=args.seconds:break
                    count+=1;values=[];ages=[];before=[];after=[];versions=[]
                    for i,s in enumerate(states):
                        with s['means'].get_lock():value=s['means'][0];stamp=s['stamps'][0]
                        old=s['temp'].value
                        if CONFIGS[i][3]=='live':
                            new=s['controller'](count,value,old)
                            v=s['version'].value+(new!=old)
                        else:
                            new=old;v=s['version'].value
                            while next_event<len(events) and events[next_event]['seconds']<=e:
                                event=events[next_event];new=event['temperature'];v=event['version'];next_event+=1
                        with s['temp'].get_lock():s['temp'].value=new;s['version'].value=v
                        values.append(value);ages.append(e-stamp);before.append(old);after.append(new);versions.append(v)
                    log.write(json.dumps(dict(seconds=e,sample=count,means=values,ages=ages,before=before,after=after,versions=versions))+'\n')
                    if count%100==0:log.flush()
                    next_sample=now+.01
            for p in ps:p.join(30)
            if any(p.is_alive() or p.exitcode!=0 for p in ps):raise RuntimeError('Worker shutdown failed')
            for cfg,s in zip(CONFIGS,states):
                if cfg[3]=='live':atomic(out/cfg[0]/f'seed{seed}.cooling.json',s['controller'].windows)
            verify_seed(out,seed,args.seconds)
            atomic(out/f'seed{seed}.completion.json',dict(status='complete'))
        report(out)
        atomic(out/'completion.json',dict(status='complete',runs=len(CONFIGS)*len(seeds),audit='passed'))
        atomic(out/'status.json',dict(status='complete'))
    except BaseException:
        abort.set()
        for p in ps:
            p.join(5)
            if p.is_alive():p.terminate();p.join()
        atomic(out/'failure.json',dict(error=traceback.format_exc()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seconds',type=float,default=10800);p.add_argument('--seeds',type=int,choices=range(1,5),default=4)
    main(p.parse_args())
