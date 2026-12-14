"""Population-four factorial: shared/individual live cooling x 0/30% cooperation."""
import gzip
import argparse, json, multiprocessing as mp, shutil, time, traceback
from pathlib import Path
from statistics import mean
from benchmark_anchor_population import ROOT, INSTANCE, atomic, audit
from benchmark_anchor_single_replay import digest
from adaptive_anchor_temperature import PopulationPlateauCooling
from instance_io import load_instance

CONFIGS=[('shared_c0',0.,False),('shared_c30',.3,False),('individual_c0',0.,True),('individual_c30',.3,True)]

def worker(out,seed,index,seconds,start,temps,versions,signals,stamp,ready,abort):
    from anchor_sa import anchor_repair_simulated_annealing
    name,coop,individual=CONFIGS[index];path=Path(out)/name/f'seed{seed}.json'
    data=load_instance(INSTANCE,m=1,gamma=0)
    result=dict(population=4,cooperation=coop,individual_cooling=individual,seed=seed,status='running',revenue=0,packing={'1':[]},history=[dict(seconds=0,revenue=0)],diagnostics=[],temperature_applications=[])
    latest={};reported=set();last_write=0;last_versions=None
    def elapsed():return time.monotonic()-start.value
    def metrics(m):latest.clear();latest.update(m)
    def control(values):
        nonlocal last_versions
        with signals.get_lock():signals[:]=values;stamp.value=elapsed()
        with temps.get_lock():ts=list(temps);vs=list(versions)
        if vs!=last_versions:
            result['temperature_applications'].append(dict(seconds=elapsed(),versions=vs,temperatures=ts));last_versions=vs
        return ts
    def publish(sol):
        nonlocal last_write
        if not ready.value:
            with signals.get_lock():signals[:]=[s.objective for s in sol.population_members];stamp.value=0
            ready.value=1
            while start.value==0 and not abort.is_set():time.sleep(.001)
        e=elapsed()
        for cutoff in (300,900):
            if e>=cutoff and cutoff<=seconds and cutoff not in reported:
                atomic(path.with_name(f'seed{seed}.checkpoint{cutoff}.json'),dict(cutoff_seconds=cutoff,revenue=result['revenue'],packing=result['packing'],history=[h for h in result['history'] if h['seconds']<=cutoff]));reported.add(cutoff)
        if e>seconds:return
        best=sol.best_feasible_solution or sol
        if best.revenue>result['revenue']:
            packing={str(k):[dict(customer=b.customer,position=list(b.position),dims=list(b.dims)) for b in boxes] for k,boxes in best.packing.items()}
            result.update(revenue=audit(data,packing),packing=packing);result['history'].append(dict(seconds=e,revenue=result['revenue']));atomic(path,result)
        if not result['diagnostics'] or e-result['diagnostics'][-1]['seconds']>=5:
            with temps.get_lock():ts=list(temps)
            result['diagnostics'].append(dict(seconds=e,temperatures=ts,current_revenues=[s.objective for s in sol.population_members],steps=sol.search_steps,metrics=dict(latest)))
        if e-last_write>=5:
            atomic(path.with_suffix('.progress.json'),dict(seconds=e,revenue=result['revenue'],steps=sol.search_steps,status='running'));last_write=e
    try:
        cpu=time.process_time();began=time.monotonic()
        sol=anchor_repair_simulated_annealing(data,population_size=4,seed=seed,iterations=10**18,cooling_rate=1,cotrans_probability=coop,allow_rotations=True,progress_interval=100,progress_callback=publish,individual_temperature_control=control,diagnostics_observer=metrics,capture_population=True,stop_callback=lambda:abort.is_set() or elapsed()>=seconds)
        publish(sol)
        result.update(status='complete' if not abort.is_set() else 'aborted',stop_reason='wall_time_limit' if not abort.is_set() else 'peer_failure',elapsed_seconds=elapsed(),cpu_seconds=time.process_time()-cpu,total_seconds_including_initialization=time.monotonic()-began,steps=sol.search_steps,final_search_metrics=latest)
    except BaseException:
        result.update(status='failed',error=traceback.format_exc());abort.set()
    atomic(path,result)

def audit_seed(out,seed,seconds,initial):
    data=load_instance(INSTANCE,m=1,gamma=0);rs=[]
    controllers=[[PopulationPlateauCooling(100,3,.95) for _ in range(4 if individual else 1)] for _,_,individual in CONFIGS]
    tables=[[{0:(0,initial)} for _ in range(4)] for _ in CONFIGS]
    count=0;last=0;versions=[[0]*4 for _ in CONFIGS];temperatures=[[initial]*4 for _ in CONFIGS];max_ages=[0]*4
    logpath=out/f'seed{seed}.controller.jsonl'
    stream_opener=lambda: logpath.open() if logpath.exists() else gzip.open(str(logpath)+'.gz','rt')
    with stream_opener() as stream:
        for line in stream:
            row=json.loads(line);count+=1
            assert row['sample']==count and last<row['seconds']<seconds
            last=row['seconds']
            for i,(_,_,individual) in enumerate(CONFIGS):
                values=row['signals'][i];max_ages[i]=max(max_ages[i],row['ages'][i])
                for j,ctrl in enumerate(controllers[i]):
                    old=temperatures[i][j];new=ctrl(count,values[j] if individual else sum(values)/4,old)
                    targets=[j] if individual else range(4)
                    for k in targets:
                        if new!=old:
                            versions[i][k]+=1;tables[i][k][versions[i][k]]=(last,new)
                        temperatures[i][k]=new
                assert row['temperatures'][i]==temperatures[i] and row['versions'][i]==versions[i]
    checks=[]
    for i,(name,coop,individual) in enumerate(CONFIGS):
        r=json.loads((out/name/f'seed{seed}.json').read_text());rs.append(r)
        assert r['status']=='complete' and r['stop_reason']=='wall_time_limit'
        assert audit(data,r['packing'])==r['revenue']
        assert all(h['seconds']<=seconds for h in r['history']) and all(d['seconds']<=seconds for d in r['diagnostics'])
        assert r['final_search_metrics']['moves']['local']['attempts']==4*r['steps']
        if coop==0:assert all(v==0 for v in r['final_search_metrics']['moves']['cooperation'].values())
        for cutoff in (300,900):
            if cutoff<=seconds:
                c=json.loads((out/name/f'seed{seed}.checkpoint{cutoff}.json').read_text());assert audit(data,c['packing'])==c['revenue']
                assert all(h['seconds']<=cutoff for h in c['history'])
        assert [c.windows for c in controllers[i]]==json.loads((out/name/f'seed{seed}.cooling.json').read_text())
        seen=[set() for _ in range(4)];lags=[]
        for a in r['temperature_applications']:
            for j,(v,t) in enumerate(zip(a['versions'],a['temperatures'])):
                when,expected=tables[i][j][v];assert t==expected and a['seconds']>=when
                if v not in seen[j]:lags.append(a['seconds']-when)
                seen[j].add(v)
        checks.append(dict(arm=name,versions=versions[i],skipped_versions=[sorted(set(tables[i][j])-seen[j]) for j in range(4)],max_application_lag=max(lags,default=0),max_measurement_age=max_ages[i],sample_interval=last/count))
    atomic(out/f'seed{seed}.review.json',dict(status='passed',checks=checks))
    return rs

def finish(out,manifest,results):
    for name,h in manifest['source_hashes'].items():assert digest(out/'source_snapshot'/name)==h
    for name,h in manifest['bks_hashes'].items():assert digest(ROOT/name)==h
    assert digest(INSTANCE)==manifest['instance_sha256']
    seeds=manifest['seeds'];seconds=manifest['seconds']
    lines=['# Population 4: individual versus shared cooling','',
        'Four concurrent arms per seed; four paired seeds at 10800 seconds in production. Initialization excluded. Each live controller samples latest current revenue on a common nominal 0.01-second clock, 100 samples/window, three stale windows, factor0.95 and reset. Shared controllers use the mean of four candidates; individual controllers use their own candidate. Missed samples are not backfilled. Local and cooperation moves use recipient temperature; temperatures and controller state are never copied from donors. Signals include cooperation outcomes. No restarts, no stagnation stop, no BKS initialization.','',
        'Four seeds are exploratory. Effects include adaptive cooling feedback. Wall budgets are matched; inspect CPU and proposals. Final counters include shutdown overhead; scored histories stay within budget.','',
        '| Budget | Arm | '+ ' | '.join(f'Seed {s}' for s in seeds)+' | Mean | Best |','|---|---|'+ '---|'*len(seeds)+'---|---|']
    for cutoff in [c for c in (300,900) if c<=seconds]+[seconds]:
        for i,(name,_,_) in enumerate(CONFIGS):
            values=[results[s][i]['revenue'] if cutoff==seconds else json.loads((out/name/f'seed{s}.checkpoint{cutoff}.json').read_text())['revenue'] for s in seeds]
            lines.append(f'| {cutoff:g} | {name} | '+' | '.join(f'{v:g}' for v in values)+f' | {mean(values):.2f} | {max(values):g} |')
    lines+=['','| Difference | '+ ' | '.join(f'Seed {s}' for s in seeds)+' | Mean | Wins |','|---|'+ '---|'*len(seeds)+'---|---|']
    for a,b in [(3,1),(3,2),(2,0),(1,0)]:
        ds=[results[s][a]['revenue']-results[s][b]['revenue'] for s in seeds]
        lines.append(f'| {CONFIGS[a][0]} minus {CONFIGS[b][0]} | '+' | '.join(f'{d:+g}' for d in ds)+f' | {mean(ds):+.2f} | {sum(d>0 for d in ds)}/{len(ds)} |')
    interaction=[(results[s][3]['revenue']-results[s][2]['revenue'])-(results[s][1]['revenue']-results[s][0]['revenue']) for s in seeds]
    lines+=['',f'Mean interaction (cooperation benefit with individual cooling minus cooperation benefit with shared cooling): {mean(interaction):+.2f}.','', '| Arm | Mean CPU s | Mean proposals | Mean final-20% gain |','|---|---|---|---|']
    for i,(name,_,_) in enumerate(CONFIGS):
        rs=[results[s][i] for s in seeds]
        lines.append(f"| {name} | {mean(r['cpu_seconds'] for r in rs):.2f} | {mean(sum(m['attempts'] for m in r['final_search_metrics']['moves'].values()) for r in rs):.2f} | {mean(r['revenue']-max(h['revenue'] for h in r['history'] if h['seconds']<=.8*seconds) for r in rs):.2f} |")
    if manifest.get('recovery_note'):lines+=['',manifest['recovery_note']]
    if manifest.get('bks_changes_since_original'):lines+=['','BKS file hashes changed between original and recovery launches (listed in manifest); no BKS is used as a search input. Recovery verifies the current BKS hashes remain unchanged.']
    lines+=['','All packing/revenue, cutoff, zero-cooperation and per-controller replay audits passed. All saved source, instance and BKS hashes matched. Per-seed reviews report actual sampling cadence, measurement ages and temperature application lags. BKS files unchanged;604880 is a relaxation bound, not a known optimum.']
    (out/'FULL_COMPARISON.md').write_text('\n'.join(lines)+'\n')
    atomic(out/'final_review.json',dict(status='passed',runs=len(seeds)*4,seeds={s:json.loads((out/f'seed{s}.review.json').read_text()) for s in seeds}))

def main(args):
    out=Path(args.output).resolve()
    if shutil.disk_usage(out.parent).free < 1024**3:raise RuntimeError('At least 1 GiB free disk required')
    if out.exists():raise RuntimeError('Output exists')
    out.mkdir(parents=True);snap=out/'source_snapshot';snap.mkdir();hashes={}
    for f in [*ROOT.glob('*.py'),ROOT/'native_decoder.c']:
        shutil.copy2(f,snap/f.name);hashes[f.name]=digest(f)
    shutil.copy2(INSTANCE,out/'instance.json');initial=max(1.,sum(load_instance(INSTANCE,m=1,gamma=0)['revenues'].values())*.05)
    manifest=dict(configs=CONFIGS,population=4,seeds=list(range(1,args.seeds+1)),seconds=args.seconds,initial_temperature=initial,source_hashes=hashes,instance_sha256=digest(INSTANCE),bks_hashes={str(f.relative_to(ROOT)):digest(f) for f in INSTANCE.parent.glob('*.bks.json')},sample_seconds=.01,window=100,patience=3,factor=.95)
    if args.reuse_completed:
        previous=Path(args.reuse_completed).resolve()
        old=json.loads((previous/'manifest.json').read_text())
        assert args.seconds==old['seconds'] and args.seeds==4
        for name,h in old['source_hashes'].items():
            assert digest(ROOT/name)==h, f'Original source changed: {name}'
        manifest['bks_changes_since_original']={name:dict(original=h,current=digest(ROOT/name)) for name,h in old['bks_hashes'].items() if digest(ROOT/name)!=h}
        assert digest(INSTANCE)==old['instance_sha256']
        reused={}
        for seed in (1,2):
            for src in [previous/f'seed{seed}.controller.jsonl',previous/f'seed{seed}.review.json',*[f for cfg in CONFIGS for f in (previous/cfg[0]).glob(f'seed{seed}.*') if not f.name.endswith('.tmp')]]:
                rel=src.relative_to(previous);dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst) if src.suffix!='.jsonl' else __import__('os').link(src,dst)
                reused[str(rel)]=digest(src)
        manifest.update(reused_from=str(previous),reused_seeds=[1,2],reused_hashes=reused,recovery_note='Disk-full interruption during seed3; seed3 restarted fresh, seed4 new. New logs gzip level1; same solver and controller semantics. Execution conditions may differ.')
    atomic(out/'manifest.json',manifest);ctx=mp.get_context('spawn');ps=[];abort=ctx.Event();results={}
    try:
        for seed in manifest['seeds']:
            if args.reuse_completed and seed in (1,2):
                results[seed]=audit_seed(out,seed,args.seconds,initial);continue
            for name,h in hashes.items():
                if digest(ROOT/name)!=h:raise RuntimeError(f'Source changed: {name}')
            start=ctx.Value('d',0);abort=ctx.Event();states=[];ps=[]
            for i,(_,_,individual) in enumerate(CONFIGS):
                ts=ctx.Array('d',[initial]*4);vs=ctx.Array('i',4);signals=ctx.Array('d',4);stamp=ctx.Value('d',0);ready=ctx.Value('i',0)
                states.append(dict(temps=ts,versions=vs,signals=signals,stamp=stamp,ready=ready,controllers=[PopulationPlateauCooling(100,3,.95) for _ in range(4 if individual else 1)]))
                p=ctx.Process(target=worker,args=(str(out),seed,i,args.seconds,start,ts,vs,signals,stamp,ready,abort));ps.append(p);p.start()
            deadline=time.monotonic()+60
            while not all(s['ready'].value for s in states):
                if abort.is_set() or any(p.exitcode is not None for p in ps) or time.monotonic()>deadline:raise RuntimeError('Initialization failed')
                time.sleep(.01)
            start.value=time.monotonic();next_sample=start.value+.01;count=0
            atomic(out/'status.json',dict(status='running',seed=seed,total_seeds=args.seeds,batch_started_unix=time.time(),seconds_per_batch=args.seconds))
            with gzip.open(out/f'seed{seed}.controller.jsonl.gz','wt',compresslevel=1) as log:
                while time.monotonic()-start.value<args.seconds:
                    if abort.is_set() or any(p.exitcode not in (None,0) for p in ps):raise RuntimeError('Worker failed')
                    time.sleep(max(0,next_sample-time.monotonic()));now=time.monotonic();e=now-start.value
                    if e>=args.seconds:break
                    count+=1;row=dict(seconds=e,sample=count,signals=[],ages=[],temperatures=[],versions=[])
                    for i,s in enumerate(states):
                        with s['signals'].get_lock():values=list(s['signals']);age=e-s['stamp'].value
                        with s['temps'].get_lock():
                            for j,ctrl in enumerate(s['controllers']):
                                old=s['temps'][j];new=ctrl(count,values[j] if CONFIGS[i][2] else sum(values)/4,old)
                                for k in ([j] if CONFIGS[i][2] else range(4)):
                                    if new!=old:s['versions'][k]+=1
                                    s['temps'][k]=new
                            row['temperatures'].append(list(s['temps']));row['versions'].append(list(s['versions']))
                        row['signals'].append(values);row['ages'].append(age)
                    log.write(json.dumps(row)+'\n')
                    if count%100==0:log.flush()
                    if count%1000==0 and shutil.disk_usage(out).free<256*1024**2:raise RuntimeError('Stopping with disk reserve below 256 MiB')
                    next_sample=now+.01
            for p in ps:p.join(30)
            if any(p.is_alive() or p.exitcode!=0 for p in ps):raise RuntimeError('Worker shutdown failed')
            for cfg,s in zip(CONFIGS,states):atomic(out/cfg[0]/f'seed{seed}.cooling.json',[c.windows for c in s['controllers']])
            results[seed]=audit_seed(out,seed,args.seconds,initial)
        finish(out,manifest,results)
        atomic(out/'completion.json',dict(status='complete',runs=4*args.seeds,audit='passed'));atomic(out/'status.json',dict(status='complete'))
    except BaseException:
        abort.set()
        for p in ps:
            p.join(5)
            if p.is_alive():p.terminate();p.join()
        atomic(out/'failure.json',dict(error=traceback.format_exc()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--reuse-completed');p.add_argument('--seconds',type=float,default=10800);p.add_argument('--seeds',type=int,choices=range(1,5),default=4);main(p.parse_args())
