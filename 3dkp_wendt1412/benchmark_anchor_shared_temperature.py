"""EP60 population arms sharing a wall-clock sampled, pooled cooling controller."""
import argparse, hashlib, json, multiprocessing as mp, os, resource, shutil, time, traceback
from pathlib import Path
from benchmark_anchor_population import ROOT, INSTANCE, audit, atomic
from instance_io import load_instance
from adaptive_anchor_temperature import PopulationPlateauCooling

SIZES=(2,5,10)

def worker(out, seed, idx, seconds, start, temp, means, stamps, ready, abort, version, cooperation=.3):
    from anchor_sa import anchor_repair_simulated_annealing
    n=SIZES[idx];path=Path(out)/f'p{n}'/f'seed{seed}.json'
    data=load_instance(INSTANCE,m=1,gamma=0)
    result=dict(population=n,seed=seed,status='running',revenue=0,packing={'1':[]},history=[dict(seconds=0,revenue=0)],diagnostics=[],temperature_applications=[])
    latest={};reported=set();last_write=0;last_version=-1
    def elapsed():return time.monotonic()-start.value
    def metrics(m):latest.clear();latest.update(m)
    def temperature():
        nonlocal last_version
        with temp.get_lock():t=temp.value;v=version.value
        if v!=last_version:
            result['temperature_applications'].append(dict(seconds=elapsed(),version=v,temperature=t));last_version=v
        return t
    def pooled(sweep,average,t):
        with means.get_lock():means[idx]=average;stamps[idx]=elapsed()
        return t
    def publish(sol):
        nonlocal last_write
        # First callback follows initialization: all arms start their search together.
        if not ready[idx]:
            with means.get_lock():means[idx]=sol.population_average_objective;stamps[idx]=0
            ready[idx]=1
            while start.value==0 and not abort.is_set():time.sleep(.001)
        e=elapsed()
        for cutoff in (300,900):
            if e>=cutoff and cutoff<=seconds and cutoff not in reported:
                atomic(path.parent/f'seed{seed}.checkpoint{cutoff}.json',dict(population=n,seed=seed,cutoff_seconds=cutoff,revenue=result['revenue'],packing=result['packing'],history=[h for h in result['history'] if h['seconds']<=cutoff],diagnostics=[d for d in result['diagnostics'] if d['seconds']<=cutoff]));reported.add(cutoff)
        if e>seconds:return
        best=getattr(sol,'best_feasible_solution',None) or sol
        if best.revenue>result['revenue']:
            packing={str(k):[dict(customer=b.customer,position=list(b.position),dims=list(b.dims)) for b in bs] for k,bs in best.packing.items()}
            revenue=audit(data,packing);result.update(revenue=revenue,packing=packing);result['history'].append(dict(seconds=e,revenue=revenue));atomic(path,result)
        if not result['diagnostics'] or e-result['diagnostics'][-1]['seconds']>=5:
            result['diagnostics'].append(dict(seconds=e,temperature=sol.temperature,steps=sol.search_steps,mean=sol.population_average_objective,acceptance=sol.acceptance_rate,metrics=dict(latest)))
        if e-last_write>=5:
            atomic(path.with_suffix('.progress.json'),dict(seconds=e,revenue=result['revenue'],steps=sol.search_steps,status='running'));last_write=e
    try:
        cpu=time.process_time();began=time.monotonic()
        sol=anchor_repair_simulated_annealing(data,population_size=n,seed=seed,iterations=10**18,cooling_rate=1.,cotrans_probability=cooperation,allow_rotations=True,progress_interval=100,progress_callback=publish,temperature_control=temperature,population_temperature_control=pooled,diagnostics_observer=metrics,stop_callback=lambda:abort.is_set() or elapsed()>=seconds)
        publish(sol);result.update(status='complete' if not abort.is_set() else 'aborted',stop_reason='wall_time_limit' if not abort.is_set() else 'peer_failure',elapsed_seconds=elapsed(),cpu_seconds=time.process_time()-cpu,total_seconds_including_initialization=time.monotonic()-began,steps=sol.search_steps,final_search_metrics=latest)
    except BaseException:
        result.update(status='failed',error=traceback.format_exc());abort.set()
    atomic(path,result)

def main(args):
    out=Path(args.output).resolve()
    if out.exists():raise RuntimeError('Output exists; refusing to overwrite')
    out.mkdir(parents=True);snap=out/'source_snapshot';snap.mkdir()
    hashes={}
    for f in [*ROOT.glob('*.py'),ROOT/'native_decoder.c']:
        shutil.copy2(f,snap/f.name);hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    shutil.copy2(INSTANCE,out/'instance.json')
    bks={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in INSTANCE.parent.glob('*.bks.json')}
    atomic(out/'manifest.json',dict(populations=SIZES,seeds=list(range(1,args.seeds+1)),seconds=args.seconds,cooperation=.3,factor=.95,sample_seconds=args.sample_seconds,window_samples=100,patience=3,source_hashes=hashes,instance_sha256=hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),bks_hashes=bks,definition='Pooled live mean weighted by candidate count (2+5+10). Fixed wall-time samples; 100 samples per window, three stale windows trigger shared T*=0.95. No cross-arm cooperation. All arms start after initialization barrier; budget excludes initialization, which is recorded separately. Workers read shared temperature at each sweep boundary; transition application timestamps recorded. Missed sampling deadlines are not backfilled.'))
    ctx=mp.get_context('spawn');initial=max(1.,sum(load_instance(INSTANCE,m=1,gamma=0)['revenues'].values())*.05)
    try:
        for seed in range(1,args.seeds+1):
            start=ctx.Value('d',0);temp=ctx.Value('d',initial);means=ctx.Array('d',3);stamps=ctx.Array('d',3);ready=ctx.Array('i',3);version=ctx.Value('i',0);abort=ctx.Event()
            ps=[ctx.Process(target=worker,args=(str(out),seed,i,args.seconds,start,temp,means,stamps,ready,abort,version)) for i in range(3)]
            for p in ps:p.start()
            deadline=time.monotonic()+60
            while not all(ready):
                if abort.is_set() or any(p.exitcode is not None for p in ps) or time.monotonic()>deadline:raise RuntimeError('Initialization failed')
                time.sleep(.01)
            start.value=time.monotonic();controller=PopulationPlateauCooling(window=100,patience=3,factor=.95);count=0;next_sample=start.value+args.sample_seconds
            atomic(out/'status.json',dict(status='running',seed=seed))
            with (out/f'seed{seed}.controller.jsonl').open('w') as log:
                while time.monotonic()-start.value<args.seconds:
                    if abort.is_set() or any(p.exitcode not in (None,0) for p in ps):raise RuntimeError('Worker failed')
                    time.sleep(max(0,next_sample-time.monotonic()));now=time.monotonic();e=now-start.value
                    if e>=args.seconds:break
                    with means.get_lock():values=list(means);ages=[e-v for v in stamps]
                    pooled_mean=sum(n*v for n,v in zip(SIZES,values))/sum(SIZES);count+=1;old=temp.value;new=controller(count,pooled_mean,old)
                    with temp.get_lock():
                        if new!=old:version.value+=1
                        temp.value=new
                    row=dict(seconds=e,sample=count,means=values,measurement_ages=ages,pooled_mean=pooled_mean,temperature_before=old,temperature_after=new,version=version.value)
                    log.write(json.dumps(row)+'\n')
                    if count%100==0:log.flush()
                    next_sample=now+args.sample_seconds
            for p in ps:p.join(30)
            if any(p.is_alive() or p.exitcode!=0 for p in ps):raise RuntimeError('Worker shutdown failed')
            for n in SIZES:
                r=json.loads((out/f'p{n}/seed{seed}.json').read_text());assert r['status']=='complete';assert audit(load_instance(INSTANCE,m=1,gamma=0),r['packing'])==r['revenue']
            atomic(out/f'seed{seed}.cooling.json',controller.windows)
        atomic(out/'completion.json',dict(status='complete',runs=3*args.seeds));atomic(out/'status.json',dict(status='complete'))
    except BaseException:
        abort.set()
        for p in ps:
            p.join(5)
            if p.is_alive():p.terminate();p.join()
        atomic(out/'failure.json',dict(error=traceback.format_exc()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seconds',type=float,default=10800);p.add_argument('--seeds',type=int,default=4);p.add_argument('--sample-seconds',type=float,default=.01);main(p.parse_args())
