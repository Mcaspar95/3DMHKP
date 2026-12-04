"""Standalone single-chain live-temperature runner, matching benchmark policy."""
import multiprocessing as mp
from pathlib import Path
import time
import traceback
from adaptive_anchor_temperature import PopulationPlateauCooling
from instance_io import load_instance
from cpu_support import audit,save


def worker(instance_path,out,seed,seconds,rotations,start,temp,mean,stamp,ready,abort,version):
    from anchor_sa import anchor_repair_simulated_annealing
    data=load_instance(instance_path,m=1,gamma=0);data['allow_rotations']=rotations
    path=Path(out)/'result.json'
    result=dict(solver='anchor',seed=seed,rotations=rotations,status='running',revenue=0,
                packing={'1':[]},history=[dict(seconds=0,revenue=0)],diagnostics=[],temperature_applications=[])
    latest={};reported=set();last_write=0;last_version=-1
    def elapsed():return time.monotonic()-start.value
    def metrics(m):latest.clear();latest.update(m)
    def temperature():
        nonlocal last_version
        with temp.get_lock():t=temp.value;v=version.value
        if v!=last_version:
            result['temperature_applications'].append(dict(seconds=elapsed(),version=v,temperature=t));last_version=v
        return t
    def observe(sweep,average,t):
        with mean.get_lock():mean.value=average;stamp.value=elapsed()
        return t
    def publish(sol):
        nonlocal last_write
        if not ready.value:
            with mean.get_lock():mean.value=sol.population_average_objective;stamp.value=0
            ready.value=1
            while start.value==0 and not abort.is_set():time.sleep(.001)
        e=elapsed()
        for cutoff in (300,900):
            if e>=cutoff and cutoff<=seconds and cutoff not in reported:
                save(path.parent/f'checkpoint{cutoff}.json',dict(seconds=cutoff,revenue=result['revenue'],packing=result['packing']));reported.add(cutoff)
        if e>seconds:return
        best=getattr(sol,'best_feasible_solution',None) or sol
        if best.revenue>result['revenue']:
            packing={str(k):[dict(customer=b.customer,position=list(b.position),dims=list(b.dims)) for b in bs] for k,bs in best.packing.items()}
            revenue=audit(data,packing);result.update(revenue=revenue,packing=packing)
            result['history'].append(dict(seconds=e,revenue=revenue));save(path,result)
        if not result['diagnostics'] or e-result['diagnostics'][-1]['seconds']>=5:
            result['diagnostics'].append(dict(seconds=e,temperature=sol.temperature,steps=sol.search_steps,mean=sol.population_average_objective,acceptance=sol.acceptance_rate,metrics=dict(latest)))
        if e-last_write>=5:
            save(path.parent/'progress.json',dict(seconds=e,revenue=result['revenue'],steps=sol.search_steps));last_write=e
    try:
        cpu=time.process_time();began=time.monotonic()
        sol=anchor_repair_simulated_annealing(data,population_size=1,seed=seed,iterations=10**18,
            cooling_rate=1.,cotrans_probability=0.,allow_rotations=rotations,progress_interval=100,
            progress_callback=publish,temperature_control=temperature,population_temperature_control=observe,
            diagnostics_observer=metrics,stop_callback=lambda:abort.is_set() or elapsed()>=seconds)
        publish(sol)
        result.update(status='complete' if not abort.is_set() else 'aborted',elapsed_seconds=elapsed(),
            budget_seconds=seconds,cpu_seconds=time.process_time()-cpu,total_seconds_including_initialization=time.monotonic()-began,
            steps=sol.search_steps,final_search_metrics=latest)
        assert audit(data,result['packing'])==result['revenue']
    except BaseException:
        result.update(status='failed',error=traceback.format_exc());abort.set()
    save(path,result)


def run(instance_path,out,seed,seconds,rotations):
    ctx=mp.get_context('spawn');start=ctx.Value('d',0);abort=ctx.Event()
    initial=max(1.,sum(load_instance(instance_path,m=1,gamma=0)['revenues'].values())*.05)
    temp=ctx.Value('d',initial);mean=ctx.Value('d',0);stamp=ctx.Value('d',0)
    ready=ctx.Value('i',0);version=ctx.Value('i',0)
    process=ctx.Process(target=worker,args=(str(instance_path),str(out),seed,seconds,rotations,start,temp,mean,stamp,ready,abort,version))
    controller=PopulationPlateauCooling(100,3,.95)
    process.start();count=0
    try:
        deadline=time.monotonic()+120
        while not ready.value:
            if abort.is_set() or process.exitcode is not None or time.monotonic()>deadline:raise RuntimeError('Anchor initialization failed; see result.json')
            time.sleep(.01)
        start.value=time.monotonic();next_sample=start.value+.01
        while time.monotonic()-start.value<seconds:
            if abort.is_set() or process.exitcode not in (None,0):raise RuntimeError('Anchor worker failed; see result.json')
            time.sleep(max(0,next_sample-time.monotonic()));now=time.monotonic()
            if now-start.value>=seconds:break
            count+=1
            with mean.get_lock():value=mean.value
            old=temp.value;new=controller(count,value,old)
            with temp.get_lock():
                if new!=old:version.value+=1
                temp.value=new
            next_sample=now+.01
        process.join(30)
        if process.is_alive() or process.exitcode!=0:raise RuntimeError('Anchor worker did not finish normally')
        import json
        result=json.loads((out/'result.json').read_text())
        if result['status']!='complete':raise RuntimeError(result.get('error',result['status']))
        save(out/'cooling.json',dict(window_samples=100,patience=3,factor=.95,sample_seconds=.01,samples=count,windows=controller.windows))
        return result
    finally:
        abort.set()
        if process.is_alive():
            process.join(3)
            if process.is_alive():process.terminate();process.join()
