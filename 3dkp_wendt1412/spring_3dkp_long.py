"""Continue spring cycles until the best-population mean levels off, with resumable checkpoints."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
from spring_3dkp_experiment import kernels, valid, ROOT, INSTANCE


def plateau(history, now, window, threshold, minimum):
    if now<minimum or now<window: return False,None
    earlier=[r for r in history if r['seconds']<=now-window]
    if not earlier: return False,None
    old=sum(earlier[-1]['best_revenues'])/len(earlier[-1]['best_revenues'])
    new=sum(history[-1]['best_revenues'])/len(history[-1]['best_revenues'])
    gain=new-old
    return gain/max(old,1)<threshold,gain


def worker(args):
    import mlx.core as mx
    from instance_io import load_instance
    x=load_instance(INSTANCE,gamma=0); ids=sorted(x['items']); d=[x['items'][i] for i in ids]; c=x['vehicles'][1]
    profits=[x['revenues'][i] for i in ids]
    previous=json.loads(args.source.read_text())
    p=previous.get('current_positions',previous['best_positions'])
    active=json.loads(json.dumps(previous.get('current_active',previous['best_active'])))
    population=len(p)
    # Physical coordinates make the integer container walls exactly representable.
    p=mx.array(p).tolist()
    assert all(valid(pp,aa,d,c) for pp,aa in zip(p,active)), 'float32 initialization is infeasible'
    initial=json.loads(json.dumps({'positions':p,'active':active}))
    revenues=[sum(r for r,a in zip(profits,aa) if a) for aa in active]
    best_p=json.loads(json.dumps(previous['best_positions'])); best_a=json.loads(json.dumps(previous['best_active'])); best_r=previous['best_revenues'][:]
    dims=mx.array(d); container=mx.array(c); step,feasible=kernels()
    state=mx.array(p); velocities=mx.zeros_like(state); selected=mx.array(active)
    warm=step(state,velocities,dims,selected,container,mx.array(0.),mx.zeros((population,1,3)),mx.zeros_like(state))
    mx.eval(warm,feasible(state,dims,selected,container))
    rng=random.Random(args.seed); acceptance_rng=random.Random(args.seed ^ 87231); history=[]; attempts=0; successes=0; steps=0; roundoff_rejections=0
    offset=0.; confirmations=0; last_check=0.; stop_reason='time_limit'
    if 'rng_state' in previous:
        def tuples(v): return tuple(tuples(x) for x in v) if isinstance(v,list) else v
        rng.setstate(tuples(previous['rng_state'])); acceptance_rng.setstate(tuples(previous['acceptance_rng_state']))
        history=previous['history'];offset=previous['actual_seconds'];initial=previous['initial']
        attempts=previous['attempts'];successes=previous['feasible_trials'];steps=previous['steps']
        roundoff_rejections=previous['roundoff_rejections']
        confirmations=previous.get('plateau_confirmations',0)
    start=time.perf_counter();last_check=offset
    def elapsed_time(): return offset+time.perf_counter()-start
    def checkpoint(reason):
        assert all(valid(pp,aa,d,c) for pp,aa in zip(best_p,best_a))
        assert all(sum(r for r,a in zip(profits,aa) if a)==revenue for aa,revenue in zip(best_a,best_r))
        result={'variant':'cycles','actual_seconds':elapsed_time(),'seed':args.seed,'population':population,
                'initial':initial,'initial_sha256':hashlib.sha256(json.dumps(initial).encode()).hexdigest(),
                'initial_revenues':history[0]['best_revenues'],'best_revenues':best_r[:],
                'best_positions':best_p,'best_active':best_a,'current_positions':p,'current_active':active,
                'current_revenues':revenues,'ids':ids,'dimensions':d,'container':c,'history':history,
                'attempts':attempts,'feasible_trials':successes,'steps':steps,'roundoff_rejections':roundoff_rejections,
                'strict_cpu_feasible':True,'box_deletion_repair':False,'rng_state':rng.getstate(),
                'acceptance_rng_state':acceptance_rng.getstate(),'stop_reason':reason,'temperature':args.temperature,
                'plateau_confirmations':confirmations,'plateau_window':args.plateau_window,
                'plateau_threshold':args.plateau_threshold,'minimum_seconds':args.minimum_seconds}
        temp=args.output/'checkpoint.tmp';temp.write_text(json.dumps(result)+'\n');temp.replace(args.output/'checkpoint.json')
    def record():
        history.append({'seconds':elapsed_time(),'best_revenues':best_r[:], 'current_revenues':revenues[:], 'attempts':attempts,'feasible_trials':successes,'steps':steps})
    record(); checkpoint('running')
    while time.perf_counter()-start<args.seconds:
        elapsed=time.perf_counter()-start; fraction=min(1.,elapsed/args.seconds)
        trial=json.loads(json.dumps(p)); trial_a=json.loads(json.dumps(active))
        corner=[]
        for pp,aa in zip(trial,trial_a):
            excluded=[j for j,a in enumerate(aa) if not a]
            if excluded:
                add=rng.choices(excluded,weights=[profits[j] for j in excluded])[0]
                included=[j for j,a in enumerate(aa) if a]
                # Same proposal stream and rule in every variant; replacements allow escape.
                if included and rng.random()<.35:
                    remove=rng.choice(included); aa[remove]=False
                aa[add]=True
                pp[add]=[rng.random()*(upper-side) for upper,side in zip(c,d[add])]
            corner.append([[rng.choice([-1.,1.]) for _ in range(3)]])
        state=mx.array(trial); selected=mx.array(trial_a); velocities=mx.zeros_like(state)
        saved=state; found=mx.zeros((population,),dtype=mx.bool_)
        trial_start=time.perf_counter(); duration=min(.75,max(0.,args.seconds-(trial_start-start)))
        shook=False
        while time.perf_counter()-trial_start<duration:
            phase=(time.perf_counter()-trial_start)/max(duration,1e-9)
            # Compaction always has a release/settling tail; cycles also reverse direction.
            pressure=.025 if args.worker in ('compaction','cycles') and phase<.6 else 0.
            direction=mx.array(corner) if args.worker=='cycles' else -mx.ones((population,1,3))
            if args.worker=='cycles' and phase>=.3: direction=-direction
            gravity=pressure*direction
            kick=mx.zeros_like(state)
            if args.worker=='cycles' and phase>=.3 and not shook:
                kick=.5*mx.random.normal(state.shape,key=mx.random.key(args.seed+attempts*104729)); shook=True
            momentum=mx.array(0. if args.worker=='relaxation' else .8)
            for inner in range(10):
                state,velocities=step(state,velocities,dims,selected,container,momentum,gravity,kick if inner==0 else mx.zeros_like(state))
                steps+=1
            okay=feasible(state,dims,selected,container)
            saved=mx.where(okay[:,None,None],state,saved); found=found|okay
            mx.eval(state,velocities,saved,found)
        candidates=saved.tolist(); flags=found.tolist(); attempts+=1
        for chain,(candidate,aa,okay) in enumerate(zip(candidates,trial_a,flags)):
            if not okay: continue
            if not valid(candidate,aa,d,c):
                roundoff_rejections+=1
                continue
            successes+=1; revenue=sum(r for r,a in zip(profits,aa) if a)
            if revenue>best_r[chain]: best_p[chain]=candidate; best_a[chain]=aa[:]; best_r[chain]=revenue
            temperature=args.temperature
            if revenue>=revenues[chain] or acceptance_rng.random()<math.exp((revenue-revenues[chain])/temperature):
                p[chain]=candidate; active[chain]=aa[:]; revenues[chain]=revenue
        record()
        now=elapsed_time()
        if now-last_check>=args.check_every:
            last_check=now
            flat,gain=plateau(history,now,args.plateau_window,args.plateau_threshold,args.minimum_seconds)
            confirmations=confirmations+1 if flat else 0
            checkpoint('running')
            print(json.dumps({'seconds':round(now,1),'mean':sum(best_r)/population,'best':max(best_r),
                              'window_gain':gain,'confirmations':confirmations,'attempts':attempts}),flush=True)
            if confirmations>=2:
                stop_reason='population_mean_plateau';break
    assert all(valid(pp,aa,d,c) for pp,aa in zip(best_p,best_a))
    checkpoint(stop_reason)
    print('Finished:',stop_reason,'mean',sum(best_r)/population,'best',max(best_r),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'experiments/spring_dynamics_UR90_300s_verified/cycles.json')
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/spring_cycles_UR90_long')
    parser.add_argument('--seconds',type=float,default=3600)
    parser.add_argument('--seed',type=int,default=2)
    parser.add_argument('--temperature',type=float,default=100.)
    parser.add_argument('--plateau-window',type=float,default=600)
    parser.add_argument('--plateau-threshold',type=float,default=.001)
    parser.add_argument('--minimum-seconds',type=float,default=900)
    parser.add_argument('--check-every',type=float,default=60)
    args=parser.parse_args();args.worker='cycles'
    args.output.mkdir(exist_ok=True,parents=True)
    if (args.output/'checkpoint.json').exists():raise RuntimeError('Choose a new output directory; existing checkpoints are never overwritten by a new run')
    snapshot=args.output/'source_snapshot';snapshot.mkdir(exist_ok=True)
    hashes={}
    for path in [Path(__file__).resolve(),ROOT/'spring_3dkp_experiment.py',ROOT/'instance_io.py',args.source,INSTANCE]:
        data=path.read_bytes();(snapshot/path.name).write_bytes(data);hashes[str(path)]=hashlib.sha256(data).hexdigest()
    (args.output/'manifest.json').write_text(json.dumps({'source_sha256':hashes,'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'device':'single worker, Metal GPU','started_unix':time.time()},indent=2))
    worker(args)

if __name__=='__main__': main()
