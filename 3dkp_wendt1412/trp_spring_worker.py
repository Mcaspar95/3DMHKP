"""TRP20 dynamics adaptation: zero clearance, near-integer extraction, fresh starts.

Derived from spring_3dkp_experiment.py; original experiments retain their defaults.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
VARIANTS=('relaxation','inertia','compaction','cycles')
SOURCE=ROOT/'experiments/adam_timescales_UR90_300s/alternate10.json'
INSTANCE=ROOT/'experiments/trp20_certified_seed1/instance.json'


def valid(p, active, dims, container):
    chosen=[j for j,a in enumerate(active) if a]
    if any(not math.isfinite(x) or x<0 or x+d>c for j in chosen for x,d,c in zip(p[j],dims[j],container)):
        return False
    return not any(all(min(p[i][k]+dims[i][k],p[j][k]+dims[j][k])-max(p[i][k],p[j][k])>0 for k in range(3))
                   for ii,i in enumerate(chosen) for j in chosen[ii+1:])


def kernels(clearance=.02, feasibility_margin=.0001):
    import mlx.core as mx
    def step(p,v,d,active,container,momentum,gravity,kick):
        centers=p+d/2
        delta=centers[:,:,None,:]-centers[:,None,:,:]
        # Minimum translation distance, including containment; positive gap for settling.
        depth=(d[:,None,:]+d[None,:,:])/2-mx.abs(delta)+clearance
        ids=mx.arange(d.shape[0]); off=ids[:,None]!=ids[None,:]
        touching=mx.all(depth>0,axis=-1)&off&active[:,:,None]&active[:,None,:]
        axis=mx.argmin(depth,axis=-1)
        sign=mx.where(delta!=0,mx.sign(delta),mx.where(ids[:,None]<ids[None,:],-1.,1.)[...,None])
        force=mx.sum(sign*depth*(mx.arange(3)==axis[...,None])*touching[...,None],axis=2)
        force=.35*force/mx.maximum(1.,mx.sqrt(mx.sum(touching,axis=-1)))[...,None]+gravity
        v=momentum*v+(1-momentum)*force+kick
        v=mx.clip(v,-3.,3.)*active[...,None]
        proposed=p+v
        clipped=mx.minimum(mx.maximum(proposed,0),container-d)
        v=mx.where(clipped!=proposed,0.,v)
        return mx.where(active[...,None],clipped,p),v
    def feasible(p,d,active,container):
        length=mx.minimum(p[:,:,None,:]+d[:,None,:],p[:,None,:,:]+d[None,:,:])-mx.maximum(p[:,:,None,:],p[:,None,:,:])
        ids=mx.arange(d.shape[0]); pairs=ids[:,None]<ids[None,:]
        overlaps=mx.any(mx.all(length>-feasibility_margin,axis=-1)&pairs&active[:,:,None]&active[:,None,:],axis=(1,2))
        inside=mx.all(((p>=0)&(p<=container-d))|~active[...,None],axis=(1,2))
        return inside&~overlaps
    return mx.compile(step),mx.compile(feasible)


def initialize(seed, instance_path=INSTANCE):
    from instance_io import load_instance
    x=load_instance(instance_path,gamma=0); ids=sorted(x['items']); d=[x['items'][i] for i in ids]; c=x['vehicles'][1]
    rng=random.Random(seed)
    p=[[[rng.random()*(upper-side) for upper,side in zip(c,ds)] for ds in d] for _ in range(20)]
    strengths=[[rng.uniform(.25,.75) for _ in d] for _ in range(20)]
    from continuous_3dkp import extract_solution
    active=[]
    for pp, scores in zip(p,strengths):
        solution=extract_solution(x,[pp],[scores])
        active.append([i in solution.served for i in ids])
    return p,active,d,c,[x['revenues'][i] for i in ids],ids


def worker(args):
    import mlx.core as mx
    p,active,d,c,profits,ids=initialize(args.seed,getattr(args,'instance',INSTANCE)); population=len(p)
    # Physical coordinates make the integer container walls exactly representable.
    p=mx.array(p).tolist()
    assert all(valid(pp,aa,d,c) for pp,aa in zip(p,active)), 'float32 initialization is infeasible'
    initial=json.loads(json.dumps({'positions':p,'active':active}))
    revenues=[sum(r for r,a in zip(profits,aa) if a) for aa in active]
    best_p=json.loads(json.dumps(p)); best_a=json.loads(json.dumps(active)); best_r=revenues[:]
    dims=mx.array(d); container=mx.array(c); step,feasible=kernels(clearance=0., feasibility_margin=0.)
    state=mx.array(p); velocities=mx.zeros_like(state); selected=mx.array(active)
    warm=step(state,velocities,dims,selected,container,mx.array(0.),mx.zeros((population,1,3)),mx.zeros_like(state))
    mx.eval(warm,feasible(state,dims,selected,container))
    rng=random.Random(args.seed); acceptance_rng=random.Random(args.seed ^ 87231); history=[]; attempts=0; successes=0; steps=0; roundoff_rejections=0
    start=time.perf_counter(); last_log=0.
    def record():
        nonlocal last_log
        history.append({'seconds':time.perf_counter()-start,'best_revenues':best_r[:], 'current_revenues':revenues[:], 'attempts':attempts,'feasible_trials':successes,'steps':steps})
        if history[-1]['seconds']-last_log>=30:
            print(json.dumps({'seconds':history[-1]['seconds'],'best':max(best_r),'mean':sum(best_r)/population}),flush=True)
            checkpoint={'variant':args.worker,'seed':args.seed,'actual_seconds':history[-1]['seconds'],
                        'best_revenues':best_r,'best_positions':best_p,'best_active':best_a,
                        'ids':ids,'dimensions':d,'container':c,'history':history,
                        'checkpoint_kind':'feasible archives only; not resumable optimizer state'}
            temporary=args.output/f'cycles_seed{args.seed}.checkpoint.tmp'
            temporary.write_text(json.dumps(checkpoint))
            temporary.replace(args.output/f'cycles_seed{args.seed}.checkpoint.json')
            last_log=history[-1]['seconds']
    record()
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
            rounded=mx.round(state)
            candidate=mx.where(mx.abs(state-rounded)<=1e-4,rounded,state)
            okay=feasible(candidate,dims,selected,container)
            saved=mx.where(okay[:,None,None],candidate,saved); found=found|okay
            mx.eval(state,velocities,saved,found)
        candidates=saved.tolist(); flags=found.tolist(); attempts+=1
        for chain,(candidate,aa,okay) in enumerate(zip(candidates,trial_a,flags)):
            if not okay: continue
            if not valid(candidate,aa,d,c):
                roundoff_rejections+=1
                continue
            successes+=1; revenue=sum(r for r,a in zip(profits,aa) if a)
            if revenue>best_r[chain]: best_p[chain]=candidate; best_a[chain]=aa[:]; best_r[chain]=revenue
            temperature=(sum(profits)*.05)*(.02**fraction)
            if revenue>=revenues[chain] or acceptance_rng.random()<math.exp((revenue-revenues[chain])/temperature):
                p[chain]=candidate; active[chain]=aa[:]; revenues[chain]=revenue
        record()
    assert all(valid(pp,aa,d,c) for pp,aa in zip(best_p,best_a))
    result={'variant':args.worker,'seconds_budget':args.seconds,'actual_seconds':time.perf_counter()-start,'seed':args.seed,
            'population':population,'initial':initial,'initial_sha256':hashlib.sha256(json.dumps(initial).encode()).hexdigest(),
            'initial_revenues':history[0]['best_revenues'],'best_revenues':best_r,'best_positions':best_p,'best_active':best_a,
            'ids':ids,'dimensions':d,'container':c,'history':history,'attempts':attempts,'feasible_trials':successes,'steps':steps,
            'roundoff_rejections':roundoff_rejections,'strict_cpu_feasible':True,'box_deletion_repair':False}
    (args.output/f'cycles_seed{args.seed}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(args.worker,'best',max(best_r),'mean',sum(best_r)/population,'attempts',attempts,flush=True)
