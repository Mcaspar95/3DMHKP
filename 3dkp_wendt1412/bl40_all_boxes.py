"""Fixed-selection BL40 diagnostic: persist geometry while minimizing overlap.

Four seeds, each with five starts at each noise level 0.1/1/5 and five uniform
starts. No selection changes, rotations, box deletion, or rollback of motion.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
GROUPS=['noise_0.1','noise_1','noise_5','random']

def metrics(p,d,c):
    """Float64 metrics, including exact axis-separation (touching is feasible)."""
    p=np.asarray(p,dtype=np.float64);d=np.asarray(d,dtype=np.float64);c=np.asarray(c,dtype=np.float64)
    length=np.minimum(p[:,:,None,:]+d[None,:,None,:],p[:,None,:,:]+d[None,None,:,:])-np.maximum(p[:,:,None,:],p[:,None,:,:])
    pairs=np.triu(np.ones((len(d),len(d)),dtype=bool),1)
    collisions=np.all(length>0,axis=-1)&pairs
    volume=np.sum(np.prod(np.maximum(length,0),axis=-1)*pairs,axis=(1,2))
    delta=p[:,:,None,:]+d[None,:,None,:]/2-p[:,None,:,:]-d[None,None,:,:]/2
    depth=(d[:,None,:]+d[None,:,:])/2-np.abs(delta)
    penetration=np.maximum(np.min(depth,axis=-1),0)*pairs
    energy=.5*np.sum(penetration**2,axis=(1,2))
    inside=np.all(np.isfinite(p)&(p>=0)&(p+d<=c),axis=(1,2))
    return volume,energy,np.sum(collisions,axis=(1,2)),inside&~np.any(collisions,axis=(1,2))

def worker(args):
    import mlx.core as mx
    from trp_spring_worker import kernels
    source=json.loads((ROOT/'instances/BL40.json').read_text());certificate=json.loads((ROOT/'instances/BL40.bks.json').read_text())
    ids=sorted(map(int,source['items']));d=np.array([source['items'][str(i)] for i in ids]);c=np.array(source['containers']['1'])
    boxes={b['customer']:b for b in certificate['solution']['packing']['1']}
    assert set(boxes)==set(ids) and all(boxes[i]['dims']==list(d[j]) for j,i in enumerate(ids))
    known=np.array([boxes[i]['position'] for i in ids],dtype=float)
    assert metrics(known[None],d,c)[3][0] and sum(source['revenues'].values())==45331
    rng=random.Random(args.seed);initial=[];groups=[]
    for group in GROUPS:
        for _ in range(5):
            if group=='random':p=[[rng.random()*(cc-dd) for cc,dd in zip(c,ds)] for ds in d]
            else:
                sigma=float(group.split('_')[1]);p=[[min(max(v+rng.gauss(0,sigma),0),cc-dd) for v,cc,dd in zip(row,c,ds)] for row,ds in zip(known,d)]
            initial.append(p);groups.append(group)
    state=mx.array(np.asarray(initial,dtype=np.float32));velocity=mx.zeros_like(state);dims=mx.array(d.tolist(),dtype=mx.float32);container=mx.array(c.tolist(),dtype=mx.float32);active=mx.ones((20,len(ids)),dtype=mx.bool_)
    step,_=kernels(clearance=0.,feasibility_margin=0.)
    mx.eval(step(state,velocity,dims,active,container,mx.array(.8),mx.zeros((20,1,3)),mx.zeros_like(state)))
    initial=np.array(state.tolist());iv,ie,ic,ok=metrics(initial,d,c)
    assert not np.any(ok),'Non-control starts should be infeasible'
    best=initial.copy();best_v=iv.copy();best_e=ie.copy();best_pairs=ic.copy();solved=np.zeros(20,dtype=bool);first_hit=[None]*20
    history=[];steps=0;cycle=-1;shook=False;corner=None;last_record=-1.;last_log=-30.;last_save=-30.
    start=time.perf_counter()
    def record(force=False):
        nonlocal best,best_v,best_e,best_pairs,last_record,last_log,last_save,solved
        elapsed=time.perf_counter()-start
        if not force and elapsed-last_record<1:return
        raw=np.array(state.tolist(),dtype=float)
        rounded=np.rint(raw);snap=np.where(np.abs(raw-rounded)<=1e-4,rounded,raw)
        rv,re,rc,rf=metrics(raw,d,c);sv,se,sc,sf=metrics(snap,d,c)
        # Snap is a separately validated output correction, never fed into motion.
        use=sv<rv
        candidate=np.where(use[:,None,None],snap,raw);v=np.where(use,sv,rv);e=np.where(use,se,re);count=np.where(use,sc,rc);feasible=np.where(use,sf,rf)
        improved=v<best_v
        best[improved]=candidate[improved];best_v[improved]=v[improved];best_e[improved]=e[improved];best_pairs[improved]=count[improved]
        for j in range(20):
            if feasible[j] and not solved[j]:first_hit[j]=elapsed
        solved|=feasible
        row={'seconds':elapsed,'phase':'settling' if elapsed<args.seconds*.2 else ('cycles' if elapsed<args.seconds*.8 else 'final_settling'),
             'raw_volume':rv.tolist(),'raw_energy':re.tolist(),'raw_pairs':rc.tolist(),'best_volume':best_v.tolist(),'best_energy_at_volume_best':best_e.tolist(),'best_pairs':best_pairs.tolist(),'solved':solved.tolist(),'steps':steps}
        history.append(row);last_record=elapsed
        if elapsed-last_log>=30 or force:
            print(json.dumps({'seconds':elapsed,'phase':row['phase'],'best_volume_by_group':{g:float(np.mean(best_v[np.array(groups)==g])) for g in GROUPS},'solved':int(solved.sum())}),flush=True);last_log=elapsed
        if elapsed-last_save>=30 or force:
            result={'seed':args.seed,'seconds_budget':args.seconds,'elapsed_seconds':elapsed,'ids':ids,'dimensions':d.tolist(),'container':c.tolist(),'groups':groups,
                    'initial_positions':initial.tolist(),'initial_volume':iv.tolist(),'initial_energy':ie.tolist(),'initial_pairs':ic.tolist(),
                    'best_positions':best.tolist(),'best_volume':best_v.tolist(),'best_energy_at_volume_best':best_e.tolist(),'best_pairs':best_pairs.tolist(),
                    'solved':solved.tolist(),'first_hit_seconds':first_hit,'final_positions':raw.tolist(),'history':history,'steps':steps,'all_boxes_active':True,
                    'rotation':False,'snap_threshold':1e-4,'archive_criterion':'minimum sum of pairwise intersection volumes','selection_changes':0,'rollback':False}
            temp=args.output/f'seed{args.seed}.tmp';temp.write_text(json.dumps(result));temp.replace(args.output/f'seed{args.seed}.json');last_save=elapsed
    record(True)
    while time.perf_counter()-start<args.seconds:
        elapsed=time.perf_counter()-start
        gravity=mx.zeros((20,1,3));kick=mx.zeros_like(state)
        if args.seconds*.2<=elapsed<args.seconds*.8:
            offset=elapsed-args.seconds*.2;episode=int(offset/.75);phase=(offset/.75)%1
            if episode!=cycle:
                cycle=episode;shook=False;corner=mx.array([[[rng.choice([-1.,1.]) for _ in range(3)]] for _ in range(20)])
            if phase<.6:gravity=.025*corner*(1 if phase<.3 else -1)
            if phase>=.3 and not shook:
                kick=.5*mx.random.normal(state.shape,key=mx.random.key(args.seed+cycle*104729));shook=True
        frozen=mx.array(solved)[:,None,None]
        for k in range(10):
            moved,new_v=step(state,velocity,dims,active,container,mx.array(.8),gravity,kick if k==0 else mx.zeros_like(state))
            state=mx.where(frozen,state,moved);velocity=mx.where(frozen,0,new_v);steps+=1
        mx.eval(state,velocity)
        record()
    record(True)
    bv,be,bc,bf=metrics(best,d,c)
    assert np.array_equal(bv,best_v) and np.array_equal(bf,solved)
    print('COMPLETE',args.seed,'solved',int(solved.sum()),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=300);parser.add_argument('--seed',type=int)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/BL40_all_boxes_300s');args=parser.parse_args()
    if args.seed is not None:worker(args);return
    args.output.mkdir(parents=True,exist_ok=False);snapshot=args.output/'source_snapshot';snapshot.mkdir();hashes={}
    for name in ['bl40_all_boxes.py','trp_spring_worker.py','instances/BL40.json','instances/BL40.bks.json']:
        data=(ROOT/name).read_bytes();(snapshot/Path(name).name).write_bytes(data);hashes[name]=hashlib.sha256(data).hexdigest()
    (args.output/'manifest.json').write_text(json.dumps({'seconds':args.seconds,'seeds':[1,2,3,4],'groups':GROUPS,'candidates_per_group_per_seed':5,'workers':4,'shared_gpu':True,'source_sha256':hashes,
        'phases':'first 20% pure settling; middle 60% repeated 0.75s compression/reversal/shake/release; final 20% pure settling',
        'force_energy':'Half sum of squared minimum translation depths over overlapping pairs, with degree-normalized forces and inertia; collision volume separately measured.',
        'all_boxes_included':True,'no_rotations':True,'no_selection_changes':True,'no_rollback':True,'freeze_success':True,'initialization':'Gaussian coordinate noise around verified tiling, clipped to walls; or uniform random feasible-with-walls positions. No attraction to certificate during search.'},indent=2))
    def launch(seed):
        with (args.output/f'seed{seed}.log').open('w') as f:
            r=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--seconds',str(args.seconds),'--seed',str(seed),'--output',str(args.output)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
        if r.returncode:raise RuntimeError(f'Seed {seed} failed; inspect log')
        print('Seed',seed,'complete',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(launch,[1,2,3,4]))
if __name__=='__main__':main()
