"""Gradients guide coordinate proposals; discrete objective/acceptance unchanged."""
import argparse,concurrent.futures,hashlib,json,math,random,shutil,time
from pathlib import Path
import numpy as np
from bl40_relations import data,evaluate,from_positions,audit,validate
from bl40_relations_block import propose
ROOT=Path(__file__).resolve().parent
MODES=('random20','guided20')

def diversity(best):
    n=len(best)
    return sum(sum(x!=y for x,y in zip(best[i][0],best[(i+max(1,n//3))%n][0]))/len(best[i][0]) for i in range(n))/n

def pair_terms(delta,dimsum,tau=.02):
    smoothabs=np.sqrt(delta*delta+1e-12)
    depth=dimsum/2-smoothabs
    z=-depth/tau;m=z.max(axis=-1,keepdims=True)
    exponent=np.exp(z-m);weights=exponent/exponent.sum(axis=-1,keepdims=True)
    softmin=-tau*(np.log(exponent.sum(axis=-1))+m[...,0])
    penetration=tau*np.logaddexp(0,softmin/tau)
    sigmoid=np.exp(-np.logaddexp(0,-softmin/tau))
    derivative=-2*penetration[...,None]*sigmoid[...,None]*weights*delta/smoothabs
    return penetration*penetration,derivative

def field(x,d):
    center=x+d/2;delta=center[:,None,:]-center[None,:,:]
    energy,derivative=pair_terms(delta,d[:,None,:]+d[None,:,:])
    idx=np.arange(len(x));energy[idx,idx]=0;derivative[idx,idx]=0
    low=np.minimum(x,0);high=np.maximum(x+d-1,0)
    return .5*energy.sum()+np.sum(low*low+high*high),derivative.sum(axis=1)+2*(low+high)

def local_energies(targets,i,x,d):
    other=np.arange(len(x))!=i
    delta=targets[:,None,:]+d[i]/2-(x[other]+d[other]/2)[None,:,:]
    energy,_=pair_terms(delta,d[i]+d[other])
    return energy.sum(axis=1)+np.sum(np.minimum(targets,0)**2+np.maximum(targets+d[i]-1,0)**2,axis=1)

def guided_proposal(r,ev,pairs,d,c,rng):
    container=np.array(c,dtype=float);dims=np.array(d,dtype=float)/container;x=np.array(ev[2],dtype=float)/container
    _,gradient=field(x,dims);norm=np.linalg.norm(gradient,axis=1)
    if norm.sum()<1e-14:return r.copy(),0
    i=rng.choices(range(len(d)),weights=norm.tolist(),k=1)[0]
    direction=-gradient[i]/norm[i]
    steps=[.01,.03,.1,.3]
    # Along this direction, include the nearest box-face contact events.
    contacts=[]
    for a in range(3):
        if abs(direction[a])<1e-12:continue
        for j in range(len(d)):
            if j==i:continue
            for target in (x[j,a]+dims[j,a],x[j,a]-dims[i,a]):
                step=(target-x[i,a])/direction[a]
                if 1e-8<step<=1:contacts.append(float(step))
        for target in (0,1-dims[i,a]):
            step=(target-x[i,a])/direction[a]
            if 1e-8<step<=1:contacts.append(float(step))
    steps+=sorted(set(contacts))[:4]
    targets=np.array([x[i]]+[np.clip(x[i]+step*direction,0,1-dims[i]) for step in steps])
    scores=local_energies(targets,i,x,dims);choice=int(np.argmin(scores))
    if choice==0:return r.copy(),0
    p=[row.copy() for row in ev[2]];p[i]=(targets[choice]*container).tolist()
    affected=[k for k,(u,v) in enumerate(pairs) if i in (u,v)];proposal=r.copy()
    for k,value in zip(affected,from_positions(p,d,[pairs[k] for k in affected])):proposal[k]=value
    return proposal,sum(a!=b for a,b in zip(r,proposal))

def worker(job):
    mode,seed,seconds,out=job
    population=20
    out=Path(out)/mode; out.mkdir(exist_ok=True)
    ids,d,c=data(); pairs=[(i,j) for i in range(len(d)) for j in range(i+1,len(d))]
    rng=random.Random(seed); states=[]; best=[]
    for _ in range(population):
        p=[[rng.random()*(c[a]-di[a]) for a in range(3)] for di in d]
        r=from_positions(p,d,pairs); ev=evaluate(r,pairs,d,c); assert ev
        states.append([r,ev]); best.append([r.copy(),ev])
    rng=random.Random(seed+10000)
    initial=[x[1][3] for x in states]; history=[]; iterations=accepted=cycles=0
    stats={name:dict(proposals=0,accepted=0,cycles=0,improvements=0,changed_relations=0,empty_groups=0,unchanged=0,selected_boxes=0) for name in ('single','box','group','gradient')}
    elites=[]; elite_time=-10
    start=time.perf_counter(); cpu_start=time.process_time(); last=-10; hits=[None]*population
    while time.perf_counter()-start<seconds and not all(t is not None for t in hits):
        elapsed=time.perf_counter()-start
        for chain in range(population):
            if hits[chain] is not None: continue
            elapsed=time.perf_counter()-start
            if elapsed>=seconds: break
            r,ev=states[chain]
            proposal,kind,changed=propose(r,ev,pairs,d,c,rng)
            if mode=='guided20' and kind=='box' and rng.random()<.5:
                proposal,changed=guided_proposal(r,ev,pairs,d,c,rng)
                kind='gradient'
            stats[kind]['unchanged']+=changed==0
            stats[kind]['proposals']+=1; stats[kind]['changed_relations']+=changed
            trial=evaluate(proposal,pairs,d,c); iterations+=1
            temperature=.025*(.0002/.025)**(elapsed/seconds)
            if trial is None:
                cycles+=1; stats[kind]['cycles']+=1; continue
            delta=trial[0]-ev[0]
            if delta<=0 or rng.random()<math.exp(-delta/temperature):
                states[chain]=[proposal,trial]; accepted+=1; stats[kind]['accepted']+=1
                if trial[0]<best[chain][1][0]:
                    best[chain]=[proposal.copy(),trial]; stats[kind]['improvements']+=1
                if trial[1]==0:
                    assert audit(trial[2],d,c); hits[chain]=elapsed
        elapsed=time.perf_counter()-start
        if elapsed-last>=5:
            history.append({'seconds':elapsed,'best_overflow':[x[1][1] for x in best],'current_overflow':[x[1][1] for x in states],'diversity':diversity(best)}); last=elapsed
            Path(out,f'seed{seed}.progress.json').write_text(json.dumps({'seconds':elapsed,'best':min(x[1][1] for x in best),'iterations':iterations,'feasible':sum(t is not None for t in hits)}))
    history.append({'seconds':time.perf_counter()-start,'best_overflow':[x[1][1] for x in best],'current_overflow':[x[1][1] for x in states],'diversity':diversity(best)})
    result={'mode':mode,'population':population,'cpu_seconds':time.process_time()-cpu_start,'move_stats':stats,'seed':seed,'seconds':time.perf_counter()-start,'iterations':iterations,'accepted':accepted,'cycle_rejections':cycles,'initial_extents':initial,'hits':hits,'history':history,'ids':ids,'best':[{'relations':r,'positions':ev[2],'extents':ev[3],'overflow':ev[1]} for r,ev in best]}
    Path(out,f'seed{seed}.json').write_text(json.dumps(result))
    print(f'{mode} seed {seed}: {iterations} proposals, {sum(t is not None for t in hits)}/{population} feasible, best overflow {min(x[1][1] for x in best):.6g}',flush=True)
    return seed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=300);ap.add_argument('--output',required=True);args=ap.parse_args()
    checks=validate();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    for name in ['bl40_gradient_moves.py','bl40_relations.py','bl40_relations_block.py']:
        shutil.copy2(ROOT/name,out/name)
    (out/'manifest.json').write_text(json.dumps({'seconds':args.seconds,'seeds':[1,2,3,4],'modes':MODES,'workers':4,'checks':checks,'initialization':'same RNG seed; all 20 starts identical across all arms; search RNG separately seeded','source_hashes':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['bl40_gradient_moves.py','bl40_relations.py','bl40_relations_block.py']}},indent=2))
    # Rotate mode order across seeds to reduce systematic time-of-run bias.
    jobs=[(MODES[(seed-1+k)%2],seed,args.seconds,str(out)) for k in range(2) for seed in range(1,5)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(worker,jobs))
if __name__=='__main__':main()
