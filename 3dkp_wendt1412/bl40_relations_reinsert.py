"""Best-of-eight one-box reinsertion after compacting the other 39 boxes."""
import argparse, concurrent.futures, hashlib, json, math, random, shutil, time
from pathlib import Path
from bl40_relations import data,evaluate,from_positions,audit,validate
ROOT=Path(__file__).resolve().parent

def reinsert(r,ev,pairs,d,c,rng):
    k=rng.choice(ev[4]) if ev[4] and rng.random()<.85 else rng.randrange(len(pairs))
    if rng.random()<.25:
        proposal=r.copy(); proposal[k]=(r[k]+rng.randrange(1,6))%6
        return proposal,evaluate(proposal,pairs,d,c),'single',1,1
    i=rng.choice(pairs[k]); remaining=[j for j in range(len(d)) if j!=i]
    mapping={j:k for k,j in enumerate(remaining)}
    keep=[k for k,(u,v) in enumerate(pairs) if i not in (u,v)]
    reduced=evaluate([r[k] for k in keep],[(mapping[pairs[k][0]],mapping[pairs[k][1]]) for k in keep],[d[j] for j in remaining],c)
    assert reduced is not None
    p=[row.copy() for row in ev[2]]
    for j,pos in zip(remaining,reduced[2]): p[j]=pos.copy()
    incident=[k for k,(u,v) in enumerate(pairs) if i in (u,v)]
    anchors=[]
    for axis in range(3):
        coordinates={0,c[axis]-d[i][axis]}
        for j in remaining:
            for v in (p[j][axis],p[j][axis]+d[j][axis],p[j][axis]-d[i][axis],p[j][axis]+d[j][axis]-d[i][axis]):
                if 0<=v<=c[axis]-d[i][axis]: coordinates.add(v)
        anchors.append(sorted(coordinates))
    targets=[[min(max(ev[2][i][a],0),c[a]-d[i][a]) for a in range(3)],
             [rng.uniform(0,c[a]-d[i][a]) for a in range(3)]]
    targets += [[rng.choice(anchors[a]) for a in range(3)] for _ in range(6)]
    winner=None
    for target in targets:
        p[i]=target
        proposal=r.copy()
        for edge,value in zip(incident,from_positions(p,d,[pairs[k] for k in incident])): proposal[edge]=value
        trial=evaluate(proposal,pairs,d,c)
        # Compact remaining relations are consistent with their coordinates;
        # incident directions follow the same center ordering, so no cycles.
        assert trial is not None
        if winner is None or trial[0]<winner[1][0]: winner=(proposal,trial)
    proposal,trial=winner
    return proposal,trial,'reinsert',sum(x!=y for x,y in zip(r,proposal)),9

def worker(seed,seconds,out):
    ids,d,c=data(); pairs=[(i,j) for i in range(len(d)) for j in range(i+1,len(d))]
    rng=random.Random(seed); states=[]; best=[]
    for _ in range(20):
        p=[[rng.random()*(c[a]-di[a]) for a in range(3)] for di in d]
        r=from_positions(p,d,pairs); ev=evaluate(r,pairs,d,c); assert ev
        states.append([r,ev]); best.append([r.copy(),ev])
    initial=[x[1][3] for x in states]; history=[]; iterations=accepted=cycles=0
    stats={name:dict(proposals=0,accepted=0,cycles=0,improvements=0,changed_relations=0,evaluations=0) for name in ('single','reinsert')}
    start=time.perf_counter(); last=-10; hits=[None]*20
    while time.perf_counter()-start<seconds and not all(t is not None for t in hits):
        for chain in range(20):
            if hits[chain] is not None: continue
            elapsed=time.perf_counter()-start
            if elapsed>=seconds: break
            r,ev=states[chain]
            proposal,trial,kind,changed,evaluations=reinsert(r,ev,pairs,d,c,rng)
            stats[kind]['proposals']+=1; stats[kind]['changed_relations']+=changed
            iterations+=1; stats[kind]['evaluations']+=evaluations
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
            history.append({'seconds':elapsed,'best_overflow':[x[1][1] for x in best],'current_overflow':[x[1][1] for x in states]}); last=elapsed
            Path(out,f'seed{seed}.progress.json').write_text(json.dumps({'seconds':elapsed,'best':min(x[1][1] for x in best),'iterations':iterations,'feasible':sum(t is not None for t in hits)}))
    history.append({'seconds':time.perf_counter()-start,'best_overflow':[x[1][1] for x in best],'current_overflow':[x[1][1] for x in states]})
    result={'move_stats':stats,'seed':seed,'seconds':time.perf_counter()-start,'iterations':iterations,'accepted':accepted,'cycle_rejections':cycles,'initial_extents':initial,'hits':hits,'history':history,'ids':ids,'best':[{'relations':r,'positions':ev[2],'extents':ev[3],'overflow':ev[1]} for r,ev in best]}
    Path(out,f'seed{seed}.json').write_text(json.dumps(result))
    print(f'Seed {seed}: {iterations} proposals, {sum(t is not None for t in hits)}/20 feasible, best overflow {min(x[1][1] for x in best):.6g}',flush=True)
    return seed

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seconds',type=float,default=600); ap.add_argument('--output',required=True); args=ap.parse_args()
    checks=validate(); out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'source_snapshot.py')
    shutil.copy2(ROOT/'bl40_relations.py',out/'baseline_source.py')
    (out/'manifest.json').write_text(json.dumps({'method':'25% single; 75% best-of-eight one-box reinsertion after compacting remainder; temperature stretched to full budget','seconds':args.seconds,'seeds':[1,2,3,4],'candidates':20,'checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'initialization':'uniform random coordinates; certificate used only in validation'},indent=2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker,[1,2,3,4],[args.seconds]*4,[str(out)]*4))
if __name__=='__main__': main()
