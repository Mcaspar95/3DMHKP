"""All-box fixed-orientation separation-relation SA; no packing oracle."""
import argparse, concurrent.futures, hashlib, json, math, random, shutil, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def data():
    s = json.loads((ROOT/'instances/BL40.json').read_text())
    ids = sorted(map(int, s['items']))
    return ids, [s['items'][str(i)] for i in ids], s['containers']['1']

def evaluate(rel, pairs, dims, container):
    n = len(dims)
    adj = [[[] for _ in range(n)] for _ in range(3)]
    degree = [[0]*n for _ in range(3)]
    for k, ((i,j), r) in enumerate(zip(pairs, rel)):
        a = r//2
        u,v = (i,j) if r%2 == 0 else (j,i)
        adj[a][u].append((v,k)); degree[a][v] += 1
    positions = [[0]*3 for _ in range(n)]; extents=[]; critical=[]
    for a in range(3):
        queue = [i for i in range(n) if degree[a][i] == 0]
        pred = [None]*n
        for u in queue:
            end = positions[u][a]+dims[u][a]
            for v,k in adj[a][u]:
                if end > positions[v][a]:
                    positions[v][a]=end; pred[v]=(u,k)
                degree[a][v]-=1
                if degree[a][v]==0: queue.append(v)
        if len(queue)!=n: return None
        endbox=max(range(n),key=lambda i:positions[i][a]+dims[i][a])
        extent=positions[endbox][a]+dims[endbox][a]; extents.append(extent)
        if extent>container[a]:
            while pred[endbox] is not None:
                endbox,k=pred[endbox]; critical.append(k)
    overflow=sum((max(0,e/c-1))**2 for e,c in zip(extents,container))
    score=overflow+1e-5*sum(e/c for e,c in zip(extents,container))
    return score, overflow, positions, extents, critical

def from_positions(p,d,pairs):
    rel=[]
    for i,j in pairs:
        # Largest normalized signed separation margin; directions follow centers,
        # guaranteeing acyclic graphs even when boxes initially overlap.
        choices=[]
        for a in range(3):
            forward=(p[i][a]+d[i][a]/2,i)<(p[j][a]+d[j][a]/2,j)
            u,v=(i,j) if forward else (j,i)
            choices.append(((p[v][a]-p[u][a]-d[u][a])/min(d[i][a],d[j][a]),2*a+(0 if forward else 1)))
        rel.append(max(choices)[1])
    return rel

def audit(p,d,c):
    return (all(0<=p[i][a] and p[i][a]+d[i][a]<=c[a] for i in range(len(d)) for a in range(3))
        and all(any(p[i][a]+d[i][a]<=p[j][a] or p[j][a]+d[j][a]<=p[i][a] for a in range(3)) for i in range(len(d)) for j in range(i)))

def validate():
    ids,d,c=data(); pairs=[(i,j) for i in range(len(d)) for j in range(i+1,len(d))]
    b=json.loads((ROOT/'instances/BL40.bks.json').read_text())['solution']['packing']['1']
    byid={x['customer']:x for x in b}; p=[byid[i]['position'] for i in ids]
    ev=evaluate(from_positions(p,d,pairs),pairs,d,c)
    assert ev and ev[1]==0 and audit(ev[2],d,c)
    assert evaluate([0,1,0],[(0,1),(0,2),(1,2)],[[1]*3]*3,[3]*3) is None
    ev=evaluate([0],[(0,1)],[[2]*3]*2,[3]*3)
    assert ev[3]==[4,2,2] and ev[1]>0
    return {'certificate_reconstruction':True,'cycle_rejection':True,'overfull_chain_detection':True}

def worker(seed,seconds,out):
    ids,d,c=data(); pairs=[(i,j) for i in range(len(d)) for j in range(i+1,len(d))]
    rng=random.Random(seed); states=[]; best=[]
    for _ in range(20):
        p=[[rng.random()*(c[a]-di[a]) for a in range(3)] for di in d]
        r=from_positions(p,d,pairs); ev=evaluate(r,pairs,d,c); assert ev
        states.append([r,ev]); best.append([r.copy(),ev])
    initial=[x[1][3] for x in states]; history=[]; iterations=accepted=cycles=0
    start=time.perf_counter(); last=-10; hits=[None]*20
    while time.perf_counter()-start<seconds and not all(t is not None for t in hits):
        for chain in range(20):
            if hits[chain] is not None: continue
            elapsed=time.perf_counter()-start
            if elapsed>=seconds: break
            r,ev=states[chain]
            # Target an edge on an overfull longest chain, with 15% global moves.
            k=rng.choice(ev[4]) if ev[4] and rng.random()<.85 else rng.randrange(len(pairs))
            old=r[k]; r[k]=(old+rng.randrange(1,6))%6
            trial=evaluate(r,pairs,d,c); iterations+=1
            temperature=.025*(.0002/.025)**(elapsed/seconds)
            if trial is None: cycles+=1; r[k]=old; continue
            delta=trial[0]-ev[0]
            if delta<=0 or rng.random()<math.exp(-delta/temperature):
                states[chain][1]=trial; accepted+=1
                if trial[0]<best[chain][1][0]: best[chain]=[r.copy(),trial]
                if trial[1]==0:
                    assert audit(trial[2],d,c); hits[chain]=elapsed
            else: r[k]=old
        elapsed=time.perf_counter()-start
        if elapsed-last>=5:
            history.append({'seconds':elapsed,'best_overflow':[x[1][1] for x in best],'current_overflow':[x[1][1] for x in states]}); last=elapsed
    history.append({'seconds':time.perf_counter()-start,'best_overflow':[x[1][1] for x in best],'current_overflow':[x[1][1] for x in states]})
    result={'seed':seed,'seconds':time.perf_counter()-start,'iterations':iterations,'accepted':accepted,'cycle_rejections':cycles,'initial_extents':initial,'hits':hits,'history':history,'ids':ids,'best':[{'relations':r,'positions':ev[2],'extents':ev[3],'overflow':ev[1]} for r,ev in best]}
    Path(out,f'seed{seed}.json').write_text(json.dumps(result))
    print(f'Seed {seed}: {iterations} proposals, {sum(t is not None for t in hits)}/20 feasible, best overflow {min(x[1][1] for x in best):.6g}',flush=True)
    return seed

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seconds',type=float,default=300); ap.add_argument('--output',required=True); args=ap.parse_args()
    checks=validate(); out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'source_snapshot.py')
    (out/'manifest.json').write_text(json.dumps({'seconds':args.seconds,'seeds':[1,2,3,4],'candidates':20,'checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'initialization':'uniform random coordinates; certificate used only in validation'},indent=2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker,[1,2,3,4],[args.seconds]*4,[str(out)]*4))
if __name__=='__main__': main()
