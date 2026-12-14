"""Equal wall-time population/cooperation comparison; no packing oracle."""
import argparse,concurrent.futures,hashlib,json,math,random,shutil,time
from pathlib import Path
from bl40_relations import data,evaluate,from_positions,audit,validate
from bl40_relations_block import propose
ROOT=Path(__file__).resolve().parent
MODES=('independent20','compact20','released20')

def distance(a,b): return sum(x!=y for x,y in zip(a,b))/len(a)

def diversity(best):
    # Fixed deterministic sampled pairs; never consumes search RNG.
    n=len(best)
    return sum(distance(best[i][0],best[(i+max(1,n//3))%n][0]) for i in range(n))/n

def choose_elites(best):
    shortlist=sorted(range(len(best)),key=lambda i:best[i][1][0])[:16]
    selected=[shortlist.pop(0)]
    while shortlist and len(selected)<6:
        j=max(shortlist,key=lambda i:min(distance(best[i][0],best[k][0]) for k in selected))
        selected.append(j);shortlist.remove(j)
    return selected

def transfer(r,ev,donor,pairs,d,c,rng,targeted=False):
    dr,de=donor; dp=de[2]; n=len(d)
    groups=[]
    if targeted:
        # Endpoints of overfull longest chains identify recipient bottlenecks.
        edge=rng.choice(ev[4]) if ev[4] else rng.randrange(len(pairs))
        anchor=rng.choice(pairs[edge]); size=rng.randint(3,8)
        weights=[max(0,ev[3][a]/c[a]-1) for a in range(3)]
        critical={v for k in ev[4] for v in pairs[k]}
        proximity={}
        def pair_cost(i,j):
            key=(min(i,j),max(i,j))
            if key not in proximity:
                gap=sum((max(0,dp[j][a]-dp[i][a]-d[i][a],dp[i][a]-dp[j][a]-d[j][a])/c[a])**2 for a in range(3))
                centers=sum(((dp[j][a]+d[j][a]/2-dp[i][a]-d[i][a]/2)/c[a])**2 for a in range(3))
                proximity[key]=gap+.01*centers
            return proximity[key]
        for candidate in range(4):
            near=[anchor]
            while len(near)<size:
                ranked=[]
                for j in range(n):
                    if j in near: continue
                    # Surface gap handles long thin boxes better than center distance.
                    cost=min(pair_cost(i,j) for i in near)-.002*(j in critical)
                    ranked.append((cost,j))
                ranked.sort();near.append(rng.choice(ranked[:min(3,len(ranked))])[1])
            lo=[min(dp[j][a] for j in near) for a in range(3)]
            span=[max(dp[j][a]+d[j][a] for j in near)-lo[a] for a in range(3)]
            if not all(span[a]<=c[a] for a in range(3)): continue
            recipient_span=[max(ev[2][j][a]+d[j][a] for j in near)-min(ev[2][j][a] for j in near) for a in range(3)]
            gain=sum(weights[a]*(recipient_span[a]-span[a])/c[a] for a in range(3))/max(sum(weights),1e-12)
            fill=sum(math.prod(d[j]) for j in near)/math.prod(span)
            # Recipient-directed span reduction dominates, compactness breaks near ties.
            groups.append((gain+.02*fill,near,lo,span))
    else:
        size=rng.randint(3,8)
        for _ in range(4):
            anchor=rng.randrange(n)
            near=sorted(range(n),key=lambda j:sum(((dp[j][a]+d[j][a]/2-dp[anchor][a]-d[anchor][a]/2)/c[a])**2 for a in range(3)))[:size]
            lo=[min(dp[j][a] for j in near) for a in range(3)]
            span=[max(dp[j][a]+d[j][a] for j in near)-lo[a] for a in range(3)]
            fill=sum(math.prod(d[j]) for j in near)/math.prod(span)
            if all(span[a]<=c[a] for a in range(3)): groups.append((fill,near,lo,span))
    if not groups: return r.copy(),[]
    _,group,lo,span=max(groups,key=lambda x:x[0]); selected=set(group)
    # Preserve donor internal layout up to a translation before rebuilding relations.
    if rng.random()<.5:
        offset=[rng.uniform(0,c[a]-span[a]) for a in range(3)]
    else:
        edge=rng.choice(ev[4]) if ev[4] else rng.randrange(len(pairs))
        anchor=rng.choice(pairs[edge]); offset=[min(max(ev[2][anchor][a],0),c[a]-span[a]) for a in range(3)]
    p=[row.copy() for row in ev[2]]
    for j in selected: p[j]=[dp[j][a]-lo[a]+offset[a] for a in range(3)]
    proposal=r.copy()
    cross=[]
    for k,(i,j) in enumerate(pairs):
        if i in selected and j in selected: proposal[k]=dr[k]
        elif (i in selected)!=(j in selected): cross.append(k)
    for k,value in zip(cross,from_positions(p,d,[pairs[k] for k in cross])): proposal[k]=value
    return proposal,group

def repair_transfer(proposal,trial,group,pairs,d,c,rng,temperature,deadline=float('inf')):
    """Change critical-path relations outside frozen donor internals; keep best."""
    g=set(group); frozen={k for k,(i,j) in enumerate(pairs) if i in g and j in g}
    state=proposal.copy();current=trial;best_r=proposal.copy();best=trial
    info=dict(evaluations=0,cycles=0,accepted=0,improved=0,outside_changed=0,boundary_changed=0)
    for _ in range(32):
        if time.perf_counter()>=deadline or best[1]==0:break
        eligible=[k for k in current[4] if k not in frozen]
        if not eligible:break
        outside=[k for k in eligible if pairs[k][0] not in g and pairs[k][1] not in g]
        edge=rng.choice(outside if outside and rng.random()<.7 else eligible)
        previous=state[edge];state[edge]=(previous+rng.randrange(1,6))%6
        value=evaluate(state,pairs,d,c);info['evaluations']+=1
        if value is None:
            state[edge]=previous;info['cycles']+=1;continue
        delta=value[0]-current[0]
        if delta<=0 or rng.random()<math.exp(-delta/max(temperature,.002)):
            current=value;info['accepted']+=1
            if value[0]<best[0]:best=value;best_r=state.copy()
        else:state[edge]=previous
    info['improved']=int(best[0]<trial[0])
    info['outside_changed']=sum(best_r[k]!=proposal[k] for k,(i,j) in enumerate(pairs) if i not in g and j not in g)
    info['boundary_changed']=sum(best_r[k]!=proposal[k] for k,(i,j) in enumerate(pairs) if (i in g)!=(j in g))
    assert all(best_r[k]==proposal[k] for k in frozen)
    return best_r,best,info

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
    stats={name:dict(proposals=0,accepted=0,cycles=0,improvements=0,changed_relations=0,empty_groups=0,unchanged=0,selected_boxes=0) for name in ('single','box','group','transfer')}
    repair_stats=dict(calls=0,evaluations=0,cycles=0,accepted=0,improved=0,outside_changed=0,boundary_changed=0)
    elites=[]; elite_time=-10
    start=time.perf_counter(); cpu_start=time.process_time(); last=-10; hits=[None]*population
    while time.perf_counter()-start<seconds and not all(t is not None for t in hits):
        elapsed=time.perf_counter()-start
        if mode!='independent20' and elapsed-elite_time>=5:
            elites=choose_elites(best); elite_time=elapsed
        for chain in range(population):
            if hits[chain] is not None: continue
            elapsed=time.perf_counter()-start
            if elapsed>=seconds: break
            r,ev=states[chain]
            if mode!='independent20' and chain<16 and elites and rng.random()<.1:
                donors=[j for j in elites if j!=chain]
                if donors:
                    donor=rng.choice(donors)
                    proposal,selected=transfer(r,ev,best[donor],pairs,d,c,rng,targeted=False)
                    stats['transfer']['empty_groups']+=not bool(selected)
                    stats['transfer']['selected_boxes']+=len(selected)
                    kind='transfer'; changed=sum(a!=b for a,b in zip(r,proposal))
                else: proposal,kind,changed=propose(r,ev,pairs,d,c,rng)
            else: proposal,kind,changed=propose(r,ev,pairs,d,c,rng)
            trial=evaluate(proposal,pairs,d,c); iterations+=1
            temperature=.025*(.0002/.025)**(elapsed/seconds)
            if mode=='released20' and kind=='transfer' and selected and trial is not None:
                proposal,trial,details=repair_transfer(proposal,trial,selected,pairs,d,c,rng,temperature,start+seconds)
                repair_stats['calls']+=1
                for key,value in details.items():repair_stats[key]+=value
                changed=sum(a!=b for a,b in zip(r,proposal))
            stats[kind]['unchanged']+=changed==0
            stats[kind]['proposals']+=1; stats[kind]['changed_relations']+=changed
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
    result={'repair_stats':repair_stats,'mode':mode,'population':population,'cpu_seconds':time.process_time()-cpu_start,'move_stats':stats,'seed':seed,'seconds':time.perf_counter()-start,'iterations':iterations,'accepted':accepted,'cycle_rejections':cycles,'initial_extents':initial,'hits':hits,'history':history,'ids':ids,'best':[{'relations':r,'positions':ev[2],'extents':ev[3],'overflow':ev[1]} for r,ev in best]}
    Path(out,f'seed{seed}.json').write_text(json.dumps(result))
    print(f'{mode} seed {seed}: {iterations} proposals, {sum(t is not None for t in hits)}/{population} feasible, best overflow {min(x[1][1] for x in best):.6g}',flush=True)
    return seed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=300);ap.add_argument('--output',required=True);args=ap.parse_args()
    checks=validate();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    for name in ['bl40_release20.py','bl40_relations.py','bl40_relations_block.py']:
        shutil.copy2(ROOT/name,out/name)
    (out/'manifest.json').write_text(json.dumps({'seconds':args.seconds,'seeds':[1,2,3,4],'modes':MODES,'workers':4,'checks':checks,'initialization':'same RNG seed; all 20 starts identical across all arms; search RNG separately seeded','source_hashes':{name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['bl40_release20.py','bl40_relations.py','bl40_relations_block.py']}},indent=2))
    # Rotate mode order across seeds to reduce systematic time-of-run bias.
    jobs=[(MODES[(seed-1+k)%3],seed,args.seconds,str(out)) for k in range(3) for seed in range(1,5)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(worker,jobs))
if __name__=='__main__':main()
