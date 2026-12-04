"""CPU initializer and shared fixed-point SA utilities."""
from functools import lru_cache
from itertools import combinations
import math,random
from critical_triple_sa import ranks_of,relation
from graph_encoding import encode_states
from native_graph import NativeGraph
FIELDS=('rng','score','best','steps','accepted','cycles','guided','transfers','errors','best_step')

@lru_cache(maxsize=1)
def acceptance_table():
    return tuple(min(2**32-1,int((2**32)*math.exp(-i/1024))) for i in range(65536))



def initial_population(instance, chains=512, seed=1):
    if instance['m']!=1 or instance.get('gamma',0)!=0 or instance.get('weight_capacity') is not None:
        raise ValueError('Single container, no routing or weight constraints required')
    ids=sorted(instance['items']);dims=[tuple(instance['items'][i]) for i in ids]
    profits=[instance['revenues'][i] for i in ids];cap=instance['vehicles'][1];n=len(ids)
    if not 1<=n<=128 or chains<1:raise ValueError('Prototype requires 1..128 boxes and positive chain count')
    if any(not math.isfinite(x) or x!=int(x) or x<0 for x in [*profits,*cap]) or min(cap)<=0:
        raise ValueError('Require nonnegative integer profits and positive integer container sizes')
    if max(cap)>=2**31:
        raise ValueError('Container sizes must fit int32')
    if sum(profits)>=2**31 or .05*sum(profits)*1024>=2**32:
        raise ValueError('Profit/temperature overflow')
    encode_states(dims,[[(i,j,0) for i,j in combinations(range(n),2)]])
    if 3*(n+1)*max(max(d) for d in dims)*4096>=2**31:
        raise ValueError('Dimensions exceed prototype fixed-point excess range')
    dims=[list(map(int,d)) for d in dims];profits=list(map(int,profits));cap=list(map(int,cap))
    states=[];positions=[];meta=[];seeds=[]
    for chain in range(chains):
        chain_seed=seed*1000003+chain
        rng=random.Random(chain_seed);seq=[]
        for _ in range(3):
            order=list(range(n));rng.shuffle(order);seq.append(order)
        rank=ranks_of(seq);edges=[relation(rank,i,j) for i,j in combinations(range(n),2)]
        graph=NativeGraph(n,dict(enumerate(dims)),edges)
        try:pos=[[int(v) for v in row] for row in graph.decode()]
        finally:graph.close()
        score=sum(profits[i] for i in range(n) if all(pos[i][a]+dims[i][a]<=cap[a] for a in range(3)))
        meta.append([rng.getrandbits(32) or 1,score,score,0,0,0,0,0,0,0])
        states.append(edges);positions.append(pos);seeds.append(chain_seed)
    matrices=encode_states(dims,states)
    return dict(n=n,chains=chains,seed=seed,chain_seeds=seeds,ids=ids,dims=dims,profits=profits,cap=cap,
                adj=matrices,pos=positions,best_adj=matrices,best_pos=positions,meta=meta)



def validate_schedule(temperatures):
    values=list(temperatures)
    if not values or any(not isinstance(t,int) or not 0<t<2**32 for t in values):
        raise ValueError("Schedule requires positive uint32 temperatures")
    return values



def annealing_schedule(total_profit,horizon):
    if horizon<1:raise ValueError("Positive annealing horizon required")
    temp0=max(1,round(.05*total_profit*1024))
    return [max(1,round(temp0*.002**(s/horizon))) for s in range(horizon+1)]



def summarize(meta):
    return dict(best=max(m[2] for m in meta),mean_best=sum(m[2] for m in meta)/len(meta),
                steps=sum(m[3] for m in meta),accepted=sum(m[4] for m in meta),cycles=sum(m[5] for m in meta),
                errors=sum(m[8] for m in meta))

