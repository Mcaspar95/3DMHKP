"""Bounded exact two-type feasibility probes; UNKNOWN is never cached/cut."""
from collections import defaultdict,OrderedDict
from itertools import combinations
import math,time
_CACHE=OrderedDict()


def probe_kernels(payload,selected,time_limit=4,seed=0):
    from packing_placement_oracle import packing_oracle
    from packing_geometry import validate_packing
    start=time.perf_counter();deadline=start+time_limit;groups=defaultdict(list)
    for i in selected:
        d=payload['items'][i][0];groups[tuple(sorted(d)) if payload['allow_rotations'] else tuple(d)].append(i)
    meta=dict(kernel_calls=0,kernel_cache_hits=0,kernel_checks=[])
    if len(groups)>8 or len(selected)>20 or time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[],**meta)
    pairs=[(a,b) for a,b in combinations(groups,2) if min(len(groups[a]),len(groups[b]))>=3]
    pairs.sort(key=lambda pair:-sum(len(groups[g])*math.prod(g) for g in pair))
    best=[];best_profit=0
    for a,b in pairs:
        if time.perf_counter()>=deadline:break
        ids=sorted(groups[a]+groups[b]);key=(tuple(payload['container']),bool(payload['allow_rotations']),tuple(sorted(((a,len(groups[a])),(b,len(groups[b]))))))
        cached=_CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key);meta['kernel_cache_hits']+=1
            status,template=cached
            if status=='INFEASIBLE':
                return dict(status=status,packing=None,core=ids,proof='cached exact physical-type kernel',**meta)
            count=defaultdict(int);pack=[]
            for shape,pos,d in template:
                i=groups[shape][count[shape]];count[shape]+=1
                pack.append(dict(item=i,position=list(pos),dimensions=list(d)))
            result=dict(status='FEASIBLE',packing=pack,core=[])
        else:
            result=packing_oracle(payload,ids,min(2,deadline-time.perf_counter()),seed)
            meta['kernel_calls']+=1
            meta['kernel_checks'].append(dict(items=ids,**{k:v for k,v in result.items() if k not in ('packing','core')}))
            if result['status']=='INFEASIBLE':
                _CACHE[key]=('INFEASIBLE',None)
            elif result['status']=='FEASIBLE':
                template=[]
                for p in result['packing']:
                    d=payload['items'][p['item']][0];shape=tuple(sorted(d)) if payload['allow_rotations'] else tuple(d)
                    template.append((shape,tuple(p['position']),tuple(p['dimensions'])))
                _CACHE[key]=('FEASIBLE',template)
            while len(_CACHE)>128:_CACHE.popitem(last=False)
        if result['status']=='INFEASIBLE':
            return dict(status='INFEASIBLE',packing=None,core=ids,proof='CP-SAT exact two-type packing kernel',**meta)
        if result['status']=='FEASIBLE':
            profit=validate_packing(payload,result['packing'])
            if {p['item'] for p in result['packing']}!=set(ids):raise RuntimeError('Invalid cached kernel packing')
            if profit>best_profit:best=result['packing'];best_profit=profit
    return dict(status='UNKNOWN',packing=None,core=[],incumbent=best,**meta)
