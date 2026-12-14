"""Complete type-aggregated MIM placements with exact lazy occupancy cuts.

Every shape has all MIM placements. CP-SAT infeasibility of any occupancy
relaxation is a proof; a feasible CP assignment is only a candidate until all
selected boxes pass integer overlap checks. Resource guards return UNKNOWN.
"""
from collections import defaultdict
from itertools import product,combinations
from bisect import bisect_left,bisect_right
import math,time
import numpy as np


def placement_domains(payload,ids,deadline,limit=30000):
    from packing_geometry import orientations
    from packing_cp_oracle import normal_values,_contract_container
    C=tuple(payload['container']);items=payload['items'];rotate=payload['allow_rotations']
    choices={i:orientations(items[i][0],C,rotate) for i in ids}
    if any(not x for x in choices.values()):return None,dict(reason='individual fit')
    if max(C)>20000:return None,dict(reason='coordinate capacity guard')
    C=_contract_container(choices,C);groups=defaultdict(list)
    for i in ids:groups[tuple(sorted(items[i][0])) if rotate else tuple(items[i][0])].append(i)
    normal={}
    for shape,members in groups.items():
        normal[shape]=[normal_values(choices,members[0],k,C[k]) for k in range(3)]
        if time.perf_counter()>=deadline:return None,dict(reason='domain time limit')
    thresholds=[]
    for k,c in enumerate(C):
        def score(t):
            return sum(bisect_left(normal[g][k],min(t,c-d[k]+1))+bisect_right(normal[g][k],c-d[k]-t) for g,m in groups.items() for d in choices[m[0]])
        best=None
        for t in range(c+1):
            key=(score(t),abs(2*t-c),t)
            if best is None or key<best:best=key
            if t%128==0 and time.perf_counter()>=deadline:return None,dict(reason='domain time limit')
        thresholds.append(best[2])
        if time.perf_counter()>=deadline:return None,dict(reason='domain time limit')
    domains=[];total=0
    for shape,members in groups.items():
        for d in choices[members[0]]:
            axes=[]
            for k,c in enumerate(C):
                t=thresholds[k];N=normal[shape][k]
                axes.append(sorted({v for v in N if v<t and v+d[k]<=c}|{c-d[k]-v for v in N if c-d[k]-v>=t}))
            total+=math.prod(map(len,axes))
            if total>limit:return None,dict(reason='complete placement count exceeds guard',placement_count_lower_bound=total,limit=limit,thresholds=thresholds,effective_container=C)
            domains.append((shape,tuple(d),axes))
    return (groups,domains,C),dict(placement_count=total,thresholds=thresholds,effective_container=C,complete_domains=True)


def maximal_occupancy_rows(rows,deadline):
    """Remove a clique row only if an already retained exact superset exists."""
    ordered=sorted(rows,key=lambda x:(-len(x),x));kept=[];masks=[];index=defaultdict(list)
    for number,row in enumerate(ordered):
        if number%64==0 and time.perf_counter()>=deadline:
            return kept+ordered[number:]
        mask=0
        for j in row:mask|=1<<j
        pivot=min(row,key=lambda j:len(index[j]))
        if any((masks[k]&mask)==mask for k in index[pivot]):continue
        k=len(kept);kept.append(row);masks.append(mask)
        for j in row:index[j].append(k)
    return kept


def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None,placement_limit=30000):
    from ortools.sat.python import cp_model as cp
    from packing_geometry import validate_packing
    start=time.perf_counter();deadline=start+time_limit;ids=sorted(set(map(int,selected)))
    if not ids:return dict(status='FEASIBLE',packing=[],core=[])
    if time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[],reason='time limit')
    from packing_geometry import orientations
    if sum(math.prod(payload['items'][i][0]) for i in ids)>math.prod(payload['container']):
        return dict(status='INFEASIBLE',packing=None,core=ids,proof='exact volume')
    for i in ids:
        if not orientations(payload['items'][i][0],payload['container'],payload['allow_rotations']):
            return dict(status='INFEASIBLE',packing=None,core=[i],proof='individual fit')
    info,meta=placement_domains(payload,ids,deadline,placement_limit)
    meta.update(method='complete MIM placements with lazy occupancy',occupancy_cuts=0,rounds=0,branches=0)
    if info is None:return dict(status='UNKNOWN',packing=None,core=[],**meta)
    groups,domains,C=info;model=cp.CpModel();vars=[];records=[];by_shape=defaultdict(list)
    for shape,d,axes in domains:
        for pos in product(*axes):
            v=model.new_bool_var(f'p{len(vars)}');by_shape[shape].append(v);vars.append(v);records.append((shape,pos,d))
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',packing=None,core=[],reason='construction time limit',**meta)
    present={i:model.new_bool_var(f'present{i}') for i in ids}
    for shape,members in groups.items():model.add(sum(by_shape[shape])==sum(present[i] for i in members))
    model.add_assumptions(list(present.values()))
    assumption_items={v.index:i for i,v in present.items()}
    lo=np.asarray([r[1] for r in records],dtype=np.int64);hi=lo+np.asarray([r[2] for r in records],dtype=np.int64)
    seen=set();collecting=True
    def cut(point):
        ix=np.flatnonzero(np.all((lo<=point)&(point<hi),axis=1));key=tuple(map(int,ix))
        if len(key)<2 or key in seen:return
        seen.add(key)
        if not collecting:model.add_at_most_one([vars[j] for j in key]);meta['occupancy_cuts']+=1
    grid=[sorted(set(map(int,lo[:,k]))) for k in range(3)]
    meta['complete_occupancy']=math.prod(map(len,grid))<=50000
    if not meta['complete_occupancy']:grid=[sorted({0,*[c*j//6 for j in range(1,6)]}) for c in C]
    for point in product(*grid):
        cut(np.array(point))
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',packing=None,core=[],reason='seed cut time limit',**meta)
    meta['occupancy_candidates']=len(seen)
    rows=maximal_occupancy_rows(seen,min(deadline,time.perf_counter()+3))
    for row in rows:model.add_at_most_one([vars[j] for j in row])
    meta['occupancy_cuts']=len(rows);collecting=False
    meta['setup_seconds']=time.perf_counter()-start
    while time.perf_counter()<deadline:
        solver=cp.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
        solver.parameters.max_time_in_seconds=max(.001,deadline-time.perf_counter())
        solver.parameters.linearization_level=2
        status=solver.solve(model);meta['rounds']+=1;meta['branches']+=solver.num_branches
        if status==cp.MODEL_INVALID:raise RuntimeError('Invalid placement model: '+solver.solution_info())
        if status==cp.INFEASIBLE:
            core=sorted(assumption_items[int(lit)] for lit in solver.sufficient_assumptions_for_infeasibility())
            if not core:raise RuntimeError('Empty geometric core')
            return dict(status='INFEASIBLE',packing=None,core=core,proof='CP-SAT MIM placement assumption core',**meta)
        if status not in (cp.OPTIMAL,cp.FEASIBLE):break
        chosen=[j for j,v in enumerate(vars) if solver.value(v)];points=set()
        for i,j in combinations(chosen,2):
            point=np.maximum(lo[i],lo[j])
            if np.all(point<np.minimum(hi[i],hi[j])):points.add(tuple(map(int,point)))
        if not points:
            used=defaultdict(int);packing=[]
            for j in chosen:
                shape,pos,d=records[j];i=groups[shape][used[shape]];used[shape]+=1
                packing.append(dict(item=i,position=list(pos),dimensions=list(d)))
            validate_packing(payload,packing)
            if {p['item'] for p in packing}!=set(ids):raise RuntimeError('Incomplete placement witness')
            return dict(status='FEASIBLE',packing=packing,core=[],**meta)
        old=meta['occupancy_cuts']
        for point in sorted(points):cut(np.array(point))
        if meta['occupancy_cuts']==old:raise RuntimeError('Invalid occupancy relaxation solution')
    return dict(status='UNKNOWN',packing=None,core=[],**meta)
