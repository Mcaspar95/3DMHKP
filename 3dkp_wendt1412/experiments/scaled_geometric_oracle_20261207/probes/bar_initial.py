"""Complete two-axis placement master plus exact one-axis scheduling.

Bar capacity is a necessary relaxation, never a feasibility witness. Only a
validated 3D layout returns FEASIBLE. A scheduling core excludes the corresponding
column multiplicities, not the physical selected items globally.
"""
from collections import defaultdict,Counter
from itertools import product,combinations
import math,time
import numpy as np


def _schedule(payload,expanded,vertical,C,deadline,seed):
    from ortools.sat.python import cp_model as cp
    from packing_geometry import validate_packing
    u,v=[k for k in range(3) if k!=vertical];m=cp.CpModel();p=[];intervals=[];present=[]
    for i,(_,item,pos,d) in enumerate(expanded):
        x=m.new_int_var(0,C[vertical]-d[vertical],f'z{i}');a=m.new_bool_var(f'a{i}')
        p.append(x);present.append(a);intervals.append(m.new_optional_fixed_size_interval_var(x,d[vertical],a,f'int{i}'))
    m.add_assumptions(present);mapping={a.index:i for i,a in enumerate(present)}
    for i,j in combinations(range(len(expanded)),2):
        _,_,a,da=expanded[i];_,_,b,db=expanded[j]
        if all(a[k]<b[k]+db[k] and b[k]<a[k]+da[k] for k in (u,v)):
            m.add_no_overlap([intervals[i],intervals[j]])
        if a==b and da==db:m.add(p[i]<=p[j]).only_enforce_if([present[i],present[j]])
    # Full rectangle cliques strengthen the pairwise scheduling constraints.
    points=product(sorted({x[2][u] for x in expanded}),sorted({x[2][v] for x in expanded}));seen=set()
    for x,y in points:
        row=tuple(i for i,(_,_,pos,d) in enumerate(expanded) if pos[u]<=x<pos[u]+d[u] and pos[v]<=y<pos[v]+d[v])
        if len(row)>2 and row not in seen:m.add_no_overlap([intervals[i] for i in row]);seen.add(row)
    m.add_cumulative(intervals,[d[u]*d[v] for _,_,_,d in expanded],C[u]*C[v])
    remaining=deadline-time.perf_counter()
    if remaining<=0:return dict(status='UNKNOWN',branches=0)
    s=cp.CpSolver();s.parameters.num_search_workers=1;s.parameters.random_seed=seed;s.parameters.max_time_in_seconds=remaining
    status=s.solve(m);meta=dict(branches=s.num_branches)
    if status==cp.MODEL_INVALID:raise RuntimeError('Invalid vertical model: '+s.solution_info())
    if status==cp.INFEASIBLE:
        core=[mapping[int(a)] for a in s.sufficient_assumptions_for_infeasibility()]
        if not core:raise RuntimeError('Empty scheduling core')
        return dict(status='INFEASIBLE',core=core,**meta)
    if status in (cp.OPTIMAL,cp.FEASIBLE):
        pack=[]
        for i,(_,item,pos,d) in enumerate(expanded):
            pos=list(pos);pos[vertical]=int(s.value(p[i]));pack.append(dict(item=item,position=pos,dimensions=list(d)))
        validate_packing(payload,pack)
        return dict(status='FEASIBLE',packing=pack,**meta)
    return dict(status='UNKNOWN',**meta)


def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None,column_limit=20000,scale_maps=False):
    from ortools.sat.python import cp_model as cp
    from packing_placement_oracle import placement_domains,maximal_occupancy_rows
    from packing_geometry import orientations
    started=time.perf_counter();deadline=started+time_limit;ids=sorted(set(map(int,selected)))
    if not ids:return dict(status='FEASIBLE',packing=[],core=[])
    if time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])
    for i in ids:
        if not orientations(payload['items'][i][0],payload['container'],payload['allow_rotations']):return dict(status='INFEASIBLE',packing=None,core=[i],proof='individual fit')
    if sum(math.prod(payload['items'][i][0]) for i in ids)>math.prod(payload['container']):return dict(status='INFEASIBLE',packing=None,core=ids,proof='exact volume')
    info,meta=placement_domains(payload,ids,deadline,limit=math.inf)
    if info is None:return dict(status='UNKNOWN',packing=None,core=[],**meta)
    groups,domains,C=info
    sizes=[sum(math.prod(len(axes[j]) for j in range(3) if j!=k) for sh,d,axes in domains) for k in range(3)]
    vertical=min(range(3),key=lambda k:(sizes[k],k));u,v=[k for k in range(3) if k!=vertical]
    meta.update(method='two-axis placements and exact vertical scheduling',column_counts=sizes,vertical_axis=vertical,bar_rounds=0,schedule_calls=0,schedule_cuts=0,branches=0)
    if sizes[vertical]>column_limit:return dict(status='UNKNOWN',packing=None,core=[],reason='bar column guard',**meta)
    m=cp.CpModel();variables=[];records=[];by_shape=defaultdict(list);heights=[]
    for shape,d,axes in domains:
        for x,y in product(axes[u],axes[v]):
            pos=[0,0,0];pos[u]=x;pos[v]=y
            q=m.new_int_var(0,min(len(groups[shape]),C[vertical]//d[vertical]),f'q{len(variables)}')
            variables.append(q);by_shape[shape].append(q);records.append((shape,tuple(pos),d));heights.append(d[vertical])
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',packing=None,core=[],reason='bar construction time limit',**meta)
    for shape,members in groups.items():m.add(sum(by_shape[shape])==len(members))
    lo=np.asarray([[p[u],p[v]] for _,p,d in records],dtype=np.int64);hi=lo+np.asarray([[d[u],d[v]] for _,p,d in records],dtype=np.int64)
    grid=[sorted(set(map(int,lo[:,j]))) for j in range(2)];rows=set();entries=0
    for point in product(*grid):
        row=tuple(map(int,np.flatnonzero(np.all((lo<=point)&(point<hi),axis=1))))
        if row not in rows:entries+=len(row);rows.add(row)
        if entries>8000000:return dict(status='UNKNOWN',packing=None,core=[],reason='bar nonzero guard',**meta)
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',packing=None,core=[],reason='bar row time limit',**meta)
    rows.discard(());meta['bar_rows_before']=len(rows)
    rows=maximal_occupancy_rows(rows,min(deadline,time.perf_counter()+2));meta['bar_rows']=len(rows)
    weights=[(heights,C[vertical])]
    if scale_maps:
        from native_packing_bounds import core
        lengths=sorted(set(heights));index={h:j for j,h in enumerate(lengths)}
        for w,b,*_ in core.axis(C[vertical],lengths,'rounding',True):weights.append(([int(w[index[h]]) for h in heights],int(b)))
    meta['vertical_scales']=len(weights)
    for row in rows:
        for w,b in weights:
            js=[j for j in row if w[j]]
            if js:m.add(cp.LinearExpr.weighted_sum([variables[j] for j in js],[w[j] for j in js])<=b)
        if time.perf_counter()>=deadline:return dict(status='UNKNOWN',packing=None,core=[],reason='bar inequality time limit',**meta)
    meta['setup_seconds']=time.perf_counter()-started
    while time.perf_counter()<deadline:
        s=cp.CpSolver();s.parameters.num_search_workers=1;s.parameters.random_seed=seed;s.parameters.linearization_level=2
        s.parameters.max_time_in_seconds=max(.001,deadline-time.perf_counter());status=s.solve(m)
        meta['bar_rounds']+=1;meta['branches']+=s.num_branches
        if status==cp.MODEL_INVALID:raise RuntimeError('Invalid bar model: '+s.solution_info())
        if status==cp.INFEASIBLE:return dict(status='INFEASIBLE',packing=None,core=ids,proof='CP-SAT complete bar master with exact scheduling cuts',**meta)
        if status not in (cp.OPTIMAL,cp.FEASIBLE):break
        used=defaultdict(int);expanded=[]
        for j,q in enumerate(variables):
            shape,pos,d=records[j]
            for _ in range(int(s.value(q))):
                item=groups[shape][used[shape]];used[shape]+=1;expanded.append((j,item,pos,d))
        out=_schedule(payload,expanded,vertical,C,deadline,seed);meta['schedule_calls']+=1;meta['branches']+=out['branches']
        if out['status']=='FEASIBLE':
            if {p['item'] for p in out['packing']}!=set(ids):raise RuntimeError('Incomplete bar witness')
            return dict(status='FEASIBLE',packing=out['packing'],core=[],**meta)
        if out['status']=='UNKNOWN':break
        counts=Counter(expanded[i][0] for i in out['core']);lits=[]
        for j,count in counts.items():
            b=m.new_bool_var(f'cut{meta["schedule_cuts"]}_{j}')
            m.add(variables[j]>=count).only_enforce_if(b);m.add(variables[j]<count).only_enforce_if(b.Not());lits.append(b.Not())
        m.add_bool_or(lits);meta['schedule_cuts']+=1
    return dict(status='UNKNOWN',packing=None,core=[],**meta)
