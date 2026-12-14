"""Exact mandatory-item CP-SAT oracle with normal-pattern domains.

Compaction gives coordinates that are subset sums of other item extents.
All orientations are included, at most one extent per item. Oversized domains
fall back to the full interval. Cumulative cross-sections are necessary
conditions; no projected non-overlap restriction is imposed.
"""
import itertools
import math
import time


def normal_values(choices,item,axis,limit,max_capacity=20000):
    if limit>max_capacity:return None
    bits=1;mask=(1<<(limit+1))-1
    for j,opts in choices.items():
        if j==item:continue
        previous=bits
        for size in {o[axis] for o in opts}:
            if size<=limit:bits|=previous<<size
        bits&=mask
    return [v for v in range(limit+1) if bits>>v&1]


def _contract_container(choices,C):
    out=[]
    for k,c in enumerate(C):
        if c>20000:out.append(c);continue
        bits=1;mask=(1<<(c+1))-1
        for opts in choices.values():
            previous=bits
            for d in {o[k] for o in opts}:bits|=previous<<d
            bits&=mask
        out.append(bits.bit_length()-1)
    return tuple(out)


def _count_rows(model,cp,payload,ids,choices,orient,C,deadline):
    from collections import defaultdict
    import numpy as np
    from native_packing_bounds import build,orientations_for_model
    groups=defaultdict(list)
    for i in ids:
        shape=tuple(sorted(payload['items'][i][0])) if payload['allow_rotations'] else tuple(payload['items'][i][0])
        groups[shape].append(i)
    if len(groups)>8 or 2*len(groups)>len(ids) or time.perf_counter()>=deadline:
        return dict(rows=0,reason='not a small repeated-shape problem')
    subset=[(payload['items'][i][0],1) for i in ids]
    _,A,b,meta=build(C,subset,payload['allow_rotations'],'enhanced',deadline=min(deadline,time.perf_counter()+2))
    owners,dims=orientations_for_model(C,subset,payload['allow_rotations'])
    columns=defaultdict(list)
    for j,(owner,d) in enumerate(zip(owners,dims)):
        i=ids[int(owner)];shape=tuple(sorted(payload['items'][i][0])) if payload['allow_rotations'] else tuple(payload['items'][i][0])
        columns[shape,tuple(map(int,d))].append(j)
    keys=list(columns);counts=[];group_columns=defaultdict(list)
    for j,(shape,d) in enumerate(keys):
        count=model.new_int_var(0,len(groups[shape]),f'count{j}')
        model.add(count==sum(orient[i][choices[i].index(d)] for i in groups[shape]))
        counts.append(count);group_columns[shape].append(j)
    dense=A.toarray().astype(np.int64)
    coeff=np.column_stack([dense[:,js].min(axis=1) for js in columns.values()])
    caps=b.astype(np.int64).copy();activity=np.zeros(len(caps),dtype=np.int64)
    for shape,js in group_columns.items():
        low=coeff[:,js].min(axis=1);caps-=len(groups[shape])*low
        coeff[:,js]-=low[:,None]
        activity+=len(groups[shape])*coeff[:,js].max(axis=1)
    unique={}
    for w,cap,upper in zip(coeff,caps,activity):
        if upper<=cap:continue
        vals=list(map(int,w));cap=int(cap)
        g=math.gcd(*vals)
        if not g:model.add(False);return dict(rows=1,reason='negative constant count row')
        key=tuple(a//g for a in vals);cap//=g
        unique[key]=min(cap,unique.get(key,cap))
    for w,cap in unique.items():model.add(cp.LinearExpr.weighted_sum(counts,w)<=cap)
    return dict(rows=len(unique),original_rows=A.shape[0],types=len(groups),counts=len(keys))


def _strong_oracle(payload,selected,time_limit=5,seed=0,hints=None):
    from ortools.sat.python import cp_model as cp
    from packing_geometry import orientations,validate_packing
    started=time.perf_counter();deadline=started+time_limit
    ids=sorted(set(map(int,selected)));C=payload['container'];items=payload['items']
    if not ids:return dict(status='FEASIBLE',packing=[],core=[])
    if time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])
    if sum(math.prod(items[i][0]) for i in ids)>math.prod(C):
        core=list(ids);volume=sum(math.prod(items[i][0]) for i in core)
        for i in list(core):
            if volume-math.prod(items[i][0])>math.prod(C):
                core.remove(i);volume-=math.prod(items[i][0])
        return dict(status='INFEASIBLE',packing=None,core=core,proof='volume')
    choices={i:orientations(items[i][0],C,payload['allow_rotations']) for i in ids}
    for i,opts in choices.items():
        if not opts:return dict(status='INFEASIBLE',packing=None,core=[i],proof='individual fit')
    C=_contract_container(choices,C)
    model=cp.CpModel();pos={};dims={};orient={};rotation_index={};placement_key={};intervals=[[] for _ in C];demands=[[] for _ in C]
    domain_sizes=[]
    for i in ids:
        opts=choices[i];orient[i]=[model.new_bool_var(f'o{i}_{j}') for j in range(len(opts))]
        model.add_exactly_one(orient[i]);dims[i]=[];pos[i]=[]
        rotation_index[i]=model.new_int_var(0,len(opts)-1,f'rotation{i}')
        model.add(rotation_index[i]==cp.LinearExpr.weighted_sum(orient[i],list(range(len(opts)))))
        for k in range(3):
            lo=min(o[k] for o in opts);hi=max(o[k] for o in opts)
            d=model.new_int_var(lo,hi,f'd{i}_{k}')
            model.add(d==cp.LinearExpr.weighted_sum(orient[i],[o[k] for o in opts]));dims[i].append(d)
            values=normal_values(choices,i,k,C[k]-lo)
            p=model.new_int_var(0,C[k]-lo,f'p{i}_{k}') if values is None else model.new_int_var_from_domain(cp.Domain.from_values(values),f'p{i}_{k}')
            pos[i].append(p);model.add(p+d<=C[k]);domain_sizes.append(C[k]-lo+1 if values is None else len(values))
            for j,o in enumerate(opts):
                intervals[k].append(model.new_optional_fixed_size_interval_var(p,o[k],orient[i][j],f'int{i}_{j}_{k}'))
                demands[k].append(math.prod(o[a] for a in range(3) if a!=k))
    for i in ids:
        radix=math.prod(c+1 for c in C)
        maximum=len(choices[i])*radix-1
        if maximum>=2**60:raise ValueError('Symmetry key exceeds safe integer activity')
        key=model.new_int_var(0,maximum,f'key{i}')
        model.add(key==rotation_index[i]*radix+pos[i][0]*(C[1]+1)*(C[2]+1)+pos[i][1]*(C[2]+1)+pos[i][2])
        placement_key[i]=key
    count_rows=_count_rows(model,cp,payload,ids,choices,orient,C,deadline)
    for i,j in itertools.combinations(ids,2):
        sep=[]
        shape=lambda a:tuple(sorted(a)) if payload['allow_rotations'] else tuple(a)
        same=shape(items[i][0])==shape(items[j][0])
        for k in range(3):
            if min(o[k] for o in choices[i])+min(o[k] for o in choices[j])>C[k]:continue
            for left,right in ((i,j),(j,i)):
                if same and len(choices[i])==1 and k==0 and left==j:continue
                lit=model.new_bool_var(f's{left}_{right}_{k}')
                model.add(pos[left][k]+dims[left][k]<=pos[right][k]).only_enforce_if(lit);sep.append(lit)
        model.add_bool_or(sep)
        if same:model.add(placement_key[i]<placement_key[j])
    for k in range(3):model.add_cumulative(intervals[k],demands[k],math.prod(C[a] for a in range(3) if a!=k))
    # Every perpendicular slice is a feasible 2D packing. Products of
    # one-dimensional dual-feasible maps give valid slice capacities.
    dff_constraints=0
    flat=[o for i in ids for o in choices[i]]
    for k in range(3):
        u,v=[a for a in range(3) if a!=k]
        def maps(axis):
            cap=C[axis];out=[]
            for q in (1,2,3):out.append(([int((q+1)*o[axis]>cap) for o in flat],q))
            for q in (2,3,4):out.append(([q*o[axis]//cap for o in flat],q))
            return out
        seen=set()
        for wu,bu in maps(u):
            for wv,bv in maps(v):
                w=[a*b for a,b in zip(wu,wv)];cap=bu*bv
                g=math.gcd(cap,*w);w=[a//g for a in w];cap//=g
                key=(tuple(w),cap)
                if key in seen:continue
                seen.add(key)
                if all(a*C[u]*C[v]<=o[u]*o[v]*cap for a,o in zip(w,flat)):continue
                model.add_cumulative(intervals[k],w,cap);dff_constraints+=1
    # At every sampled plane, intersecting boxes form an exact 2D packing.
    # Membership is an exhaustive before/inside/after disjunction, so boxes
    # cannot evade a plane they geometrically intersect.
    ends={i:[model.new_int_var(1,C[k],f'end{i}_{k}') for k in range(3)] for i in ids}
    for i in ids:
        for k in range(3):model.add(ends[i][k]==pos[i][k]+dims[i][k])
    slices=0
    for k in range(3):
        model.add_min_equality(0,[pos[i][k] for i in ids])
        u,v=[a for a in range(3) if a!=k]
        for t in sorted({0,C[k]//4,C[k]//2,3*C[k]//4}):
            ux=[];vy=[]
            for i in ids:
                before=model.new_bool_var(f'before{i}_{k}_{t}')
                inside=model.new_bool_var(f'inside{i}_{k}_{t}')
                after=model.new_bool_var(f'after{i}_{k}_{t}')
                model.add_exactly_one(before,inside,after)
                model.add(ends[i][k]<=t).only_enforce_if(before)
                model.add(pos[i][k]>=t+1).only_enforce_if(after)
                model.add(pos[i][k]<=t).only_enforce_if(inside)
                model.add(ends[i][k]>=t+1).only_enforce_if(inside)
                ux.append(model.new_optional_interval_var(pos[i][u],dims[i][u],ends[i][u],inside,f'slice_x{i}_{k}_{t}'))
                vy.append(model.new_optional_interval_var(pos[i][v],dims[i][v],ends[i][v],inside,f'slice_y{i}_{k}_{t}'))
            model.add_no_overlap_2d(ux,vy);slices+=1
    # Coordinate hints need not be compacted; retain only orientation hints.
    for hint in hints or []:
        i=hint['item']
        if i in orient:
            for j,o in enumerate(choices[i]):model.add_hint(orient[i][j],int(tuple(hint['dimensions'])==tuple(o)))
    setup=time.perf_counter()-started;remaining=deadline-time.perf_counter()
    meta=dict(setup_seconds=setup,coordinate_domain_values=sum(domain_sizes),mandatory_items=len(ids),dff_cumulative_constraints=dff_constraints,count_rows=count_rows,effective_container=C,exact_2d_slices=slices)
    if remaining<=0:return dict(status='UNKNOWN',packing=None,core=[],**meta)
    solver=cp.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
    solver.parameters.max_time_in_seconds=remaining
    solver.parameters.use_timetabling_in_no_overlap_2d=True
    solver.parameters.use_energetic_reasoning_in_no_overlap_2d=True
    status=solver.solve(model);meta.update(branches=solver.num_branches,solver_seconds=solver.wall_time)
    if status==cp.MODEL_INVALID:raise RuntimeError('Invalid oracle model: '+solver.solution_info())
    if status in (cp.OPTIMAL,cp.FEASIBLE):
        packing=[dict(item=i,position=[int(solver.value(v)) for v in pos[i]],dimensions=[int(solver.value(v)) for v in dims[i]]) for i in ids]
        validate_packing(payload,packing)
        return dict(status='FEASIBLE',packing=packing,core=[],**meta)
    if status==cp.INFEASIBLE:
        # Mandatory selected items make the whole selection a valid core.
        return dict(status='INFEASIBLE',packing=None,core=ids,proof='CP-SAT mandatory selection',**meta)
    return dict(status='UNKNOWN',packing=None,core=[],**meta)


def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None):
    """Validated constructive seed, short classical probe, then strong search.

    Partial layouts can improve the global incumbent even if the complete
    selected set remains UNKNOWN. They never justify an infeasibility cut.
    """
    from packing_geometry import greedy_packing,validate_packing,orientations
    from packing_cp_oracle_legacy import packing_oracle as classical
    started=time.perf_counter();deadline=started+time_limit
    ids=sorted(set(map(int,selected)))
    if not ids:return dict(status='FEASIBLE',packing=[],core=[])
    if time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])
    for i in ids:
        if not orientations(payload['items'][i][0],payload['container'],payload['allow_rotations']):
            return dict(status='INFEASIBLE',packing=None,core=[i],proof='individual fit')
    local=dict(payload,items=[(payload['items'][i][0],1) for i in ids])
    partial=greedy_packing(local,min(deadline,started+.15))
    partial=[dict(item=ids[p['item']],position=p['position'],dimensions=p['dimensions']) for p in partial]
    validate_packing(payload,partial)
    meta=dict(heuristic_seconds=time.perf_counter()-started,heuristic_items=len(partial))
    if len(partial)==len(ids):
        return dict(status='FEASIBLE',packing=partial,core=[],method='validated constructive packing',**meta)
    remaining=deadline-time.perf_counter()
    if remaining<=0:return dict(status='UNKNOWN',packing=None,core=[],incumbent=partial,**meta)
    t=time.perf_counter()
    probe=classical(payload,ids,min(1.,remaining),seed,hints=hints)
    meta['classical_probe_seconds']=time.perf_counter()-t
    if probe['status']!='UNKNOWN':return dict(probe,incumbent=partial,method='classical probe',**meta)
    remaining=deadline-time.perf_counter()
    if remaining<=0:return dict(status='UNKNOWN',packing=None,core=[],incumbent=partial,**meta)
    result=_strong_oracle(payload,ids,remaining,seed,hints=partial)
    return dict(result,incumbent=partial,method='normal-domain cumulative fallback',**meta)
