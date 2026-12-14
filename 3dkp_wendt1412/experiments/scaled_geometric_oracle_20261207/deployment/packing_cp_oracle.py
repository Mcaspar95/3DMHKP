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
    model=cp.CpModel();pos={};dims={};orient={};rotation_index={};intervals=[[] for _ in C];demands=[[] for _ in C]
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
        if same:
            model.add(rotation_index[i]<=rotation_index[j])
            eq=model.new_bool_var(f'same_rotation{i}_{j}')
            model.add(rotation_index[i]==rotation_index[j]).only_enforce_if(eq)
            model.add(rotation_index[i]!=rotation_index[j]).only_enforce_if(eq.Not())
            model.add(pos[i][0]<=pos[j][0]).only_enforce_if(eq)
    for k in range(3):model.add_cumulative(intervals[k],demands[k],math.prod(C[a] for a in range(3) if a!=k))
    # Reflect an arbitrary member of one physical type into the lower half
    # on each axis, then compact. Relabel identical copies afterward, so the
    # anchor is existential rather than tied to a symmetry-ordered item ID.
    shape=lambda i:tuple(sorted(items[i][0])) if payload['allow_rotations'] else tuple(items[i][0])
    anchor=max(ids,key=lambda i:math.prod(items[i][0]));anchor_group=[i for i in ids if shape(i)==shape(anchor)]
    anchors=[]
    for i in anchor_group:
        a=model.new_bool_var(f'anchor{i}');anchors.append(a)
        for k in range(3):model.add(2*pos[i][k]+dims[i][k]<=C[k]).only_enforce_if(a)
    model.add_bool_or(anchors)
    # Coordinate hints need not be compacted; retain only orientation hints.
    for hint in hints or []:
        i=hint['item']
        if i in orient:
            for j,o in enumerate(choices[i]):model.add_hint(orient[i][j],int(tuple(hint['dimensions'])==tuple(o)))
    setup=time.perf_counter()-started;remaining=deadline-time.perf_counter()
    meta=dict(setup_seconds=setup,coordinate_domain_values=sum(domain_sizes),mandatory_items=len(ids),effective_container=C,reflection_anchor_count=len(anchor_group))
    if remaining<=0:return dict(status='UNKNOWN',packing=None,core=[],**meta)
    solver=cp.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
    solver.parameters.max_time_in_seconds=remaining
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


def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None,large_placement_strategy="mim"):
    """Validated constructive seed, short classical probe, then strong search.

    Partial layouts can improve the global incumbent even if the complete
    selected set remains UNKNOWN. They never justify an infeasibility cut.
    """
    if large_placement_strategy not in ("mim","bar"):
        raise ValueError("large_placement_strategy must be mim or bar")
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
    from packing_placement_oracle import packing_oracle as placements
    result=placements(payload,ids,remaining,seed,hints=partial)
    if result['status']=='UNKNOWN' and result.get('reason') in ('complete placement count exceeds guard','coordinate capacity guard'):
        meta['placement_guard']=result
        remaining=deadline-time.perf_counter()
        if remaining>0:
            if result['reason']=='coordinate capacity guard':
                result=_strong_oracle(payload,ids,remaining,seed,hints=partial)
            else:
                if large_placement_strategy == "bar":
                    from packing_bar_oracle import packing_oracle as bar
                    result=bar(payload,ids,remaining,seed,hints=partial)
                    # Construction guards are resource limits, never proofs.
                    if result['status']=='UNKNOWN' and result.get('reason'):
                        meta['bar_guard']=result
                        remaining=deadline-time.perf_counter()
                        if remaining>0:
                            from packing_mim_oracle import packing_oracle as mim
                            result=mim(payload,ids,remaining,seed,hints=partial)
                else:
                    from packing_mim_oracle import packing_oracle as mim
                    result=mim(payload,ids,remaining,seed,hints=partial)
    return dict(result,incumbent=partial,**meta)
