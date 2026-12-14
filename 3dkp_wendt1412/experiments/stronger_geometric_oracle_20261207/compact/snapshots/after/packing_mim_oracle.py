"""Complete orientation-conditional MIM coordinate oracle."""
import itertools,math,time
from packing_cp_oracle import _contract_container

def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None):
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
    from packing_placement_oracle import placement_domains
    # Obtain all per-type MIM axes; coordinates are stored per axis, without
    # enumerating their Cartesian products.
    data,domain_meta=placement_domains(payload,ids,deadline,limit=math.inf)
    if data is None:return dict(status='UNKNOWN',packing=None,core=[],**domain_meta)
    groups,domain_records,C=data
    mim={shape:{d:axes for sh,d,axes in domain_records if sh==shape} for shape in groups}
    shape_of=lambda i:tuple(sorted(items[i][0])) if payload['allow_rotations'] else tuple(items[i][0])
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
            values=sorted({v for o in opts for v in mim[shape_of(i)][tuple(o)][k]})
            p=model.new_int_var(0,C[k]-lo,f'p{i}_{k}') if values is None else model.new_int_var_from_domain(cp.Domain.from_values(values),f'p{i}_{k}')
            pos[i].append(p);model.add(p+d<=C[k]);domain_sizes.append(C[k]-lo+1 if values is None else len(values))
            for j,o in enumerate(opts):
                model.add_linear_expression_in_domain(p,cp.Domain.from_values(mim[shape_of(i)][tuple(o)][k])).only_enforce_if(orient[i][j])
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
    # Coordinate hints need not be compacted; retain only orientation hints.
    for hint in hints or []:
        i=hint['item']
        if i in orient:
            for j,o in enumerate(choices[i]):model.add_hint(orient[i][j],int(tuple(hint['dimensions'])==tuple(o)))
    setup=time.perf_counter()-started;remaining=deadline-time.perf_counter()
    meta=dict(setup_seconds=setup,coordinate_domain_values=sum(domain_sizes),mandatory_items=len(ids),effective_container=C,thresholds=domain_meta['thresholds'],method='MIM orientation-conditional coordinates')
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

