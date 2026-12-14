import itertools,math
from packing_geometry import orientations
from packing_geometry import validate_packing as _validate_packing

def validate_packing(payload,packing,selected=None):
    value=_validate_packing(payload,packing)
    if selected is not None and {p['item'] for p in packing}!=set(selected):
        raise ValueError('Packing/selection mismatch')
    return value

def _cp():
    from ortools.sat.python import cp_model
    return cp_model

def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None):
    """Return FEASIBLE + packing, INFEASIBLE + sufficient core, or UNKNOWN.

    Every selected item is an assumption. Pairwise disjunctive separation is
    conditional on both items' presence. A returned core is thus infeasible
    over ALL permitted orientations, making its item-set no-good globally valid.
    Integer coordinate domains are complete for integral orthogonal dimensions.
    """
    cp=_cp();ids=sorted(set(map(int,selected)));C=payload['container']
    if not ids:return dict(status='FEASIBLE',packing=[],core=[])
    if time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])
    if sum(math.prod(payload['items'][i][0]) for i in ids)>math.prod(C):
        core=list(ids)
        for i in list(core):
            if sum(math.prod(payload['items'][j][0]) for j in core if j!=i)>math.prod(C):core.remove(i)
        return dict(status='INFEASIBLE',packing=None,core=core,proof='volume')
    model=cp.CpModel();present={};pos={};dims={};assumption_items={}
    for i in ids:
        present[i]=model.new_bool_var(f'present_{i}')
        model.add_assumption(present[i]);assumption_items[present[i].index]=i
        choices=orientations(payload['items'][i][0],C,payload['allow_rotations'])
        if not choices:return dict(status='INFEASIBLE',packing=None,core=[i],proof='individual fit')
        dims[i]=[model.new_int_var(min(o[k] for o in choices),max(o[k] for o in choices),f'd_{i}_{k}') for k in range(3)]
        model.add_allowed_assignments(dims[i],choices)
        pos[i]=[model.new_int_var(0,C[k],f'p_{i}_{k}') for k in range(3)]
        for k in range(3):model.add(pos[i][k]+dims[i][k]<=C[k])
    for i,j in itertools.combinations(ids,2):
        separates=[]
        for k in range(3):
            for left,right in ((i,j),(j,i)):
                lit=model.new_bool_var(f's_{left}_{right}_{k}')
                model.add(pos[left][k]+dims[left][k]<=pos[right][k]).only_enforce_if(lit)
                separates.append(lit)
        model.add_bool_or([*separates,present[i].Not(),present[j].Not()])
        shape=lambda item:tuple(sorted(item)) if payload['allow_rotations'] else tuple(item)
        if shape(payload['items'][i][0])==shape(payload['items'][j][0]):
            # Label exchange is legitimate for identical physical shapes.
            # x-order alone suffices and avoids large mixed-radix coefficients.
            model.add(pos[i][0]<=pos[j][0]).only_enforce_if([present[i],present[j]])
    # Independent reflection of the entire packing preserves feasibility.
    anchor=ids[0]
    for k in range(3):model.add(2*pos[anchor][k]+dims[anchor][k]<=C[k]).only_enforce_if(present[anchor])
    for hint in hints or []:
        i=hint['item']
        if i in present:
            for var,value in zip(pos[i],hint['position']):model.add_hint(var,value)
            for var,value in zip(dims[i],hint['dimensions']):model.add_hint(var,value)
    solver=cp.CpSolver();solver.parameters.max_time_in_seconds=max(.001,float(time_limit))
    solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
    status=solver.solve(model)
    if status==cp.MODEL_INVALID:raise RuntimeError('Invalid oracle model: '+solver.solution_info())
    if status in (cp.OPTIMAL,cp.FEASIBLE):
        packing=[dict(item=i,position=[int(solver.value(v)) for v in pos[i]],
                      dimensions=[int(solver.value(v)) for v in dims[i]]) for i in ids]
        validate_packing(payload,packing,ids)
        return dict(status='FEASIBLE',packing=packing,core=[],branches=solver.num_branches)
    if status==cp.INFEASIBLE:
        core=sorted(assumption_items[int(lit)] for lit in solver.sufficient_assumptions_for_infeasibility())
        if not core:raise RuntimeError('Oracle returned an empty core for an otherwise feasible base model')
        return dict(status='INFEASIBLE',packing=None,core=core,proof='CP-SAT assumption core',branches=solver.num_branches)
    return dict(status='UNKNOWN',packing=None,core=[],branches=solver.num_branches)

