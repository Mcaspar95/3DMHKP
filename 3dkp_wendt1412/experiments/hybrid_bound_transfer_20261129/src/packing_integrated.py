"""Shared fixed/six-orientation CP-SAT runner with one end-to-end deadline.

Variants use identical geometry and initialization. Optional cumulative
cross-section constraints are valid redundant constraints, not 2D projection
non-overlap restrictions. One CP-SAT worker per instance is enforced.
The hybrid variant computes an enhanced certified scalar upper bound, discards
its auxiliary rows, and searches the original v1 model with that objective cap.
"""
import hashlib
import itertools
import math
import resource
import time
from fractions import Fraction

import packing_bounds as pb
from packing_bound_stack import build as build_bounds
from packing_bound_candidates import exact_volume_upper, strengthen
from packing_geometry import orientations, validate_packing, greedy_packing


def canonical(payload,packing):
    placements=[dict(item=p['item'],position=p['position'][:],dimensions=p['dimensions'][:]) for p in packing]
    def reorder():
        groups={}
        for p in placements:
            shape=tuple(sorted(payload['items'][p['item']][0])) if payload['allow_rotations'] else tuple(payload['items'][p['item']][0])
            groups.setdefault(shape,[]).append(p)
        for group in groups.values():
            slots=sorted([(p['position'][:],p['dimensions'][:]) for p in group],key=lambda q:tuple(q[0]))
            for p,(pos,dims) in zip(sorted(group,key=lambda p:p['item']),slots):p['position']=pos;p['dimensions']=dims
    reorder()
    for k in range(3):
        anchor=next((p for p in placements if p['item']==0),None)
        if anchor and 2*anchor['position'][k]+anchor['dimensions'][k]>payload['container'][k]:
            for p in placements:p['position'][k]=payload['container'][k]-p['position'][k]-p['dimensions'][k]
            if k==0:reorder()
    validate_packing(payload,placements)
    return placements


def geometry_model(payload,A,b,owners,dims,initial,lower,upper,cumulative=False):
    from ortools.sat.python import cp_model as cp
    C=payload['container'];items=payload['items'];n=len(items);model=cp.CpModel()
    x=[model.new_bool_var(f'x{i}') for i in range(n)]
    y=[model.new_bool_var(f'o{j}') for j in range(len(owners))]
    groups=[[] for _ in items]
    for j,i in enumerate(owners):groups[int(i)].append(j)
    dimensions=[];positions=[]
    for i,js in enumerate(groups):
        choices=[tuple(map(int,dims[j])) for j in js]
        if set(choices)!=set(orientations(items[i][0],C,payload['allow_rotations'])):raise ValueError('Orientation mismatch')
        model.add(sum(y[j] for j in js)==x[i])
        dv=[model.new_int_var(min(o[k] for o in choices),max(o[k] for o in choices),f'd{i}_{k}') for k in range(3)]
        pos=[model.new_int_var(0,C[k]-min(o[k] for o in choices),f'p{i}_{k}') for k in range(3)]
        for k in range(3):
            model.add(dv[k]==sum(int(dims[j][k])*y[j] for j in js)+choices[0][k]*(1-x[i]))
            model.add(pos[k]+dv[k]<=C[k])
        dimensions.append(dv);positions.append(pos)
    for r in range(A.shape[0]):
        lo,hi=A.indptr[r:r+2];raw=A.data[lo:hi];cap=int(b[r]);coeff=list(map(int,raw))
        if any(a!=v for a,v in zip(coeff,raw)) or cap!=b[r]:raise ValueError('Nonintegral row')
        g=math.gcd(cap,*coeff);coeff=[a//g for a in coeff];cap//=g
        if sum(abs(a) for a in coeff)>=2**60:raise ValueError('CP row activity overflow')
        model.add(sum(a*y[int(j)] for a,j in zip(coeff,A.indices[lo:hi]))<=cap)
    for i,j in itertools.combinations(range(n),2):
        sep=[]
        for k in range(3):
            for a,z in ((i,j),(j,i)):
                lit=model.new_bool_var(f's{a}_{z}_{k}')
                model.add(positions[a][k]+dimensions[a][k]<=positions[z][k]).only_enforce_if(lit);sep.append(lit)
        model.add_bool_or([*sep,x[i].Not(),x[j].Not()])
        shape=lambda a:tuple(sorted(a)) if payload['allow_rotations'] else tuple(a)
        if shape(items[i][0])==shape(items[j][0]):
            model.add(positions[i][0]<=positions[j][0]).only_enforce_if([x[i],x[j]])
    if n:
        for k in range(3):model.add(2*positions[0][k]+dimensions[0][k]<=C[k]).only_enforce_if(x[0])
    if cumulative:
        for k in range(3):
            other=[a for a in range(3) if a!=k];intervals=[];demands=[]
            for j,i in enumerate(owners):
                intervals.append(model.new_optional_fixed_size_interval_var(positions[int(i)][k],int(dims[j][k]),y[j],f'cross{j}_{k}'))
                demands.append(math.prod(int(dims[j][a]) for a in other))
            model.add_cumulative(intervals,demands,math.prod(C[a] for a in other))
    obj=sum(int(profit)*x[i] for i,(_,profit) in enumerate(items))
    model.maximize(obj);model.add(obj>=lower);model.add(obj<=upper)
    selected={p['item']:p for p in canonical(payload,initial)}
    for i in range(n):
        model.add_hint(x[i],int(i in selected))
        for j in groups[i]:model.add_hint(y[j],int(i in selected and tuple(map(int,dims[j]))==tuple(selected[i]['dimensions'])))
        if i in selected:
            for k in range(3):
                model.add_hint(positions[i][k],selected[i]['position'][k]);model.add_hint(dimensions[i][k],selected[i]['dimensions'][k])
    invalid=model.validate()
    if invalid:raise ValueError(invalid)
    return model,x,positions,dimensions


def solve(data,seconds=60,variant='enhanced',initial=None,seed=0,progress=None,candidate_families=None):
    from ortools.sat.python import cp_model as cp
    if variant not in ('v1','enhanced','enhanced_cumulative','hybrid'):raise ValueError(variant)
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Positive finite budget required')
    started=time.perf_counter();deadline=started+seconds;payload=pb.prepare_instance(data)
    if any(not float(p).is_integer() for _,p in payload['items']):raise ValueError('Integer profits required')
    pb._dependencies()
    best=greedy_packing(payload,min(deadline,started+2)) if initial is None else initial
    lower=validate_packing(payload,best);upper,volsource=exact_volume_upper(payload['container'],payload['items'])
    events=[];stats=dict(workers=1,seed=seed,volume_source=volsource);status='TIME_LIMIT'
    initial_value=lower;initial_hash=hashlib.sha256(__import__('json').dumps(best,sort_keys=True).encode()).hexdigest()
    def emit(kind):
        e=dict(event=kind,elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper)
        events.append(e)
        if progress:progress(e)
    def finish():
        if validate_packing(payload,best)!=lower or lower>upper:raise RuntimeError('Invalid final interval')
        return dict(name=payload['name'],rotations=payload['allow_rotations'],variant=variant,status=status,
                    lower_bound=lower,upper_bound=upper,gap=(upper-lower)/max(1,lower),packing=best,
                    initial_lower=initial_value,initial_packing_sha256=initial_hash,events=events,stats=stats,
                    seconds=time.perf_counter()-started,budget_seconds=seconds,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    emit('initial')
    if lower==upper:status='OPTIMAL';return finish()
    if time.perf_counter()>=deadline:return finish()
    C=payload['container'];items=payload['items']
    p,A,b,meta=build_bounds(C,items,payload['allow_rotations'],'full' if variant in ('v1','hybrid') else 'enhanced',
                          candidate_families=candidate_families,deadline=deadline)
    _,_,owners,dims,_=pb.box_rows(C,items,payload['allow_rotations'])
    if variant=='hybrid' and time.perf_counter()<deadline:
        options={} if candidate_families is None else {'families':candidate_families}
        auxiliary_A,auxiliary_b,extra=strengthen(C,items,owners,dims,p,A,b,deadline=deadline,**options)
        # The enhanced matrix is only a relaxation used to certify the scalar cap.
        # A and b remain the original v1 rows supplied to the geometric model.
        meta['auxiliary_candidates']=extra
        exact=Fraction(*extra['exact_lp_upper'])
        previous_upper=upper;upper=min(upper,exact.numerator//exact.denominator)
        stats['bound_transfer']=dict(previous_upper=previous_upper,transferred_upper=upper,
            improved=upper<previous_upper,cp_rows=A.shape[0],auxiliary_rows=auxiliary_A.shape[0],
            discarded_extra_rows=auxiliary_A.shape[0]-A.shape[0],exact_lp_upper=extra['exact_lp_upper'])
        del auxiliary_A,auxiliary_b
    stats['bound_metadata']=meta
    if 'candidates' in meta:
        exact=Fraction(*meta['candidates']['exact_lp_upper']);upper=min(upper,exact.numerator//exact.denominator)
    stats['bound_build_seconds']=time.perf_counter()-started
    emit('root_bound')
    if upper<lower:raise RuntimeError('Root bound rejects known packing')
    if upper==lower:status='OPTIMAL';return finish()
    if time.perf_counter()>=deadline:return finish()
    model,x,pos,dv=geometry_model(payload,A,b,owners,dims,best,lower,upper,variant=='enhanced_cumulative')
    stats.update(rows=A.shape[0],orientation_variables=len(owners),model_sha256=hashlib.sha256(str(model.proto).encode()).hexdigest(),
                 setup_seconds=time.perf_counter()-started)
    remaining=deadline-time.perf_counter()
    if remaining<=0:return finish()
    solver=cp.CpSolver();solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
    solver.parameters.max_time_in_seconds=remaining
    def pack(reader):
        return [dict(item=i,position=[int(reader.value(v)) for v in pos[i]],dimensions=[int(reader.value(v)) for v in dv[i]]) for i in range(len(x)) if reader.value(x[i])]
    class Callback(cp.CpSolverSolutionCallback):
        def on_solution_callback(self):
            nonlocal lower,best
            candidate=pack(self);value=validate_packing(payload,candidate)
            if value>lower:best=candidate;lower=value;emit('incumbent')
    def bound(value):
        nonlocal upper
        if math.isfinite(value) and lower<=math.ceil(value)<upper:upper=math.ceil(value);emit('bound')
    solver.best_bound_callback=bound;emit('solve_started')
    st=solver.solve(model,Callback())
    if st in (cp.MODEL_INVALID,cp.INFEASIBLE):raise RuntimeError('Known packing rejected: '+solver.status_name(st))
    if st in (cp.FEASIBLE,cp.OPTIMAL):
        candidate=pack(solver);value=validate_packing(payload,candidate)
        if value>lower:best=candidate;lower=value
        bound(solver.best_objective_bound)
    if st==cp.OPTIMAL:upper=lower;status='OPTIMAL'
    stats.update(raw_status=solver.status_name(st),solver_seconds=solver.wall_time,
                 deterministic_time=solver.response_proto.deterministic_time,branches=solver.num_branches,conflicts=solver.num_conflicts)
    emit('finished');return finish()
