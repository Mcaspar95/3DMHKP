"""Shared fixed/six-orientation CP-SAT runner with one end-to-end deadline.

Variants use identical geometry and initialization. Optional cumulative
cross-section constraints are valid redundant constraints, not 2D projection
non-overlap restrictions. One CP-SAT worker per instance is enforced.
The hybrid variant computes an enhanced certified scalar upper bound, discards
its auxiliary rows, and searches the original v1 model with that objective cap.
"""
import hashlib
import itertools
import json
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
    from packing_cp_utils import compact_rows, model_input_hash
    reduction_started=time.perf_counter()
    A,b,reduction=compact_rows(A,b,owners)
    reduction['row_reduction_seconds']=time.perf_counter()-reduction_started
    for r in range(A.shape[0]):
        lo,hi=A.indptr[r:r+2]
        model.add(cp.LinearExpr.weighted_sum([y[int(j)] for j in A.indices[lo:hi]],
                                             A.data[lo:hi].tolist())<=int(b[r]))
    model.search_setup_stats=reduction
    model.search_input_sha256=model_input_hash(payload,A,b,owners,dims,initial,lower,upper,cumulative)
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


def _problem_fingerprint(payload):
    problem=dict(container=payload['container'],items=payload['items'],rotations=payload['allow_rotations'])
    return hashlib.sha256(json.dumps(problem,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def solve(data,seconds=60,variant='enhanced',initial=None,seed=0,progress=None,candidate_families=None,*,_search_bound=None):
    """Solve one model. _search_bound is an internal, trusted same-problem result.

    The staged runner supplies its own enhanced result; this is not an API for
    verifying arbitrary externally supplied upper bounds or solver transcripts.
    """
    from ortools.sat.python import cp_model as cp
    if variant not in ('v1','enhanced','enhanced_cumulative','hybrid'):raise ValueError(variant)
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Positive finite budget required')
    started=time.perf_counter();deadline=started+seconds;payload=pb.prepare_instance(data)
    if any(not float(p).is_integer() for _,p in payload['items']):raise ValueError('Integer profits required')
    pb._dependencies()
    best=greedy_packing(payload,min(deadline,started+2)) if initial is None else initial
    lower=validate_packing(payload,best);upper,volsource=exact_volume_upper(payload['container'],payload['items'])
    events=[];stats=dict(workers=1,seed=seed,volume_source=volsource);status='TIME_LIMIT'
    problem_sha256=_problem_fingerprint(payload)
    if _search_bound is not None:
        if variant!='v1' or _search_bound.get('variant')!='enhanced' or _search_bound.get('problem_sha256')!=problem_sha256:
            raise ValueError('Search-bound source must be enhanced on the identical packing problem')
        cap=_search_bound['upper_bound']
        source_lower=validate_packing(payload,_search_bound['packing'])
        if not isinstance(cap,int) or _search_bound.get('status') not in ('OPTIMAL','TIME_LIMIT') or source_lower!=_search_bound['lower_bound'] or cap<max(lower,source_lower):
            raise ValueError('Invalid search-bound source')
        previous_upper=upper;upper=min(upper,cap)
        stats['search_bound_transfer']=dict(previous_upper=previous_upper,transferred_upper=upper,
            source_upper=cap,source_problem_sha256=problem_sha256,source_variant='enhanced',
            source_status=_search_bound['status'],source_seconds=_search_bound['seconds'],
            source_solver_seconds=_search_bound['stats'].get('solver_seconds',0),
            source_initial_packing_sha256=_search_bound['initial_packing_sha256'])
    initial_value=lower;initial_hash=hashlib.sha256(__import__('json').dumps(best,sort_keys=True).encode()).hexdigest()
    def emit(kind):
        e=dict(event=kind,elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper)
        events.append(e)
        if progress:progress(e)
    def finish():
        if validate_packing(payload,best)!=lower or lower>upper:raise RuntimeError('Invalid final interval')
        return dict(name=payload['name'],rotations=payload['allow_rotations'],variant=variant,status=status,problem_sha256=problem_sha256,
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
    from packing_bounds_backend import native_enabled
    if native_enabled():
        from native_packing_bounds import orientations_for_model
        owners,dims=orientations_for_model(C,items,payload['allow_rotations'])
    else:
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
    # All stack rows are valid consequences of the complete geometric model.
    # Keep basic/sparse rows and rows supporting the exact root certificate in
    # CP-SAT; transfer the certified scalar cap from the entire original stack.
    # This preserves geometric feasible solutions, though the CP relaxation and
    # search order can differ from materializing every redundant inequality.
    cp_A,cp_b=A,b
    if variant in ('enhanced','enhanced_cumulative'):
        import numpy as np
        support=set(range(min(meta.get('baseline_rows',1),A.shape[0])))
        support.update(map(int,np.flatnonzero(np.diff(A.indptr)<=2)))
        for row,num,den in meta.get('candidates',{}).get('root_lp_certificate',{}).get('multipliers',[]):
            if num: support.add(int(row))
        if any(r<0 or r>=A.shape[0] for r in support):raise RuntimeError('Invalid certificate row index')
        ids=sorted(support);cp_A,cp_b=A[ids],b[ids]
        stats['cp_row_policy']=dict(policy='basic, sparse and exact-certificate support',
                                    full_stack_rows=A.shape[0],selected_rows=len(ids),
                                    selected_row_indices=ids,scalar_cap_from_full_stack=True)
    model,x,pos,dv=geometry_model(payload,cp_A,cp_b,owners,dims,best,lower,upper,variant=='enhanced_cumulative')
    stats.update(rows=A.shape[0],orientation_variables=len(owners),model_sha256=model.search_input_sha256,
                 model_fingerprint_kind='canonical construction inputs v2',row_reduction=model.search_setup_stats,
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


def solve_search_handoff(data,seconds=3600,probe_seconds=60,initial=None,seed=0,progress=None,candidate_families=None):
    """Short enhanced CP-SAT search, then v1 with only its proven scalar UB.

    One outer deadline charges both phases, rebuilds and handoff bookkeeping.
    Each phase uses the same original start and one worker. Phase-one feasible
    solutions are retained for the final result but are not passed into v1.
    """
    if not math.isfinite(seconds) or not math.isfinite(probe_seconds) or not 0<probe_seconds<seconds:
        raise ValueError('Require 0 < probe_seconds < seconds')
    started=time.perf_counter();deadline=started+seconds;payload=pb.prepare_instance(data)
    original=greedy_packing(payload,min(deadline,started+2)) if initial is None else initial
    original=json.loads(json.dumps(original))
    initial_lower=validate_packing(payload,original)
    initial_hash=hashlib.sha256(json.dumps(original,sort_keys=True).encode()).hexdigest()
    events=[];global_lower=initial_lower;global_upper=math.inf
    def relay(phase,e):
        nonlocal global_lower,global_upper
        global_lower=max(global_lower,e['lower_bound']);global_upper=min(global_upper,e['upper_bound'])
        event=dict(event=e['event'],phase=phase,elapsed=time.perf_counter()-started,
                   phase_elapsed=e['elapsed'],phase_lower_bound=e['lower_bound'],phase_upper_bound=e['upper_bound'],
                   lower_bound=global_lower,upper_bound=global_upper)
        events.append(event)
        if progress:progress(event)
    first_budget=max(1e-9,min(probe_seconds,deadline-time.perf_counter()))
    first=solve(data,seconds=first_budget,variant='enhanced',initial=original,seed=seed,
                progress=lambda e:relay('enhanced',e),candidate_families=candidate_families)
    second=None;remaining=deadline-time.perf_counter()
    if first['status']!='OPTIMAL' and remaining>0:
        second=solve(data,seconds=remaining,variant='v1',initial=original,seed=seed,
                     progress=lambda e:relay('v1',e),_search_bound=first)
    runs=[r for r in (first,second) if r is not None]
    best=max(runs,key=lambda r:r['lower_bound']);lower=best['lower_bound'];upper=min(r['upper_bound'] for r in runs)
    if validate_packing(payload,best['packing'])!=lower or lower>upper:raise RuntimeError('Invalid staged result')
    if any(r['initial_packing_sha256']!=initial_hash for r in runs):raise RuntimeError('Phase initialization changed')
    return dict(name=payload['name'],rotations=payload['allow_rotations'],variant='search_handoff',
                problem_sha256=_problem_fingerprint(payload),status='OPTIMAL' if lower==upper else 'TIME_LIMIT',
                lower_bound=lower,upper_bound=upper,gap=(upper-lower)/max(1,lower),packing=best['packing'],
                initial_lower=initial_lower,initial_packing_sha256=initial_hash,
                seconds=time.perf_counter()-started,budget_seconds=seconds,events=events,
                stages=dict(enhanced=first,v1=second),
                stats=dict(workers=1,seed=seed,probe_budget_seconds=probe_seconds,
                           actual_probe_budget_seconds=first_budget,remaining_at_handoff=remaining,
                           v1_uses_original_start=True,incumbent_transferred=False,
                           transferred_upper=first['upper_bound'],best_packing_phase=best['variant']),
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
