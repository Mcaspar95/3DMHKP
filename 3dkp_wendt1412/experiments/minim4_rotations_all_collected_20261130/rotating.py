"""Integrated integer-coordinate CP-SAT with all axis-aligned orientations.

Each selected item has exactly one orientation variable. The same variables
drive both the full bound stack and the dimensions used by geometric separation.
"""
import itertools
import math
import threading
import time
from packing_bounds import exact


def canonical(payload, packing):
    placements=[dict(item=p['item'],position=list(p['position']),dimensions=list(p['dimensions'])) for p in packing]
    def reorder():
        groups={}
        for p in placements:
            shape=tuple(sorted(payload['items'][p['item']][0])) if payload['allow_rotations'] else tuple(payload['items'][p['item']][0])
            groups.setdefault(shape,[]).append(p)
        for group in groups.values():
            slots=sorted([(p['position'][:],p['dimensions'][:]) for p in group],key=lambda q:tuple(q[0]))
            for p,(position,dimensions) in zip(sorted(group,key=lambda p:p['item']),slots):
                p['position']=position;p['dimensions']=dimensions
    reorder()
    for k in range(3):
        anchor=next((p for p in placements if p['item']==0),None)
        if anchor and 2*anchor['position'][k]+anchor['dimensions'][k]>payload['container'][k]:
            for p in placements:p['position'][k]=payload['container'][k]-p['position'][k]-p['dimensions'][k]
            if k==0:reorder()
    exact.validate_packing(payload,placements)
    return placements


def build(payload, initial, lower, upper):
    cp=exact._cp();model=cp.CpModel();C=payload['container'];items=payload['items'];n=len(items)
    bound=exact.construct(payload,'full')
    x=[model.new_bool_var(f'x{i}') for i in range(n)]
    y=[model.new_bool_var(f'o{j}') for j in range(len(bound.owners))]
    groups=[[] for _ in items]
    for j,owner in enumerate(bound.owners):groups[int(owner)].append(j)
    dimensions=[];positions=[]
    for i,(shape,_) in enumerate(items):
        js=groups[i]
        choices=[tuple(map(int,bound.orientations[j])) for j in js]
        assert set(choices)==set(exact.orientations(shape,C,payload['allow_rotations']))
        model.add(sum(y[j] for j in js)==x[i])
        default=choices[0]
        dims=[model.new_int_var(min(o[k] for o in choices),max(o[k] for o in choices),f'd{i}_{k}') for k in range(3)]
        pos=[model.new_int_var(0,C[k]-min(o[k] for o in choices),f'p{i}_{k}') for k in range(3)]
        for k in range(3):
            model.add(dims[k]==sum(int(bound.orientations[j][k])*y[j] for j in js)+default[k]*(1-x[i]))
            model.add(pos[k]+dims[k]<=C[k])
        dimensions.append(dims);positions.append(pos)
    for row in range(bound.A.shape[0]):
        lo,hi=bound.A.indptr[row:row+2];raw=bound.A.data[lo:hi];cap=int(bound.b[row]);coeff=list(map(int,raw))
        assert all(float(a)==b for a,b in zip(coeff,raw)) and float(cap)==bound.b[row]
        g=math.gcd(cap,*coeff)
        model.add(sum((a//g)*y[int(j)] for a,j in zip(coeff,bound.A.indices[lo:hi]))<=cap//g)
    for i,j in itertools.combinations(range(n),2):
        separation=[]
        for k in range(3):
            for a,b in ((i,j),(j,i)):
                lit=model.new_bool_var(f's{a}_{b}_{k}')
                model.add(positions[a][k]+dimensions[a][k]<=positions[b][k]).only_enforce_if(lit)
                separation.append(lit)
        model.add_bool_or([*separation,x[i].Not(),x[j].Not()])
        shape=lambda a:tuple(sorted(a)) if payload['allow_rotations'] else tuple(a)
        if shape(items[i][0])==shape(items[j][0]):
            model.add(positions[i][0]<=positions[j][0]).only_enforce_if([x[i],x[j]])
    if n:
        for k in range(3):model.add(2*positions[0][k]+dimensions[0][k]<=C[k]).only_enforce_if(x[0])
    objective=sum(int(p)*x[i] for i,(_,p) in enumerate(items))
    model.maximize(objective);model.add(objective>=lower);model.add(objective<=upper)
    selected={p['item']:p for p in canonical(payload,initial)}
    for i in range(n):
        model.add_hint(x[i],int(i in selected))
        for j in groups[i]:
            model.add_hint(y[j],int(i in selected and tuple(map(int,bound.orientations[j]))==tuple(selected[i]['dimensions'])))
        if i in selected:
            for k in range(3):
                model.add_hint(positions[i][k],selected[i]['position'][k])
                model.add_hint(dimensions[i][k],selected[i]['dimensions'][k])
    assert not model.validate(),model.validate()
    return model,x,positions,dimensions,dict(orientation_variables=len(y),generated_bound_rows=bound.A.shape[0],items=n)


def solve(data,seconds=3600,seed=0,progress=None,checkpoint=None,force_search=False,log_callback=None):
    started=time.perf_counter();deadline=started+seconds
    payload=exact._validate_exact_input(data);cp=exact._cp()
    best=exact.greedy_packing(payload,min(deadline,started+2))
    lower=exact.validate_packing(payload,best);upper=exact._volume_upper(payload)
    initial=[dict(item=p['item'],position=p['position'][:],dimensions=p['dimensions'][:]) for p in best]
    events=[];stats={};status='TIME_LIMIT';lock=threading.Lock();stop=threading.Event()
    def emit(kind):
        event=dict(event=kind,elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper)
        events.append(event)
        if progress:progress(event)
        if checkpoint:checkpoint(dict(name=payload['name'],rotations=payload['allow_rotations'],packing=best,**event))
    def finish():
        assert exact.validate_packing(payload,best)==lower<=upper
        emit('finished')
        return dict(name=payload['name'],rotations=payload['allow_rotations'],status=status,lower_bound=lower,upper_bound=upper,
                    gap=(upper-lower)/max(1,lower),packing=best,initial_packing=initial,
                    seconds=time.perf_counter()-started,events=events,stats=stats,seed=seed,solver_workers=1)
    emit('incumbent');stats['heuristic_seconds']=time.perf_counter()-started
    if lower==upper and not force_search:status='OPTIMAL';return finish()
    model,x,positions,dimensions,build_stats=build(payload,best,lower,upper)
    stats.update(build_stats);stats['build_seconds']=time.perf_counter()-started-stats['heuristic_seconds']
    remaining=deadline-time.perf_counter()
    if remaining<=0:return finish()
    def packing(reader):
        return [dict(item=i,position=[int(reader.value(v)) for v in positions[i]],dimensions=[int(reader.value(v)) for v in dimensions[i]]) for i in range(len(x)) if reader.value(x[i])]
    class Callback(cp.CpSolverSolutionCallback):
        def on_solution_callback(self):
            nonlocal lower,upper,best
            with lock:
                candidate=packing(self);value=exact.validate_packing(payload,candidate)
                upper=min(upper,math.ceil(self.best_objective_bound))
                if value>lower:lower=value;best=candidate;emit('incumbent')
    def bound(value):
        nonlocal upper
        with lock:
            value=math.ceil(value)
            if value<upper:
                assert value>=lower
                upper=value;emit('bound')
    def heartbeat():
        while not stop.wait(30):
            with lock:
                if progress:progress(dict(event='heartbeat',elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper))
    solver=cp.CpSolver();solver.parameters.num_workers=1;solver.parameters.random_seed=seed
    solver.parameters.max_time_in_seconds=remaining;solver.best_bound_callback=bound
    if log_callback:
        solver.parameters.log_search_progress=True;solver.parameters.log_to_stdout=False;solver.log_callback=log_callback
    emit('solve_started');monitor=threading.Thread(target=heartbeat,daemon=True);monitor.start()
    try:st=solver.solve(model,Callback())
    finally:stop.set();monitor.join()
    if st in (cp.MODEL_INVALID,cp.INFEASIBLE):raise RuntimeError('Known feasible incumbent rejected: '+solver.status_name(st))
    if st in (cp.OPTIMAL,cp.FEASIBLE):
        candidate=packing(solver);value=exact.validate_packing(payload,candidate)
        if value>lower:lower=value;best=candidate
        upper=min(upper,math.ceil(solver.best_objective_bound))
    if st==cp.OPTIMAL:upper=lower;status='OPTIMAL'
    stats.update(solver_seconds=solver.wall_time,branches=solver.num_branches,conflicts=solver.num_conflicts,
                 deterministic_time=solver.response_proto.deterministic_time,raw_status=solver.status_name(st))
    return finish()
