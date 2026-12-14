"""Single-solve fixed-orientation CP-SAT with the complete bound stack."""
import itertools,math,time,hashlib
from packing_bounds import exact

def canonical(payload,packing):
    p=[dict(item=b['item'],dimensions=list(b['dimensions']),position=list(b['position'])) for b in packing]
    C=payload['container']
    def reorder():
        groups={}
        for b in p:groups.setdefault(tuple(b['dimensions']),[]).append(b)
        for bs in groups.values():
            positions=sorted([b['position'][:] for b in bs],key=lambda v:v[0])
            for b,q in zip(sorted(bs,key=lambda b:b['item']),positions):b['position']=q
    reorder()
    for k in range(3):
        a=next((b for b in p if b['item']==0),None)
        if a and 2*a['position'][k]+a['dimensions'][k]>C[k]:
            for b in p:b['position'][k]=C[k]-b['position'][k]-b['dimensions'][k]
            if k==0:reorder()
    exact.validate_packing(payload,p)
    return p


def solve(data,time_limit=300,progress=None,resume=None,checkpoint=None,workers=1,seed=0,solver_log=None,export_only=False):
    started=time.perf_counter();deadline=started+time_limit
    payload=exact._validate_exact_input(data)
    if payload['allow_rotations']:raise ValueError('This benchmark model is fixed-orientation only')
    cp=exact._cp();upper=exact._volume_upper(payload)
    best=exact.greedy_packing(payload,min(deadline,started+min(2.,time_limit*.1)))
    lower=exact.validate_packing(payload,best)
    if resume is not None:
        assert resume['name']==payload['name'] and resume['rotations'] is False
        value=exact.validate_packing(payload,resume['packing'])
        assert value==resume['lower_bound']
        if value>lower:best=resume['packing'];lower=value
        upper=min(upper,int(resume['upper_bound']))
        assert lower<=upper
    initial=[dict(p) for p in best]
    events=[];stats={}; status='TIME_LIMIT'
    def emit(kind):
        e=dict(event=kind,elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper)
        events.append(e)
        if progress:progress(e)
        if checkpoint:checkpoint(dict(name=payload['name'],rotations=False,packing=best,lower_bound=lower,upper_bound=upper,elapsed=e['elapsed']))
    def finish():
        assert exact.validate_packing(payload,best)==lower<=upper
        return dict(name=payload['name'],status=status,lower_bound=lower,upper_bound=upper,
            seconds=time.perf_counter()-started,gap=(upper-lower)/max(1,lower),packing=best,
            initial_packing=initial,events=events,stats=stats,rotations=False)
    emit('incumbent');stats['heuristic_seconds']=time.perf_counter()-started
    if lower==upper:status='OPTIMAL';return finish()
    bound=exact.construct(payload,'full');model=cp.CpModel()
    items=payload['items'];C=payload['container'];n=len(items)
    x=[model.new_bool_var(f'x{i}') for i in range(n)]
    # Fixed orientations: exactly one bound variable per surviving item.
    assert len(bound.owners)==n and sorted(map(int,bound.owners))==list(range(n))
    for r in range(bound.A.shape[0]):
        lo,hi=bound.A.indptr[r:r+2];raw=bound.A.data[lo:hi];cap=int(bound.b[r]);coeff=list(map(int,raw))
        assert all(float(a)==v for a,v in zip(coeff,raw)) and float(cap)==bound.b[r]
        g=math.gcd(cap,*coeff)
        model.add(sum((a//g)*x[int(bound.owners[j])] for a,j in zip(coeff,bound.A.indices[lo:hi]))<=cap//g)
    pos=[[model.new_int_var(0,C[k]-items[i][0][k],f'p{i}_{k}') for k in range(3)] for i in range(n)]
    for i,j in itertools.combinations(range(n),2):
        sep=[]
        for k in range(3):
            for a,b in ((i,j),(j,i)):
                lit=model.new_bool_var(f's{a}_{b}_{k}')
                model.add(pos[a][k]+items[a][0][k]<=pos[b][k]).only_enforce_if(lit)
                sep.append(lit)
        model.add_bool_or(sep+[x[i].Not(),x[j].Not()])
        if tuple(items[i][0])==tuple(items[j][0]):
            model.add(pos[i][0]<=pos[j][0]).only_enforce_if([x[i],x[j]])
    if n:
        for k in range(3):model.add(2*pos[0][k]+items[0][0][k]<=C[k]).only_enforce_if(x[0])
    obj=sum(int(p)*x[i] for i,(_,p) in enumerate(items))
    model.maximize(obj);model.add(obj>=lower);model.add(obj<=upper)
    selected={p['item']:p for p in canonical(payload,best)}
    for i in range(n):
        model.add_hint(x[i],int(i in selected))
        if i in selected:
            for k in range(3):model.add_hint(pos[i][k],selected[i]['position'][k])
    stats['generated_bound_rows']=bound.A.shape[0];stats['build_seconds']=time.perf_counter()-started-stats['heuristic_seconds']
    if export_only:
        return model,payload,initial,lower,upper,stats
    emit('solve_started')
    remaining=deadline-time.perf_counter()
    if remaining<=0:return finish()
    def pack(reader):
        return [dict(item=i,position=[reader.value(v) for v in pos[i]],dimensions=list(items[i][0])) for i in range(n) if reader.value(x[i])]
    class Callback(cp.CpSolverSolutionCallback):
        def on_solution_callback(self):
            nonlocal lower,upper,best
            candidate=pack(self);v=exact.validate_packing(payload,candidate)
            upper=min(upper,math.ceil(self.best_objective_bound))
            if v>lower:best=candidate;lower=v;emit('incumbent')
    stats['model_sha256']=hashlib.sha256(str(model.proto).encode()).hexdigest()
    solver=cp.CpSolver();solver.parameters.num_workers=workers;solver.parameters.random_seed=seed;solver.parameters.max_time_in_seconds=time_limit
    if solver_log is not None:
        solver.parameters.log_search_progress=True
        solver.parameters.log_to_stdout=False
        solver.log_callback=solver_log
    cpu_started=time.process_time()
    st=solver.solve(model,Callback())
    if st in (cp.MODEL_INVALID,cp.INFEASIBLE):raise RuntimeError('Integrated model rejected known feasible incumbent: '+solver.status_name(st))
    if st in (cp.OPTIMAL,cp.FEASIBLE):
        candidate=pack(solver);v=exact.validate_packing(payload,candidate)
        if v>lower:best=candidate;lower=v
        upper=min(upper,math.ceil(solver.best_objective_bound))
    if st==cp.OPTIMAL:upper=lower;status='OPTIMAL'
    stats.update(branches=solver.num_branches,conflicts=solver.num_conflicts,solver_seconds=solver.wall_time,solver_cpu_seconds=time.process_time()-cpu_started,deterministic_time=solver.response_proto.deterministic_time,raw_status=solver.status_name(st))
    emit('finished');return finish()
