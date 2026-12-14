"""Fixed-orientation integrated MIP, shared mathematical model for SCIP/Gurobi."""
import itertools,math,time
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

def solve(data,backend,time_limit=300,progress=None):
    start=time.perf_counter();deadline=start+time_limit
    payload=exact._validate_exact_input(data);assert not payload['allow_rotations']
    upper=exact._volume_upper(payload);best=exact.greedy_packing(payload,min(deadline,start+min(2.,time_limit*.1)))
    initial=best;lower=exact.validate_packing(payload,best);events=[];stats={}
    def emit(kind,elapsed=None):
        e=dict(event=kind,elapsed=time.perf_counter()-start if elapsed is None else elapsed,lower_bound=lower,upper_bound=upper)
        events.append(e)
        if progress:progress(e)
    def finish(status):
        assert exact.validate_packing(payload,best)==lower<=upper
        return dict(name=payload['name'],method=backend,status=status,lower_bound=lower,upper_bound=upper,gap=(upper-lower)/max(1,lower),packing=best,initial_packing=initial,seconds=time.perf_counter()-start,events=events,stats=stats,rotations=False)
    emit('incumbent');stats['heuristic_seconds']=time.perf_counter()-start
    if lower==upper:return finish('OPTIMAL')
    bound=exact.construct(payload,'full');items=payload['items'];C=payload['container'];n=len(items)
    if backend=='gurobi':
        import gurobipy as gp
        m=gp.Model();m.Params.OutputFlag=0;m.Params.Threads=1;m.Params.Seed=0;m.Params.MIPGap=0;m.Params.MIPGapAbs=0
        m.Params.FeasibilityTol=1e-9;m.Params.IntFeasTol=1e-9
        add=lambda name,typ,lb,ub:m.addVar(name=name,vtype=typ,lb=lb,ub=ub)
        cons=m.addConstr
        ind=lambda b,e:m.addGenConstrIndicator(b,True,e)
        summ=gp.quicksum
    else:
        from pyscipopt import Model,quicksum
        m=Model();m.hideOutput();m.setIntParam('parallel/maxnthreads',1);m.setIntParam('lp/threads',1)
        m.setIntParam('randomization/randomseedshift',0);m.setRealParam('limits/gap',0);m.setRealParam('limits/absgap',0);m.setRealParam('numerics/feastol',1e-9)
        add=lambda name,typ,lb,ub:m.addVar(name=name,vtype=typ,lb=lb,ub=ub)
        cons=m.addCons
        ind=lambda b,e:m.addConsIndicator(e,binvar=b)
        summ=quicksum
    x=[add(f'x{i}','B',0,1) for i in range(n)]
    q=[[add(f'q{i}_{k}','I',0,C[k]-items[i][0][k]) for k in range(3)] for i in range(n)]
    assert len(bound.owners)==n and sorted(map(int,bound.owners))==list(range(n))
    for r in range(bound.A.shape[0]):
        lo,hi=bound.A.indptr[r:r+2];raw=bound.A.data[lo:hi];a=list(map(int,raw));cap=int(bound.b[r]);assert all(float(v)==w for v,w in zip(a,raw)) and cap==bound.b[r]
        g=math.gcd(cap,*a);cons(summ((v//g)*x[int(bound.owners[j])] for v,j in zip(a,bound.A.indices[lo:hi]))<=cap//g)
    seps={};boths={}
    for i,j in itertools.combinations(range(n),2):
        bs=[]
        for k in range(3):
            for a,b in [(i,j),(j,i)]:
                z=add(f's{a}_{b}_{k}','B',0,1);seps[a,b,k]=z;bs.append(z);ind(z,q[a][k]+items[a][0][k]<=q[b][k])
        cons(summ(bs)>=x[i]+x[j]-1)
        if tuple(items[i][0])==tuple(items[j][0]):
            both=add(f'both{i}_{j}','B',0,1);boths[i,j]=both
            cons(both<=x[i]);cons(both<=x[j]);cons(both>=x[i]+x[j]-1);ind(both,q[i][0]-q[j][0]<=0)
    if n:
        for k in range(3):ind(x[0],2*q[0][k]+items[0][0][k]<=C[k])
    obj=summ(int(p)*x[i] for i,(_,p) in enumerate(items));cons(obj>=lower);cons(obj<=upper)
    if backend=='gurobi':m.setObjective(obj,gp.GRB.MAXIMIZE)
    else:m.setObjective(obj,'maximize')
    # Equivalent geometric incumbent, reordered/reflected to obey symmetry.
    warm=canonical(payload,best);by={b['item']:b for b in warm};values=[]
    for i in range(n):
        values.append((x[i],int(i in by)))
        for k in range(3):values.append((q[i][k],by[i]['position'][k] if i in by else 0))
    for (a,b,k),z in seps.items():values.append((z,int(a in by and b in by and by[a]['position'][k]+items[a][0][k]<=by[b]['position'][k])))
    for (i,j),z in boths.items():values.append((z,int(i in by and j in by)))
    if backend=='gurobi':
        for v,val in values:v.Start=val
    else:
        sol=m.createPartialSol()
        for v,val in values:m.setSolVal(sol,v,val)
        stats['warm_start_stored']=m.addSol(sol)
    stats['bound_rows']=bound.A.shape[0];stats['build_seconds']=time.perf_counter()-start-stats['heuristic_seconds']
    def packing(get):
        def integer(v):
            a=float(get(v));b=round(a)
            if abs(a-b)>1e-5:raise ValueError('Nonintegral solver solution')
            return b
        return [dict(item=i,dimensions=list(items[i][0]),position=[integer(v) for v in q[i]]) for i in range(n) if integer(x[i])]
    emit('solve_started');remaining=deadline-time.perf_counter()
    if remaining<=0:return finish('TIME_LIMIT_BUILD')
    if backend=='gurobi':
        m.Params.TimeLimit=remaining
        errors=[]
        def cb(model,where):
            nonlocal best,lower
            if where==gp.GRB.Callback.MIPSOL:
                try:
                    candidate=packing(model.cbGetSolution);v=exact.validate_packing(payload,candidate)
                    if v>lower:lower=v;best=candidate;emit('incumbent')
                except Exception as e:errors.append(repr(e));model.terminate()
        m.optimize(cb)
        if errors:raise RuntimeError(errors)
        status=str(m.Status);optimal=m.Status==gp.GRB.OPTIMAL;raw=float(m.ObjBound)
        if m.SolCount:
            candidate=packing(lambda v:v.X);v=exact.validate_packing(payload,candidate)
            if v>lower:best=candidate;lower=v;emit('incumbent')
        stats.update(nodes=m.NodeCount,solver_seconds=m.Runtime,raw_upper_bound=raw,backend_status=status)
    else:
        from pyscipopt import Eventhdlr,SCIP_EVENTTYPE
        errors=[]
        class Events(Eventhdlr):
            def eventinit(self):self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND,self)
            def eventexit(self):self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND,self)
            def eventexec(self,event):
                nonlocal best,lower
                try:
                    sol=self.model.getBestSol()
                    if sol is not None:
                        candidate=packing(lambda v:self.model.getSolVal(sol,v));v=exact.validate_packing(payload,candidate)
                        if v>lower:lower=v;best=candidate;emit('incumbent')
                except Exception as e:errors.append(repr(e));self.model.interruptSolve()
        m.includeEventhdlr(Events(),'incumbents','Record independently validated incumbents');m.setRealParam('limits/time',remaining);m.optimize()
        if errors:raise RuntimeError(errors)
        status=str(m.getStatus());optimal=status=='optimal';raw=float(m.getDualbound())
        sol=m.getBestSol()
        if sol is not None:
            candidate=packing(lambda v:m.getSolVal(sol,v));v=exact.validate_packing(payload,candidate)
            if v>lower:best=candidate;lower=v;emit('incumbent')
        stats.update(nodes=m.getNNodes(),solver_seconds=m.getSolvingTime(),raw_upper_bound=raw,backend_status=status)
    if status in ['infeasible','unbounded','inforunbd','3','4','5']:raise RuntimeError('Solver contradicted feasible bounded model: '+status)
    if math.isfinite(raw):upper=min(upper,math.ceil(raw))
    if optimal:upper=lower
    emit('finished')
    return finish('OPTIMAL' if optimal else 'TIME_LIMIT')
