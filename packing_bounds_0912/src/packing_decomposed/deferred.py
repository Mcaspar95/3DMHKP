"""Certified finite-budget deferred-UNKNOWN search.

The master and deferred fixed selections partition all unresolved candidates.
An UNKNOWN permits only an exact-assignment exclusion. The global bound is the
maximum of the incumbent, remaining-master bound, and deferred profits.
Discovery alternates with profit-priority snapshot rounds: newcomers wait for
the next round. Oracle models are rebuilt per visit to bound native memory.
Slices double to a fixed cap; no eventual-resolution guarantee is asserted for
restarted, capped oracle calls. All unfinished selections retain their bounds.
"""
import math,time
from fractions import Fraction
import numpy as np
from .models import construct
from .exact import (_cp,_validate_exact_input,_volume_upper,greedy_packing,
                    validate_packing,packing_oracle)

def solve_deferred(instance,time_limit=30,stage='full',master_seconds=3,oracle_seconds=3,
                seed=0,progress=None,warm_start=None,oracle_backend='cp-sat',placement_limit=100000,
                core_seconds=0,core_trial_seconds=.5,core_budget_fraction=.2,queue_slice_max=60):
    """Logic-based Benders for 3DKP; finite limits return certified intervals.

    Bounds are generated once, then separated lazily at integer master solutions.
    The master retains orientation variables; the oracle may reorient the entire
    selection. An infeasible assumption core produces sum(x_i) <= |core|-1.
    CP-SAT decides the internal branch/search policy. No geometric heuristic
    failure or oracle UNKNOWN is treated as an infeasibility proof.
    """
    for value in (time_limit,master_seconds,oracle_seconds):
        if not math.isfinite(value) or value<=0:raise ValueError('Time budgets must be positive and finite')
    if stage not in ('volume','baseline','floor_mixed','rounding_mixed','data_mixed','full'):
        raise ValueError('Unsupported exact master stage')
    if oracle_backend not in ('cp-sat','scip-auto','scip-placement','scip-position','gurobi-auto','gurobi-placement','gurobi-position'):
        raise ValueError('Unknown oracle backend')
    if type(placement_limit) is not int or placement_limit<1:
        raise ValueError('placement_limit must be a positive integer')
    if not math.isfinite(core_seconds) or core_seconds<0:raise ValueError('Invalid core budget')
    if not math.isfinite(core_trial_seconds) or core_trial_seconds<=0:raise ValueError('Invalid core trial budget')
    if not math.isfinite(core_budget_fraction) or not 0<=core_budget_fraction<=1:raise ValueError('Invalid core budget fraction')
    if core_seconds and not oracle_backend.startswith('gurobi-'):raise ValueError('Core reduction requires a Gurobi oracle')
    if not math.isfinite(queue_slice_max) or queue_slice_max<=0:raise ValueError('Invalid queue slice cap')
    cp=_cp();started=time.perf_counter();deadline=started+time_limit
    payload=_validate_exact_input(instance);upper=_volume_upper(payload)
    best=greedy_packing(payload,min(deadline,started+min(2.,time_limit*.1)))
    lower=validate_packing(payload,best)
    if warm_start is not None:
        value=validate_packing(payload,warm_start)
        if value>lower:best,lower=warm_start,value
    stats=dict(master_solves=0,oracle_calls=0,oracle_unknown=0,infeasibility_cuts=0,
               generated_bound_rows=0,active_bound_rows=0,master_seconds=0.,oracle_seconds=0.,
               heuristic_seconds=time.perf_counter()-started,build_seconds=0.,
               core_reduction_seconds=0.,core_reduction_calls=0,core_reduction_trials=0,
               core_items_removed=0,core_incumbent_improvements=0)
    queue={};round_keys=[];master_upper=upper;master_empty=False;discover=True
    exclusions=[];resolved=[]
    stats.update(queue_admissions=0,queue_revisits=0,queue_peak=0)
    def refresh():
        nonlocal upper
        upper=max(lower,master_upper,max((e['profit'] for e in queue.values()),default=lower))
    def prune():
        for key,e in list(queue.items()):
            core=next((c['items'] for c in cuts if set(c['items'])<=set(key)),None)
            if e['profit']<=lower or core is not None:
                resolved.append(dict(items=list(key),reason='incumbent' if e['profit']<=lower else 'proven_core',core=core))
                del queue[key]
        refresh()
    events=[];cuts=[];termination='TIME_LIMIT';known=[best];oracle_checks=[]
    def emit(kind,**kwargs):
        refresh()
        event=dict(event=kind,elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper,**kwargs)
        events.append(event)
        if progress:progress(event)
    def finish(status):
        prune()
        value=validate_packing(payload,best)
        if value!=lower or lower>upper:raise RuntimeError('Invalid incumbent or bound interval')
        return dict(name=payload['name'],status=status,lower_bound=lower,upper_bound=upper,
                    gap=(upper-lower)/max(1,lower),packing=best,item_ids=payload['item_ids'],
                    excluded=payload['excluded'],rotations=payload['allow_rotations'],stage=stage,
                    seconds=time.perf_counter()-started,time_limit=time_limit,seed=seed,
                    stats=stats,cuts=cuts,events=events,oracle_backend=oracle_backend,
                    oracle_checks=oracle_checks,placement_limit=placement_limit,
                    core_reduction=dict(per_core_seconds=core_seconds,trial_seconds=core_trial_seconds,
                                        total_budget_fraction=core_budget_fraction,remaining_time_fraction=.1),
                    proof=f'integer CP-SAT master; {oracle_backend} oracle; integer coordinate validation',
                    search='deferred UNKNOWN; alternating discovery and profit-priority fair rounds',
                    queue_policy=dict(slice_max=queue_slice_max,initial_slice=oracle_seconds,session_retention='rebuild on each visit'),
                    partition=dict(master_upper_bound=master_upper,master_empty=master_empty,
                        deferred=[dict(items=list(k),**e) for k,e in queue.items()],
                        exact_exclusions=exclusions,resolved=resolved))
    emit('incumbent')
    if upper==lower:return finish('OPTIMAL')
    if time.perf_counter()>=deadline:return finish('TIME_LIMIT')
    build_started=time.perf_counter()
    # Volume-only uses one variable per item; other stages have orientations.
    bound=construct(payload,stage)
    stats['build_seconds']=time.perf_counter()-build_started
    stats['generated_bound_rows']=bound.A.shape[0]
    if time.perf_counter()>=deadline:return finish('TIME_LIMIT_BUILD')
    model=cp.CpModel();y=[model.new_bool_var(f'y{j}') for j in range(len(bound.profits))]
    x=[model.new_bool_var(f'x{i}') for i in range(len(payload['items']))]
    for i in range(len(x)):
        model.add(x[i]==sum(y[j] for j in np.flatnonzero(bound.owners==i)))
    obj=sum(int(p)*x[i] for i,(_,p) in enumerate(payload['items']))
    model.maximize(obj);model.add(obj>=lower+1)
    active=set()
    def add_row(r):
        if r in active:return
        start,end=bound.A.indptr[r:r+2]
        indices=bound.A.indices[start:end];raw=bound.A.data[start:end]
        cap=int(bound.b[r]);coeff=[int(v) for v in raw]
        if float(cap)!=bound.b[r] or any(float(a)!=v for a,v in zip(coeff,raw)):
            raise ValueError('Nonintegral bound row cannot be used for exact master')
        g=math.gcd(cap,*coeff);cap//=g;coeff=[a//g for a in coeff]
        if sum(abs(a) for a in coeff)>2**60:
            raise ValueError('Bound row activity exceeds supported exact-master range')
        model.add(sum(a*y[int(j)] for a,j in zip(coeff,indices))<=cap)
        active.add(r);stats['active_bound_rows']=len(active)
    add_row(0)
    # Group rows already represented by x == sum(y). Pair cuts are inexpensive.
    for r in range(1,bound.A.shape[0]):
        lo,hi=bound.A.indptr[r:r+2]
        if hi-lo<=2 and bound.b[r]==1 and np.all(bound.A.data[lo:hi]==1):add_row(r)
    master_budget=master_seconds
    while time.perf_counter()<deadline:
        prune()
        if upper==lower:return finish('OPTIMAL')
        eligible=[k for k,e in queue.items() if not e['exhausted']]
        if master_empty and not eligible:
            return finish('ORACLE_RESOURCE_LIMIT' if queue else 'OPTIMAL')
        if not master_empty and (discover or not eligible):
            discover=False
            solver=cp.CpSolver();solver.parameters.max_time_in_seconds=max(.001,min(master_budget,queue_slice_max,deadline-time.perf_counter()))
            solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
            t=time.perf_counter();status=solver.solve(model)
            stats['master_seconds']+=time.perf_counter()-t;stats['master_solves']+=1
            if status==cp.MODEL_INVALID:raise RuntimeError('Invalid master model: '+solver.solution_info())
            if status==cp.INFEASIBLE:
                master_empty=True;master_upper=0;emit('master_exhausted');continue
            if status not in (cp.OPTIMAL,cp.FEASIBLE):
                # CP-SAT can report a default zero bound before initial propagation;
                # never use the response's objective bound without a feasible solution.
                master_budget*=2;emit('master_unknown');continue
            master_budget=master_seconds
            master_upper=min(master_upper,math.ceil(solver.best_objective_bound));refresh()
            chosen=[i for i,v in enumerate(x) if solver.value(v)]
            selection_value=sum(int(payload['items'][i][1]) for i in chosen)
            yy=[int(solver.value(v)) for v in y]
            # Python-int accumulation prevents overflow or tolerance-based acceptance.
            violated=[]
            for r in range(bound.A.shape[0]):
                lo,hi=bound.A.indptr[r:r+2]
                excess=sum(int(a)*yy[int(j)] for a,j in zip(bound.A.data[lo:hi],bound.A.indices[lo:hi]))-int(bound.b[r])
                if excess>0:
                    if r in active:raise RuntimeError('Master violates an active integer row')
                    violated.append((Fraction(excess,int(bound.b[r])),r))
            if violated:
                for _,r in sorted(violated,reverse=True)[:128]:add_row(r)
                emit('bound_rows',added=min(128,len(violated)));continue
            key=tuple(chosen)
            if key in queue:raise RuntimeError('Exact exclusion failed')
            model.add_bool_or([x[i].Not() if i in key else x[i] for i in range(len(x))])
            exclusions.append(chosen[:])
            queue[key]=dict(profit=selection_value,visits=0,exhausted=False)
            stats['queue_admissions']+=1;stats['queue_peak']=max(stats['queue_peak'],len(queue))
            emit('queue_admission',items=len(chosen),selection_profit=selection_value)
        else:
            discover=True
            round_keys=[k for k in round_keys if k in queue and not queue[k]['exhausted']]
            if not round_keys:
                round_keys=sorted(eligible,key=lambda k:(-queue[k]['profit'],k))
            key=round_keys.pop(0);chosen=list(key);selection_value=queue[key]['profit']
            stats['queue_revisits']+=1
        entry=queue[key]
        # Subsets of an already validated packing need no geometric solve.
        cached=next(([p for p in pack if p['item'] in chosen] for pack in known
                     if set(chosen)<={p['item'] for p in pack}),None)
        oracle={'status':'FEASIBLE','packing':cached,'core':[]} if cached is not None else None
        budget=min(queue_slice_max,oracle_seconds*2**min(entry['visits'],20))
        entry['visits']+=1
        session=None
        try:
            while oracle is None or oracle['status']=='UNKNOWN':
                if time.perf_counter()>=deadline:break
                t=time.perf_counter();visit_deadline=min(deadline,t+budget)
                if oracle_backend=='cp-sat':
                    oracle=packing_oracle(payload,chosen,min(budget,deadline-t),seed,hints=best)
                else:
                    if session is None:
                        if oracle_backend.startswith('gurobi-'):
                            from .gurobi_oracle import GurobiOracle
                            session=GurobiOracle(payload,chosen,seed,oracle_backend,placement_limit)
                        else:
                            from .scip_oracle import SCIPOracle
                            session=SCIPOracle(payload,chosen,seed,oracle_backend,placement_limit)
                    oracle=session.run(max(0,visit_deadline-time.perf_counter()))
                stats['oracle_seconds']+=time.perf_counter()-t;stats['oracle_calls']+=1
                if oracle['status']=='UNKNOWN':
                    stats['oracle_unknown']+=1;emit('oracle_unknown',items=len(chosen));budget*=2
                break  # One bounded visit; UNKNOWN is deferred, never cut.
        finally:
            if session is not None:
                oracle_checks.append(dict(items=chosen,status=oracle['status'] if oracle else 'UNKNOWN',**session.meta))
                session.close()
        if oracle is None or oracle['status']=='UNKNOWN':
            entry['exhausted']=bool(oracle and oracle.get('exhausted'));emit('queue_deferred',selection_profit=selection_value)
            continue
        del queue[key]
        resolved.append(dict(items=chosen[:],reason=oracle['status']))
        if oracle['status']=='FEASIBLE':
            packing=oracle['packing'];value=validate_packing(payload,packing,chosen)
            if value!=selection_value:raise RuntimeError('Oracle objective mismatch')
            known.append(packing)
            if value>lower:
                best,lower=packing,value;model.add(obj>=lower+1);emit('incumbent')
            prune()
            if lower==upper:return finish('OPTIMAL')
        else:
            core=oracle['core']
            if not core or not set(core)<=set(chosen):raise RuntimeError('Invalid infeasibility core')
            reduction=None
            allowance=min(core_seconds,.1*max(0,deadline-time.perf_counter()),
                          max(0,time_limit*core_budget_fraction-stats['core_reduction_seconds']))
            if allowance>0:
                from .gurobi_oracle import reduce_infeasible_core
                reduction=reduce_infeasible_core(payload,core,allowance,core_trial_seconds,
                                                seed,oracle_backend,placement_limit)
                stats['core_reduction_seconds']+=reduction['seconds']
                stats['core_reduction_calls']+=1
                stats['core_reduction_trials']+=len(reduction['trials'])
                stats['core_items_removed']+=len(core)-len(reduction['core'])
                core=reduction['core']
                if not core or not set(core)<=set(chosen):raise RuntimeError('Invalid reduced core')
                for trial in reduction['trials']:
                    if trial['status']=='FEASIBLE':
                        pack=trial['packing'];value=validate_packing(payload,pack,trial['items'])
                        known.append(pack)
                        if value>lower:
                            best,lower=pack,value;model.add(obj>=lower+1)
                            stats['core_incumbent_improvements']+=1
                            emit('incumbent',source='core_reduction')
            model.add(sum(x[i] for i in core)<=len(core)-1)
            cut=dict(items=core,selection=chosen,proof=oracle['proof'])
            if reduction is not None:cut['reduction']=reduction
            cuts.append(cut)
            stats['infeasibility_cuts']+=1;emit('infeasibility_cut',items=len(core),selection_items=len(chosen))
            prune()
            if lower==upper:return finish('OPTIMAL')
    return finish(termination)
