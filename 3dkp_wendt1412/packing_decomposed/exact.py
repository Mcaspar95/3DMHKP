"""Exact integer 3DKP via a bound-stack master and geometric feasibility cuts.

CP-SAT is used for the integer master; geometry can use CP-SAT, SCIP or Gurobi. UNKNOWN never yields
an infeasibility cut. All reported incumbents are checked independently using
integer coordinate arithmetic. This module has no GUI/project dependencies.
"""
import itertools
import math
import time
from fractions import Fraction
import numpy as np
from .api import prepare
from .models import construct as _legacy_construct
from types import SimpleNamespace


def construct(payload,stage,deadline=None):
    if stage!='enhanced':return _legacy_construct(payload,stage)
    from packing_bound_stack import build
    from native_packing_bounds import orientations_for_model
    p,A,b,meta=build(payload['container'],payload['items'],payload['allow_rotations'],'enhanced',deadline=deadline)
    owners,dims=orientations_for_model(payload['container'],payload['items'],payload['allow_rotations'])
    return SimpleNamespace(profits=p,A=A,b=b,owners=owners,orientations=dims,metadata=meta)


def _cp():
    try:
        from ortools.sat.python import cp_model
        return cp_model
    except ImportError as exc:
        raise RuntimeError('Install the exact extra: pip install "orthogonal-packing-bounds[exact]"') from exc


def orientations(a,C,rotate):
    return sorted(o for o in (set(itertools.permutations(a)) if rotate else {tuple(a)})
                  if all(s<=c for s,c in zip(o,C)))


def validate_packing(payload,placements,selected=None):
    """Independent integer validation; returns the exact total profit."""
    C=payload['container'];seen=set();profit=0
    for p in placements:
        i=p['item'];pos=p['position'];dims=p['dimensions']
        if type(i) is not int or not 0<=i<len(payload['items']) or i in seen:
            raise ValueError('Unknown or duplicated packed item')
        if len(pos)!=3 or len(dims)!=3 or any(type(v) is not int for v in [*pos,*dims]):
            raise ValueError('Packing requires integer 3D coordinates and dimensions')
        a,value=payload['items'][i]
        if tuple(dims) not in orientations(a,C,payload['allow_rotations']):
            raise ValueError('Invalid item orientation')
        if any(x<0 or x+s>c for x,s,c in zip(pos,dims,C)):
            raise ValueError('Item outside container')
        seen.add(i);profit+=int(value)
    for p,q in itertools.combinations(placements,2):
        if not any(p['position'][k]+p['dimensions'][k]<=q['position'][k] or
                   q['position'][k]+q['dimensions'][k]<=p['position'][k] for k in range(3)):
            raise ValueError('Overlapping items')
    if selected is not None and seen!=set(selected):raise ValueError('Packing/selection mismatch')
    return profit


def _volume_upper(payload):
    remaining=math.prod(payload['container']);value=Fraction(0)
    ranked=sorted(((math.prod(a),int(p)) for a,p in payload['items']),
                  key=lambda z:Fraction(z[1],z[0]),reverse=True)
    for volume,profit in ranked:
        take=min(volume,remaining);value+=Fraction(profit*take,volume);remaining-=take
        if not remaining:break
    return value.numerator//value.denominator


def greedy_packing(payload,deadline):
    """Three maximal-empty-space orders; only independently validated layouts count."""
    C=payload['container'];items=payload['items'];rotate=payload['allow_rotations']
    choices=[orientations(a,C,rotate) for a,_ in items]
    best=[];best_value=0
    # Always provide a cheap nonempty seed when a profitable item fits.
    if items:
        i=max(range(len(items)),key=lambda i:items[i][1])
        best=[dict(item=i,position=[0,0,0],dimensions=list(choices[i][0]))]
        best_value=validate_packing(payload,best)
    keys=[lambda i:(items[i][1]/math.prod(items[i][0]),items[i][1]),
          lambda i:(items[i][1],math.prod(items[i][0])),
          lambda i:(math.prod(items[i][0]),items[i][1])]
    for key in keys:
        spaces=[((0,0,0),C)];packed=[]
        for i in sorted(range(len(items)),key=key,reverse=True):
            if time.perf_counter()>=deadline:break
            if items[i][1]==0:continue
            options=[]
            for pos,extent in spaces:
                for dims in choices[i]:
                    if all(a<=b for a,b in zip(dims,extent)):
                        options.append(((math.prod(extent)-math.prod(dims),pos[2],pos[1],pos[0]),pos,dims))
            if not options:continue
            _,pos,dims=min(options)
            packed.append(dict(item=i,position=list(pos),dimensions=list(dims)))
            end=tuple(x+s for x,s in zip(pos,dims));new=[]
            for origin,extent in spaces:
                high=tuple(x+s for x,s in zip(origin,extent))
                if any(end[k]<=origin[k] or high[k]<=pos[k] for k in range(3)):
                    new.append((origin,extent));continue
                for k in range(3):
                    if pos[k]>origin[k]:
                        size=list(extent);size[k]=pos[k]-origin[k];new.append((origin,tuple(size)))
                    if end[k]<high[k]:
                        low=list(origin);size=list(extent);low[k]=end[k];size[k]=high[k]-end[k]
                        new.append((tuple(low),tuple(size)))
            # Retain a finite subset if fragmentation grows: heuristic only.
            spaces=sorted(set(new),key=lambda z:math.prod(z[1]),reverse=True)[:500]
        value=validate_packing(payload,packed)
        if value>best_value:best,best_value=packed,value
        if time.perf_counter()>=deadline:break
    return best


# Shared optimized geometric oracle. UNKNOWN never produces a no-good.
from packing_cp_oracle import packing_oracle


def _validate_exact_input(instance):
    payload=prepare(instance)
    if len(payload['container'])!=3:raise ValueError('Exact solver currently supports 3D only')
    # Check raw profits too: do not silently accept nonintegral excluded items.
    if any(not float(item['profit']).is_integer() for item in instance['items']):
        raise ValueError('Exact solver requires integral profits; no rounding is performed')
    return payload


def _shape_groups(payload):
    groups={}
    for i,(dims,profit) in enumerate(payload['items']):
        shape=tuple(sorted(dims)) if payload['allow_rotations'] else tuple(dims)
        groups.setdefault(shape,[]).append(i)
    for ids in groups.values():ids.sort(key=lambda i:(-payload['items'][i][1],i))
    return groups


def _cached_selection(payload,selected,known):
    groups=_shape_groups(payload);wanted=set(selected)
    for packing in known:
        available={shape:[p for p in packing if p['item'] in ids] for shape,ids in groups.items()}
        if any(len([i for i in ids if i in wanted])>len(available[shape]) for shape,ids in groups.items()):continue
        result=[]
        for shape,ids in groups.items():
            target=[i for i in ids if i in wanted]
            for i,p in zip(target,available[shape]):
                result.append(dict(item=i,position=p['position'][:],dimensions=p['dimensions'][:]))
        validate_packing(payload,result,selected)
        return result
    return None


def solve_exact(instance,time_limit=30,stage='full',master_seconds=3,oracle_seconds=3,
                seed=0,progress=None,warm_start=None,oracle_backend='cp-sat',placement_limit=100000,
                core_seconds=0,core_trial_seconds=.5,core_budget_fraction=.2,
                oracle_large_placement_strategy="mim"):
    """Logic-based Benders for 3DKP; finite limits return certified intervals.

    Bounds are generated once, then separated lazily at integer master solutions.
    The master retains orientation variables; the oracle may reorient the entire
    selection. An infeasible assumption core produces sum(x_i) <= |core|-1.
    oracle_large_placement_strategy='bar' opts into the two-axis placement
    oracle when complete 3D placements exceed their guard; 'mim' is the default.
    CP-SAT decides the internal branch/search policy. No geometric heuristic
    failure or oracle UNKNOWN is treated as an infeasibility proof.
    """
    if oracle_large_placement_strategy not in ('mim','bar'):
        raise ValueError('oracle_large_placement_strategy must be mim or bar')
    if oracle_large_placement_strategy != 'mim' and oracle_backend != 'cp-sat':
        raise ValueError('Bar placement strategy requires the cp-sat oracle')
    for value in (time_limit,master_seconds,oracle_seconds):
        if not math.isfinite(value) or value<=0:raise ValueError('Time budgets must be positive and finite')
    if stage not in ('volume','baseline','floor_mixed','rounding_mixed','data_mixed','full','enhanced'):
        raise ValueError('Unsupported exact master stage')
    if oracle_backend not in ('cp-sat','scip-auto','scip-placement','scip-position','gurobi-auto','gurobi-placement','gurobi-position'):
        raise ValueError('Unknown oracle backend')
    if type(placement_limit) is not int or placement_limit<1:
        raise ValueError('placement_limit must be a positive integer')
    if not math.isfinite(core_seconds) or core_seconds<0:raise ValueError('Invalid core budget')
    if not math.isfinite(core_trial_seconds) or core_trial_seconds<=0:raise ValueError('Invalid core trial budget')
    if not math.isfinite(core_budget_fraction) or not 0<=core_budget_fraction<=1:raise ValueError('Invalid core budget fraction')
    if core_seconds and not oracle_backend.startswith('gurobi-'):raise ValueError('Core reduction requires a Gurobi oracle')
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
    events=[];cuts=[];termination='TIME_LIMIT';known=[best];oracle_checks=[]
    def emit(kind,**kwargs):
        event=dict(event=kind,elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper,**kwargs)
        events.append(event)
        if progress:progress(event)
    def finish(status):
        value=validate_packing(payload,best)
        if value!=lower or lower>upper:raise RuntimeError('Invalid incumbent or bound interval')
        return dict(name=payload['name'],status=status,lower_bound=lower,upper_bound=upper,
                    gap=(upper-lower)/max(1,lower),packing=best,item_ids=payload['item_ids'],
                    excluded=payload['excluded'],rotations=payload['allow_rotations'],stage=stage,
                    seconds=time.perf_counter()-started,time_limit=time_limit,seed=seed,
                    stats=stats,cuts=cuts,events=events,oracle_backend=oracle_backend,
                    oracle_large_placement_strategy=oracle_large_placement_strategy,
                    oracle_checks=oracle_checks,placement_limit=placement_limit,
                    core_reduction=dict(per_core_seconds=core_seconds,trial_seconds=core_trial_seconds,
                                        total_budget_fraction=core_budget_fraction,remaining_time_fraction=.1),
                    proof=f'integer CP-SAT master; {oracle_backend} oracle; integer coordinate validation',
                    search='iterative logic-based Benders; CP-SAT automatic search, one worker per solve')
    emit('incumbent')
    if upper==lower:return finish('OPTIMAL')
    if time.perf_counter()>=deadline:return finish('TIME_LIMIT')
    build_started=time.perf_counter()
    # Volume-only uses one variable per item; other stages have orientations.
    bound=construct(payload,stage,deadline=deadline)
    stats['build_seconds']=time.perf_counter()-build_started
    stats['generated_bound_rows']=bound.A.shape[0]
    stats['bound_metadata']=bound.metadata
    if 'candidates' in bound.metadata:
        cap=Fraction(*bound.metadata['candidates']['exact_lp_upper'])
        upper=min(upper,cap.numerator//cap.denominator)
        if upper<lower:raise RuntimeError('Root certificate rejects validated incumbent')
        emit('root_bound')
        if upper==lower:return finish('OPTIMAL')
    if time.perf_counter()>=deadline:return finish('TIME_LIMIT_BUILD')
    model=cp.CpModel();y=[model.new_bool_var(f'y{j}') for j in range(len(bound.profits))]
    x=[model.new_bool_var(f'x{i}') for i in range(len(payload['items']))]
    for i in range(len(x)):
        model.add(x[i]==sum(y[j] for j in np.flatnonzero(bound.owners==i)))
    # For interchangeable physical boxes an optimal selection can take the
    # most profitable copies first, and sort their orientations by label.
    shape_groups=_shape_groups(payload)
    orientation_rank=[]
    for i in range(len(x)):
        js=list(map(int,np.flatnonzero(bound.owners==i)))
        orientation_rank.append(sum(k*y[j] for k,j in enumerate(js)))
    for ids in shape_groups.values():
        for i,j in zip(ids,ids[1:]):
            model.add(x[j]<=x[i])
            model.add(orientation_rank[i]<=orientation_rank[j]).only_enforce_if(x[j])
    stats['physical_shape_groups']=len(shape_groups)
    obj=sum(int(p)*x[i] for i,(_,p) in enumerate(payload['items']))
    model.maximize(obj);model.add(obj>=lower+1);model.add(obj<=upper)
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
        solver=cp.CpSolver();solver.parameters.max_time_in_seconds=max(.001,min(master_budget,deadline-time.perf_counter()))
        solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
        t=time.perf_counter();status=solver.solve(model)
        stats['master_seconds']+=time.perf_counter()-t;stats['master_solves']+=1
        if status==cp.MODEL_INVALID:raise RuntimeError('Invalid master model: '+solver.solution_info())
        if status==cp.INFEASIBLE:
            upper=lower;emit('proof',reason='No solution can improve incumbent');return finish('OPTIMAL')
        if status not in (cp.OPTIMAL,cp.FEASIBLE):
            # CP-SAT can report a default zero bound before initial propagation;
            # never use the response's objective bound without a feasible solution.
            master_budget*=2;emit('master_unknown');continue
        master_budget=master_seconds
        upper=min(upper,math.ceil(solver.best_objective_bound))
        if upper<lower:raise RuntimeError('Master upper bound contradicts validated incumbent')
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
        # Subsets of an already validated packing need no geometric solve.
        cached=_cached_selection(payload,chosen,known)
        oracle={'status':'FEASIBLE','packing':cached,'core':[]} if cached is not None else None
        budget=oracle_seconds
        session=None
        try:
            while oracle is None or oracle['status']=='UNKNOWN':
                if time.perf_counter()>=deadline:break
                t=time.perf_counter()
                if oracle_backend=='cp-sat':
                    oracle=packing_oracle(payload,chosen,max(0,deadline-t),seed,hints=best,large_placement_strategy=oracle_large_placement_strategy)
                    oracle_checks.append(dict(items=chosen,**{k:v for k,v in oracle.items() if k not in ('packing','core')}))
                else:
                    if session is None:
                        if oracle_backend.startswith('gurobi-'):
                            from .gurobi_oracle import GurobiOracle
                            session=GurobiOracle(payload,chosen,seed,oracle_backend,placement_limit)
                        else:
                            from .scip_oracle import SCIPOracle
                            session=SCIPOracle(payload,chosen,seed,oracle_backend,placement_limit)
                    oracle=session.run(max(0,min(budget,deadline-time.perf_counter())))
                stats['oracle_seconds']+=time.perf_counter()-t;stats['oracle_calls']+=1
                if oracle['status']=='UNKNOWN':
                    stats['oracle_unknown']+=1;emit('oracle_unknown',items=len(chosen));budget*=2
                    if oracle.get('exhausted'):break
        finally:
            if session is not None:
                oracle_checks.append(dict(items=chosen,status=oracle['status'] if oracle else 'UNKNOWN',**session.meta))
                session.close()
        if oracle is not None and oracle.get('incumbent'):
            candidate=oracle['incumbent'];value=validate_packing(payload,candidate)
            if value>lower:
                best,lower=candidate,value;known.append(candidate)
                model.add(obj>=lower+1);emit('incumbent',source='validated oracle partial packing')
            if lower==upper:return finish('OPTIMAL')
        if oracle is None or oracle['status']=='UNKNOWN':
            termination='ORACLE_RESOURCE_LIMIT' if oracle and oracle.get('exhausted') else 'TIME_LIMIT_ORACLE_UNKNOWN';break
        if oracle['status']=='FEASIBLE':
            packing=oracle['packing'];value=validate_packing(payload,packing,chosen)
            if value!=selection_value:raise RuntimeError('Oracle objective mismatch')
            known.append(packing)
            if value>lower:
                best,lower=packing,value;model.add(obj>=lower+1);emit('incumbent')
            if lower==upper:return finish('OPTIMAL')
        else:
            raw_core=list(oracle['core'])
            raw_set=set(raw_core)
            core=[i for ids in shape_groups.values() for i in ids[:sum(j in raw_set for j in ids)]]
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
            cut=dict(items=core,selection=chosen,proof=oracle['proof'],oracle_core=raw_core,core_mapping='physical-shape permutation')
            if reduction is not None:cut['reduction']=reduction
            cuts.append(cut)
            stats['infeasibility_cuts']+=1;emit('infeasibility_cut',items=len(core),selection_items=len(chosen))
            if lower==upper:return finish('OPTIMAL')
    return finish(termination)
