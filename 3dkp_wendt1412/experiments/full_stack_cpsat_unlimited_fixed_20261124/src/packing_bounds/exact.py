"""Exact integer 3DKP via a bound-stack master and geometric feasibility cuts.

CP-SAT is used for both the integer master and geometry. UNKNOWN never yields
an infeasibility cut. All reported incumbents are checked independently using
integer coordinate arithmetic. This module has no GUI/project dependencies.
"""
import itertools
import math
import time
from fractions import Fraction
import numpy as np
from .api import prepare
from .models import construct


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


def packing_oracle(payload,selected,time_limit=5,seed=0,hints=None):
    """Return FEASIBLE + packing, INFEASIBLE + sufficient core, or UNKNOWN.

    Every selected item is an assumption. Pairwise disjunctive separation is
    conditional on both items' presence. A returned core is thus infeasible
    over ALL permitted orientations, making its item-set no-good globally valid.
    Integer coordinate domains are complete for integral orthogonal dimensions.
    """
    cp=_cp();ids=sorted(set(map(int,selected)));C=payload['container']
    if not ids:return dict(status='FEASIBLE',packing=[],core=[])
    if time_limit is not None and time_limit<=0:return dict(status='UNKNOWN',packing=None,core=[])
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
    solver=cp.CpSolver()
    if time_limit is not None:solver.parameters.max_time_in_seconds=max(.001,float(time_limit))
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


def _validate_exact_input(instance):
    payload=prepare(instance)
    if len(payload['container'])!=3:raise ValueError('Exact solver currently supports 3D only')
    # Check raw profits too: do not silently accept nonintegral excluded items.
    if any(not float(item['profit']).is_integer() for item in instance['items']):
        raise ValueError('Exact solver requires integral profits; no rounding is performed')
    return payload


def solve_exact(instance,time_limit=30,stage='full',master_seconds=3,oracle_seconds=3,
                seed=0,progress=None,warm_start=None,resume=None,checkpoint=None):
    """Logic-based Benders for 3DKP; finite limits return certified intervals.

    Bounds are generated once, then separated lazily at integer master solutions.
    The master retains orientation variables; the oracle may reorient the entire
    selection. An infeasible assumption core produces sum(x_i) <= |core|-1.
    CP-SAT decides the internal branch/search policy. No geometric heuristic
    failure or oracle UNKNOWN is treated as an infeasibility proof.
    """
    for value in ((master_seconds,oracle_seconds) if time_limit is None else (time_limit,master_seconds,oracle_seconds)):
        if not math.isfinite(value) or value<=0:raise ValueError('Time budgets must be positive and finite')
    if stage not in ('volume','baseline','floor_mixed','rounding_mixed','data_mixed','full'):
        raise ValueError('Unsupported exact master stage')
    unlimited=time_limit is None
    cp=_cp();started=time.perf_counter();deadline=math.inf if unlimited else started+time_limit
    payload=_validate_exact_input(instance);upper=_volume_upper(payload)
    best=greedy_packing(payload,min(deadline,started+(2. if unlimited else min(2.,time_limit*.1))))
    lower=validate_packing(payload,best)
    if warm_start is not None:
        value=validate_packing(payload,warm_start)
        if value>lower:best,lower=warm_start,value
    stats=dict(master_solves=0,oracle_calls=0,oracle_unknown=0,infeasibility_cuts=0,
               generated_bound_rows=0,active_bound_rows=0,master_seconds=0.,oracle_seconds=0.,
               heuristic_seconds=time.perf_counter()-started,build_seconds=0.)
    events=[];cuts=[];termination='TIME_LIMIT';known=[best]
    if resume is not None:
        if resume['name']!=payload['name'] or resume['rotations']!=payload['allow_rotations']:
            raise ValueError('Resume instance/policy mismatch')
        previous=validate_packing(payload,resume['packing'])
        if previous!=resume['lower_bound']:raise ValueError('Invalid saved incumbent')
        if previous>lower:best,lower=resume['packing'],previous;known=[best]
        upper=min(upper,int(resume['upper_bound']))
        if upper<lower:raise ValueError('Saved upper bound contradicts incumbent')
        cuts=list(resume['cuts'])
        stats['reused_cuts']=len(cuts)
    last_checkpoint=started-30
    def emit(kind,**kwargs):
        nonlocal last_checkpoint
        event=dict(event=kind,elapsed=time.perf_counter()-started,lower_bound=lower,upper_bound=upper,**kwargs)
        events.append(event)
        if progress:progress(event)
        if checkpoint and (kind in ('incumbent','proof') or time.perf_counter()-last_checkpoint>=30):
            checkpoint(finish('RUNNING'));last_checkpoint=time.perf_counter()
    def finish(status):
        value=validate_packing(payload,best)
        if value!=lower or lower>upper:raise RuntimeError('Invalid incumbent or bound interval')
        return dict(name=payload['name'],status=status,lower_bound=lower,upper_bound=upper,
                    gap=(upper-lower)/max(1,lower),packing=best,item_ids=payload['item_ids'],
                    excluded=payload['excluded'],rotations=payload['allow_rotations'],stage=stage,
                    seconds=time.perf_counter()-started,time_limit=time_limit,seed=seed,
                    stats=stats,cuts=cuts,events=events,
                    proof='integer CP-SAT master and oracle; integer coordinate validation',
                    search='iterative logic-based Benders; CP-SAT automatic search, one worker per solve')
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
    model.add(obj<=upper)
    for cut in cuts:
        core=cut['items']
        if not core or len(set(core))!=len(core) or any(type(i) is not int or not 0<=i<len(x) for i in core):
            raise ValueError('Invalid saved infeasibility core')
        model.add(sum(x[i] for i in core)<=len(core)-1)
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
        solver=cp.CpSolver()
        if not unlimited:solver.parameters.max_time_in_seconds=max(.001,min(master_budget,deadline-time.perf_counter()))
        solver.parameters.num_search_workers=1;solver.parameters.random_seed=seed
        t=time.perf_counter();status=solver.solve(model)
        stats['master_seconds']+=time.perf_counter()-t;stats['master_solves']+=1
        if status==cp.MODEL_INVALID:raise RuntimeError('Invalid master model: '+solver.solution_info())
        if status==cp.INFEASIBLE:
            upper=lower;emit('proof',reason='No solution can improve incumbent');return finish('OPTIMAL')
        if status not in (cp.OPTIMAL,cp.FEASIBLE):
            if unlimited:raise RuntimeError('Unlimited CP-SAT master stopped without a verdict')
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
        cached=next(([p for p in pack if p['item'] in chosen] for pack in known
                     if set(chosen)<={p['item'] for p in pack}),None)
        oracle={'status':'FEASIBLE','packing':cached,'core':[]} if cached is not None else None
        budget=oracle_seconds
        while oracle is None or oracle['status']=='UNKNOWN':
            if time.perf_counter()>=deadline:break
            t=time.perf_counter()
            emit('oracle_started',items=len(chosen))
            oracle=packing_oracle(payload,chosen,None if unlimited else min(budget,deadline-t),seed,hints=best)
            stats['oracle_seconds']+=time.perf_counter()-t;stats['oracle_calls']+=1
            if oracle['status']=='UNKNOWN':
                if unlimited:raise RuntimeError('Unlimited CP-SAT oracle stopped without a verdict')
                stats['oracle_unknown']+=1;emit('oracle_unknown',items=len(chosen));budget*=2
        if oracle is None or oracle['status']=='UNKNOWN':
            termination='TIME_LIMIT_ORACLE_UNKNOWN';break
        if oracle['status']=='FEASIBLE':
            packing=oracle['packing'];value=validate_packing(payload,packing,chosen)
            if value!=selection_value:raise RuntimeError('Oracle objective mismatch')
            known.append(packing)
            if value>lower:
                best,lower=packing,value;model.add(obj>=lower+1);emit('incumbent')
            if lower==upper:return finish('OPTIMAL')
        else:
            core=oracle['core']
            if not core or not set(core)<=set(chosen):raise RuntimeError('Invalid infeasibility core')
            model.add(sum(x[i] for i in core)<=len(core)-1)
            cuts.append(dict(items=core,selection=chosen,proof=oracle['proof']))
            stats['infeasibility_cuts']+=1;emit('infeasibility_cut',items=len(core),selection_items=len(chosen))
    return finish(termination)
