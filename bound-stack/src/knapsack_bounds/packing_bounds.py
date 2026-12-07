"""Single-container 3DKP revenue upper bounds (not feasible packings).

Grouped cube and orientation-aware conservative-scale inequalities. Numerical
solves use SciPy/HiGHS. Dependencies are loaded only when a bound is requested.
"""
from __future__ import annotations
import itertools
import math
import time
from collections import Counter
from functools import lru_cache
import numpy as np

METHODS = {"Volume": "volume", "Grouped cubes": "cube",
           "Original boxes": "boxes", "Combined cubes + boxes": "combined",
           "Combined + floor products": "floor_mixed",
           "Combined + rounding products": "rounding_mixed",
           "Combined + data tightening": "data_mixed",
           "Full bound stack": "full", "Enhanced bound stack (v2)": "enhanced"}
METHOD_DESCRIPTIONS = {
    "Volume": "Original volume capacity only.",
    "Grouped cubes": "Cube dissection, projection and threshold-product inequalities.",
    "Original boxes": "Threshold products with shared orientation choices.",
    "Combined cubes + boxes": "Original-box and grouped-cube inequalities together.",
    "Combined + floor products": "Combined baseline plus mixed threshold/floor products.",
    "Combined + rounding products": "Previous stages plus strengthened rounding products.",
    "Combined + data tightening": "Previous stages plus exact data-dependent axis capacities.",
    "Full bound stack": "Legacy v1 stages, plus incompatible orientation pairs and item cliques.",
    "Enhanced bound stack (v2)": "Legacy rows plus screened conservative scales, group lifting and mixed-product separation.",
}
MODES = ("Integer (binary)", "LP (continuous)")


def prepare_instance(instance):
    if instance.get("m") != 1 or len(instance["vehicles"]) != 1:
        raise ValueError("Bounds currently support one container. Set Trucks to 1 and load a single-container instance.")
    def dimensions(d):
        if len(d) != 3 or any(not math.isfinite(float(v)) or v <= 0 or not float(v).is_integer() for v in d):
            raise ValueError("Packing bounds require positive integer dimensions.")
        if any(v > 1_000_000 for v in d) or math.prod(d) > 2**50:
            raise ValueError("Dimensions exceed the supported numeric range for packing bounds.")
        return tuple(int(v) for v in d)
    C = dimensions(next(iter(instance["vehicles"].values())))
    rotate = bool(instance.get("allow_rotations", True))
    items = []; excluded = 0
    for customer, raw in sorted(instance["items"].items()):
        dims = dimensions(raw); profit = float(instance["revenues"][customer])
        if not math.isfinite(profit) or profit < 0:
            raise ValueError("Packing bounds require finite nonnegative revenues.")
        fits = all(a <= b for a, b in zip(sorted(dims), sorted(C))) if rotate else all(a <= b for a, b in zip(dims, C))
        if fits: items.append((dims, profit))
        else: excluded += 1
    if sum(p for d,p in items) > 2**50:
        raise ValueError("Total revenue exceeds the supported numeric range.")
    return {"container": C, "items": items, "allow_rotations": rotate,
            "excluded": excluded, "name": instance.get("name", "Instance")}


def _dependencies():
    global np
    try:
        import numpy as np
        from scipy.optimize import linprog, milp, Bounds, LinearConstraint
    except ImportError as exc:
        raise RuntimeError("Packing bounds require SciPy. Install requirements-bounds.txt with the Python environment used to launch the GUI.") from exc
    return linprog, milp, Bounds, LinearConstraint

@lru_cache(None)
def cube_partition(dims):
 a,b,s=sorted(dims,reverse=True)
 if s==0:return ()
 if s==1:return ((1,a*b),)
 ka,ra=divmod(a,s);kb,rb=divmod(b,s)
 ans=Counter({s:ka*kb})
 # Large tiled block is (ka*s,kb*s,s); two disjoint residual boxes.
 for r in [(ra,b,s),(ka*s,rb,s)]:
  if min(r)>0:ans.update(dict(cube_partition(tuple(sorted(r)))))
 assert sum(k**3*v for k,v in ans.items())==a*b*s
 return tuple(sorted(ans.items()))

def axis_maps(C,lengths):
 lengths=np.asarray(lengths,dtype=np.int64)
 out=[];seen=set()
 for q2 in sorted({0, C} | {int(t) for s in lengths for t in (2*s+1, 2*(C-s)+1) if 0 <= t <= C}):
  q=q2/2
  v=np.where(2*lengths<q2,0,np.where(2*lengths>2*C-q2,C,lengths));key=tuple(v)
  if key not in seen:out.append((q,v));seen.add(key)
 # Strongest componentwise axis maps suffice for every product inequality.
 keep=[]
 for k,(q,v) in enumerate(out):
  if not any(j!=k and np.all(u>=v) for j,(_,u) in enumerate(out)):keep.append((q,v))
 return keep

def prune(rows,base):
 out=[np.asarray(base,dtype=np.int64)];seen={tuple(base)}
 for v in rows:
  v=np.asarray(v,dtype=np.int64);key=tuple(v)
  if key in seen or np.all(v<=base):continue
  seen.add(key);out.append(v)
 return np.array(out,dtype=np.float64)

def cube_rows(C,items):
 parts=[dict(cube_partition(tuple(sorted(d)))) for d,p in items]
 sizes=sorted({s for Q in parts for s in Q if s>1});hist=np.array([[Q.get(s,0) for Q in parts] for s in sizes],dtype=np.int64).reshape((len(sizes),len(items)))
 maps=[axis_maps(c,sizes) for c in C];raw=[]
 for xyz in itertools.product(*maps):raw.append((xyz[0][1]*xyz[1][1]*xyz[2][1])@hist)
 V=math.prod(C)
 # Projection-length and clique constraints scaled to common volume capacity.
 for axis in range(3):
  others=[k for k in range(3) if k!=axis]
  co=np.array([s*(2*s>C[others[0]])*(2*s>C[others[1]]) for s in sizes],dtype=np.int64)@hist
  raw.append(co*(V//C[axis]))
 raw.append((np.array([2*s>max(C) for s in sizes],dtype=np.int64)@hist)*V)
 base=np.array([math.prod(d) for d,p in items],dtype=np.int64)
 return prune(raw,base),{'axis_maps':[len(x) for x in maps],'cubes_including_units':sum(sum(q.values()) for q in parts),'cubes_retained':sum(sum(v for s,v in q.items() if s>1) for q in parts)}

def box_rows(C,items,rotate):
 dims=[];owners=[]
 for i,(d,p) in enumerate(items):
  os=sorted(set(itertools.permutations(d))) if rotate else [d]
  os=[o for o in os if all(v<=c for v,c in zip(o,C))]
  assert os
  dims.extend(os);owners.extend([i]*len(os))
 dims=np.array(dims,dtype=np.int64);owners=np.array(owners,dtype=int)
 maps=[axis_maps(c,dims[:,k]) for k,c in enumerate(C)]
 raw=[x[1]*y[1]*z[1] for x,y,z in itertools.product(*maps)]
 A=prune(raw,np.prod(dims,axis=1));G=np.zeros((len(items),len(dims)))
 G[owners,np.arange(len(dims))]=1
 return A,G,owners,dims,{'axis_maps':[len(x) for x in maps]}

def _fractional_volume(C, items):
    """Exact rational fractional-knapsack bound, converted outwards to float."""
    from fractions import Fraction
    remaining = math.prod(C); bound = Fraction(0)
    ranked = sorted(((math.prod(d), Fraction(p)) for d,p in items),
                    key=lambda vp: vp[1]/vp[0], reverse=True)
    for volume, profit in ranked:
        used = min(remaining, volume)
        bound += profit * Fraction(used, volume)
        remaining -= used
        if not remaining: break
    return math.nextafter(float(bound), math.inf)


def _round_upper(upper, items):
    if all(float(profit).is_integer() for _, profit in items):
        return math.floor(upper + max(1e-6, 32 * math.ulp(upper)))
    return upper


def _integer_solve(p, A, limit, prefer_highspy, milp, Bounds, LinearConstraint):
    """Use standalone HiGHS when installed; preserve a SciPy-only installation.

    This runs inside the existing cancellable GUI process, not a nested process.
    Called on the full model for legacy methods and on restricted row sets
    by the extended solver. The latter validates incumbents against every row.
    """
    from types import SimpleNamespace
    highspy = None
    if prefer_highspy:
        try:
            import highspy
        except ImportError:
            pass
    if highspy is None:
        result = milp(-p, integrality=np.ones(len(p)),
                      bounds=Bounds(np.zeros(len(p)), np.ones(len(p))),
                      constraints=LinearConstraint(A, -np.inf, 1),
                      options={'time_limit': limit, 'mip_rel_gap': 0})
        return result, 'SciPy / HiGHS'
    h = highspy.Highs()
    def checked(status):
        if status == highspy.HighsStatus.kError:
            raise RuntimeError('HiGHS rejected a model or solver option')
    for key, value in [('output_flag', False), ('threads', 1),
                       ('time_limit', float(limit)), ('mip_rel_gap', 0.)]:
        checked(h.setOptionValue(key, value))
    n = len(p)
    checked(h.addCols(n, -p, np.zeros(n), np.ones(n), 0,
                     np.zeros(n+1, dtype=np.int32), np.array([], dtype=np.int32),
                     np.array([], dtype=float)))
    checked(h.addRows(A.shape[0], np.full(A.shape[0], -np.inf), np.ones(A.shape[0]),
                     A.nnz, A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data))
    checked(h.changeColsIntegrality(n, np.arange(n, dtype=np.int32),
                                   np.ones(n, dtype=np.uint8)))
    checked(h.run())
    status = h.getModelStatus()
    code = 0 if status == highspy.HighsModelStatus.kOptimal else (
        1 if status == highspy.HighsModelStatus.kTimeLimit else 4)
    info, sol = h.getInfo(), h.getSolution()
    result = SimpleNamespace(status=code, message=h.modelStatusToString(status),
        mip_dual_bound=info.mip_dual_bound,
        x=np.asarray(sol.col_value) if sol.value_valid else None,
        fun=info.objective_function_value if sol.value_valid else None)
    return result, 'HiGHS ' + h.version() + ' (highspy)'


def _extended_integer_solve(p, A, raw_A, b, limit, fallback,
                            linprog, milp, Bounds, LinearConstraint, fallback_source='fractional volume'):
    """Separate violated rows while retaining a global upper bound.

    A restricted optimum is a full-model optimum only if it satisfies every
    row. Restricted incumbents violating omitted rows are never reported as
    full-model values. All solves share one time budget in the GUI worker.
    """
    from types import SimpleNamespace
    started = time.perf_counter()
    upper = fallback
    upper_source = fallback_source
    best_value = 0.
    chosen = {0}
    # Includes shared-orientation groups (at most six orientations in 3D).
    for r in np.flatnonzero(np.diff(A.indptr) <= 6):
        if np.all(A.data[A.indptr[r]:A.indptr[r+1]] == 1):
            chosen.add(int(r))
    lp = linprog(-p, A_ub=A, b_ub=np.ones(A.shape[0]), bounds=(0, 1),
                 method='highs', options={'time_limit': max(.001, min(5., limit*.25))})
    if lp.success:
        lam = np.maximum(0, -lp.ineqlin.marginals)
        slack = np.maximum(0, p-A.T@lam)
        lp_upper = math.nextafter(float(lam.sum()+slack.sum()), math.inf)
        if lp_upper <= upper:
            upper, upper_source = lp_upper, 'LP dual bound' 
        chosen.update(map(int, np.flatnonzero(lam > 1e-9)))
    rounds = 0
    code = 1
    backend = 'SciPy / HiGHS (LP initialization)'
    while time.perf_counter()-started < limit:
        rows = np.array(sorted(chosen))
        remaining = max(.001, limit-(time.perf_counter()-started))
        result, backend = _integer_solve(p, A[rows], remaining, True,
                                         milp, Bounds, LinearConstraint)
        rounds += 1
        if result.status not in (0, 1):
            raise RuntimeError(f'Bound solver failed: {result.message}')
        dual = getattr(result, 'mip_dual_bound', None)
        if dual is not None and math.isfinite(dual):
            if -float(dual) <= upper:
                upper, upper_source = -float(dual), 'MIP global dual bound' 
        if result.x is None:
            break
        x = np.rint(result.x)
        if np.any(np.abs(result.x-x) > 1e-5) or np.any(x<0) or np.any(x>1):
            break
        violation = np.asarray(raw_A@x).ravel()-b
        bad = np.flatnonzero(violation > 1e-6)
        if not len(bad):
            best_value = max(best_value, float(p@x))
            if result.status == 0:
                code = 0
            break
        missing = [int(r) for r in bad if r not in chosen]
        if not missing:
            raise RuntimeError('Integer solver returned a solution violating its active constraints')
        chosen.update(sorted(missing, key=lambda r: violation[r]/b[r], reverse=True)[:64])
    result = SimpleNamespace(status=code,
        message='Optimal full relaxation' if code==0 else 'Shared solver time limit reached',
        mip_dual_bound=-upper, fun=-best_value, bound_source=upper_source,
        row_generation_rounds=rounds, active_rows=len(chosen))
    return result, backend


def run_bound(payload, method="Volume", mode="Integer (binary)", time_limit=10, progress=None):
    """Solve one necessary-condition model; a time-limited incumbent is NOT a UB."""
    from .packing_bounds_backend import native_enabled
    if native_enabled():
        from .native_packing_bounds import run_bound as native_run
        return native_run(payload, method, mode, time_limit, progress)
    if method not in METHODS or mode not in MODES:
        raise ValueError("Unknown bound method or variable mode")
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Solver time limit must be positive and finite")
    started = time.perf_counter()
    C=tuple(payload['container']);items=payload['items'];integer=mode==MODES[0]
    base={'method':method,'mode':mode,'rotations':payload['allow_rotations'],
          'excluded':payload['excluded'],'name':payload['name']}
    if not items:
        return dict(base,upper_bound=0.0,model_value=0.0,status='Optimal',seconds=0.0,rows=0,variables=0)
    linprog,milp,Bounds,LinearConstraint=_dependencies()
    V=math.prod(C);profits=np.array([p for d,p in items],dtype=float)
    volume=np.array([math.prod(d) for d,p in items],dtype=float)
    key=METHODS[method]
    extended = key in ('floor_mixed', 'rounding_mixed', 'data_mixed', 'full', 'enhanced')
    metadata = {}
    if extended:
        from .packing_bound_stack import build
        p, A, b, metadata = build(C, items, payload['allow_rotations'], key, progress)
    elif key=='volume':
        p=profits;A=volume[None,:];b=np.array([V])
    elif key=='cube':
        A,_=cube_rows(C,items);p=profits;b=np.full(len(A),V)
    else:
        A,G,owners,_,_=box_rows(C,items,payload['allow_rotations'])
        p=profits[owners]
        if key=='combined':
            Ac,_=cube_rows(C,items)
            A=prune([*A[1:],*Ac[1:,owners]],A[0])
        b=np.r_[np.full(len(A),V),np.ones(len(G))];A=np.vstack([A,G])
    fallback=_fractional_volume(C,items)
    fallback_source='fractional volume'
    if key=='enhanced' and 'candidates' in metadata:
        from fractions import Fraction
        certified=Fraction(*metadata['candidates']['exact_lp_upper'])
        outward=math.nextafter(float(certified),math.inf)
        if outward<fallback:
            fallback=outward;fallback_source='exact rational LP certificate'
    from scipy.sparse import csr_matrix, diags
    A = csr_matrix(A)
    As = (diags(1 / b) @ A).tocsr()
    base.update(rows=A.shape[0], variables=len(p), metadata=metadata,
                solver_time_limit=time_limit,
                construction_seconds=time.perf_counter()-started)
    fallback_ub = _round_upper(fallback, items) if integer else fallback
    if progress:
        progress({'phase': 'solving', 'fallback': dict(base,
            upper_bound=float(fallback_ub), model_value=None,
            status='Time limit (volume fallback)', seconds=time.perf_counter()-started,
            bound_source=fallback_source, solver='worker wall-time guard')})
    solver = 'SciPy / HiGHS'
    source = fallback_source
    if integer:
        if extended:
            result, solver = _extended_integer_solve(p, As, A, b, time_limit, fallback,
                                                     linprog, milp, Bounds, LinearConstraint,fallback_source=fallback_source)
            base.update(row_generation_rounds=result.row_generation_rounds,
                        active_rows=result.active_rows)
        else:
            result, solver = _integer_solve(p, As, time_limit, False,
                                            milp, Bounds, LinearConstraint)
        dual=getattr(result,'mip_dual_bound',None)
        ub=min(fallback,-float(dual)) if dual is not None and math.isfinite(dual) else fallback
        if dual is not None and math.isfinite(dual) and -float(dual) <= fallback:
            source = getattr(result, 'bound_source', 'MIP global dual bound')
        value=None if result.fun is None else -float(result.fun)
        ub = _round_upper(ub, items)
    else:
        result=linprog(-p,A_ub=As,b_ub=np.ones(len(b)),bounds=(0,1),method='highs',
                       options={'time_limit':time_limit})
        ub=fallback;value=None if result.fun is None else -float(result.fun)
        if result.success and key!='enhanced':
            lam=np.maximum(0,-result.ineqlin.marginals)
            z=np.maximum(0,p-As.T@lam)
            dual_ub = math.nextafter(float(lam.sum()+z.sum()), math.inf)
            ub=min(fallback,dual_ub)
            if dual_ub <= fallback:
                source = 'LP dual bound'
    if result.status not in (0,1):
        raise RuntimeError(f"Bound solver failed: {result.message}")
    if value is not None and ub < value-max(1e-5,64*math.ulp(ub)):
        raise RuntimeError('Solver returned inconsistent primal and upper bounds')
    return dict(base,upper_bound=float(ub),model_value=value,
                status='Optimal' if result.status==0 else 'Time limit (upper bound)',
                seconds=time.perf_counter()-started, bound_source=source,
                solver=solver, solver_message=str(result.message))


def bounds_worker(out_queue, payload, method, mode, time_limit):
    """Spawn-safe worker. The GUI can terminate it without blocking Tk."""
    try:
        out_queue.put(('result',run_bound(payload,method,mode,time_limit,
            progress=lambda value: out_queue.put(('progress', value)))))
    except Exception as exc:
        out_queue.put(('error',str(exc)))
