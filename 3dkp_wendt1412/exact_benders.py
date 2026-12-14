"""Exact logic-based Benders optimizer for orthogonal packing and profitable VRP.

Integral dimensions, weights, revenues and travel costs are required. No
rounding is performed. Packing UNKNOWN never produces an infeasibility cut.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import threading
import time

from metaheuristics import Placement, Solution, validate_solution


def _cp():
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise RuntimeError('Exact Benders requires OR-Tools: uv pip install ortools==9.15.6755') from exc
    return cp_model


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value:
        raise ValueError(f'{label} must be integral; the exact solver does not round inputs')
    return int(value)


def _check_instance(instance):
    for k, dims in instance['vehicles'].items():
        if len(dims) != 3 or any(_integer(x, 'Container dimension') <= 0 for x in dims):
            raise ValueError('Container dimensions must be positive')
    for i, dims in instance['items'].items():
        if len(dims) != 3 or any(_integer(x, 'Box dimension') <= 0 for x in dims):
            raise ValueError('Box dimensions must be positive')
        _integer(instance['revenues'][i], 'Revenue')
        if _integer(instance.get('weights', {}).get(i, 0), 'Weight') < 0:
            raise ValueError('Weights must be nonnegative')
    for value in instance['costs'].values():
        if _integer(value, 'Travel cost') < 0:
            raise ValueError('Travel costs must be nonnegative')
    if instance.get('weight_capacity') is not None:
        _integer(instance['weight_capacity'], 'Weight capacity')


def _validate(instance, solution, allow_rotations=True):
    """Strengthen the repository validator for externally supplied incumbents."""
    if set(solution.routes) != set(instance['vehicles']) or set(solution.packing) != set(instance['vehicles']):
        raise ValueError('Incumbent vehicle IDs do not match')
    served = []
    for k, route in solution.routes.items():
        if route != [0] and (len(route) < 3 or route[0] != 0 or route[-1] != 0):
            raise ValueError('Invalid incumbent route')
        ids = route[1:-1]
        if any(i not in instance['items'] for i in ids):
            raise ValueError('Unknown incumbent customer')
        served.extend(ids)
        if Counter(ids) != Counter(p.customer for p in solution.packing[k]):
            raise ValueError('Incumbent route/packing mismatch')
        for p in solution.packing[k]:
            if len(p.position) != 3 or sorted(p.dims) != sorted(instance['items'][p.customer]):
                raise ValueError('Invalid incumbent box/rotation')
            if not allow_rotations and tuple(p.dims) != tuple(instance['items'][p.customer]):
                raise ValueError('Rotated incumbent is invalid when rotations are disabled')
            if any(not math.isfinite(x) for x in p.position):
                raise ValueError('Invalid incumbent coordinates')
    if len(served) != len(set(served)) or Counter(served) != Counter(solution.served):
        raise ValueError('Invalid incumbent customer coverage')
    revenue = sum(instance['revenues'][i] for i in served)
    cost = sum(instance['costs'][a, b] for r in solution.routes.values() for a, b in zip(r, r[1:]))
    if (solution.revenue, solution.travel_cost, solution.objective) != (revenue, cost, revenue-cost):
        raise ValueError('Invalid incumbent objective totals')
    validate_solution(instance, solution)


def _solve(model, seconds, workers, seed, stop_callback):
    cp = _cp()
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = max(.001, seconds)
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = seed
    done = threading.Event()
    def watch():
        while not done.wait(.1):
            if stop_callback and stop_callback():
                solver.stop_search()
                return
    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        status = solver.solve(model)
    finally:
        done.set()
        monitor.join()
    if status == cp.MODEL_INVALID:
        raise ValueError('Invalid CP-SAT model: ' + solver.solution_info())
    return solver, status


def packing_oracle(instance, customers, container, time_limit=30, workers=1,
                   seed=0, stop_callback=None, allow_rotations=None):
    """Return ('FEASIBLE', placements), ('INFEASIBLE', None), or ('UNKNOWN', None).

    Integer coordinates are complete for integer orthogonal boxes: any feasible
    layout fixes separating axes; compacting the resulting acyclic difference
    constraints yields integral coordinates with no larger extents.
    """
    allow_rotations = instance.get("allow_rotations", True) if allow_rotations is None else bool(allow_rotations)
    cp = _cp()
    ids = sorted(customers)
    if not ids:
        return 'FEASIBLE', []
    if time_limit <= 0 or (stop_callback and stop_callback()):
        return 'UNKNOWN', None
    if sum(math.prod(instance['items'][i]) for i in ids) > math.prod(container):
        return 'INFEASIBLE', None
    model = cp.CpModel()
    pos, dims = {}, {}
    for i in ids:
        orientations = permutations(instance['items'][i]) if allow_rotations else [instance['items'][i]]
        choices = sorted({tuple(map(int,d)) for d in orientations
                          if all(d[a] <= container[a] for a in range(3))})
        if not choices:
            return 'INFEASIBLE', None
        dims[i] = [model.new_int_var(min(d[a] for d in choices), max(d[a] for d in choices), f'd{i}_{a}') for a in range(3)]
        model.add_allowed_assignments(dims[i], choices)
        pos[i] = [model.new_int_var(0, int(container[a]), f'p{i}_{a}') for a in range(3)]
        for a in range(3):
            model.add(pos[i][a] + dims[i][a] <= int(container[a]))
    for i, j in combinations(ids, 2):
        separators = []
        for a in range(3):
            for left, right in ((i,j),(j,i)):
                b = model.new_bool_var(f's{left}_{right}_{a}')
                model.add(pos[left][a] + dims[left][a] <= pos[right][a]).only_enforce_if(b)
                separators.append(b)
        model.add_bool_or(separators)
        shape = lambda item: tuple(sorted(item)) if allow_rotations else tuple(item)
        if shape(instance['items'][i]) == shape(instance['items'][j]):
            # Identical physical boxes may exchange labels freely in this oracle.
            multiplier = (int(container[1])+1)*(int(container[2])+1)
            model.add(pos[i][0]*multiplier + pos[i][1]*(int(container[2])+1) + pos[i][2]
                      <= pos[j][0]*multiplier + pos[j][1]*(int(container[2])+1) + pos[j][2])
    solver, status = _solve(model, time_limit, workers, seed, stop_callback)
    if status in (cp.OPTIMAL, cp.FEASIBLE):
        return 'FEASIBLE', [Placement(i, tuple(solver.value(v) for v in pos[i]),
                                     tuple(solver.value(v) for v in dims[i])) for i in ids]
    return ('INFEASIBLE' if status == cp.INFEASIBLE else 'UNKNOWN'), None


def _master(instance):
    cp = _cp()
    model = cp.CpModel()
    ids = sorted(instance['items'])
    nodes = [0] + ids
    index = {i: j for j,i in enumerate(nodes)}
    y, arcs, active = {}, {}, {}
    for k,C in instance['vehicles'].items():
        active[k] = model.new_bool_var(f'active{k}')
        circuit = [(0,0,active[k].Not())]
        for i in ids:
            y[k,i] = model.new_bool_var(f'y{k}_{i}')
            model.add(y[k,i] <= active[k])
            circuit.append((index[i],index[i],y[k,i].Not()))
        for a in nodes:
            for b in nodes:
                if a == b:
                    continue
                arcs[k,a,b] = model.new_bool_var(f'x{k}_{a}_{b}')
                circuit.append((index[a],index[b],arcs[k,a,b]))
        model.add_circuit(circuit)
        model.add(sum(int(math.prod(instance['items'][i]))*y[k,i] for i in ids) <= int(math.prod(C)))
        cap = instance.get('weight_capacity')
        if cap is not None:
            model.add(sum(int(instance.get('weights',{}).get(i,0))*y[k,i] for i in ids) <= int(cap))
    for i in ids:
        model.add(sum(y[k,i] for k in instance['vehicles']) <= 1)
    objective = sum(int(instance['revenues'][i])*v for (k,i),v in y.items()) - sum(int(instance['costs'][a,b])*v for (k,a,b),v in arcs.items())
    model.maximize(objective)
    return model, y, arcs, active, objective


def _hint(model, y, arcs, active, solution):
    model.clear_hints()
    edges = {(k,a,b) for k,r in solution.routes.items() for a,b in zip(r,r[1:])}
    for (k,i),v in y.items(): model.add_hint(v, int(i in solution.routes[k][1:-1]))
    for key,v in arcs.items(): model.add_hint(v, int(key in edges))
    for k,v in active.items(): model.add_hint(v, int(len(solution.routes[k]) > 1))


def _routes(solver, arcs, vehicles):
    successors = {k:{} for k in vehicles}
    for (k,a,b),v in arcs.items():
        if solver.value(v): successors[k][a] = b
    routes = {}
    for k, nxt in successors.items():
        r = [0]
        if nxt:
            node = nxt[0]
            while node != 0:
                r.append(node)
                if len(r) > len(nxt): raise RuntimeError('Unexpected subtour')
                node = nxt[node]
            r.append(0)
        routes[k] = r
    return routes


def _solution(instance, routes, packing):
    served = sorted(i for r in routes.values() for i in r[1:-1])
    assignment = {i:k for k,r in routes.items() for i in r[1:-1]}
    revenue = sum(instance['revenues'][i] for i in served)
    cost = sum(instance['costs'][a,b] for r in routes.values() for a,b in zip(r,r[1:]))
    return Solution(revenue-cost,revenue,cost,routes,packing,served,
                    tuple(assignment.get(i,0) for i in sorted(instance['items'])),
                    tuple(range(len(instance['items']))),is_feasible=True,
                    constraint_violation=0.,overlap_violation=0.,boundary_violation=0.,capacity_violation=0.)


def exact_benders(instance, time_limit=300, master_seconds=10, packing_seconds=30,
                  workers=4, seed=0, warm_start=None, use_bks=True,
                  progress_callback=None, stop_callback=None,
                  progress_interval=1, capture_population=False, routing_bounds=True,
                  allow_rotations=None, packing_backend='separation'):
    """Solve to proof or limit; always return a validated feasible incumbent.

    This is logic-based Benders, not branch-and-price. The master retains only
    necessary packing conditions. A proven infeasible load yields a monotone
    no-good cut for all trucks with the same dimensions. A heuristic or timed-out
    packing never yields a cut. Only a matching valid bound yields OPTIMAL. No rounding or positive gap tolerance.
    """
    allow_rotations = instance.get("allow_rotations", True) if allow_rotations is None else bool(allow_rotations)
    if packing_backend == 'separation':
        feasibility_oracle = packing_oracle
    elif packing_backend == 'packing_class':
        if allow_rotations:
            raise ValueError('Packing-class backend currently requires allow_rotations=False')
        from packing_class_oracle import packing_class_oracle
        feasibility_oracle = packing_class_oracle
    elif packing_backend == 'packing_class_direct':
        if workers != 1:
            raise ValueError('Direct packing classes currently require workers=1')
        from direct_packing_class import direct_packing_class_oracle
        feasibility_oracle = direct_packing_class_oracle
    else:
        raise ValueError(f'Unknown packing backend: {packing_backend}')
    instance = {**instance, "allow_rotations": allow_rotations}
    cp = _cp()
    _check_instance(instance)
    if time_limit is None: time_limit = math.inf
    if time_limit <= 0 or math.isnan(time_limit) or master_seconds <= 0 or packing_seconds <= 0 or workers < 1:
        raise ValueError('Time limits and worker count must be positive')
    seed = 0 if seed is None else int(seed)
    start = time.monotonic()
    deadline = start + time_limit
    best = _solution(instance, {k:[0] for k in instance['vehicles']}, {k:[] for k in instance['vehicles']})
    if warm_start is not None:
        _validate(instance,warm_start,allow_rotations)
        if warm_start.objective > best.objective: best = warm_start
    elif use_bks and instance.get('source'):
        from bks_io import load_bks
        path = Path(instance['source']).with_suffix('.bks.json')
        if path.exists():
            original,candidate = load_bks(path)
            # GUI overrides must not silently reuse a bound or a mismatched BKS.
            orientation_compatible = allow_rotations or all(
                tuple(p.dims) == tuple(instance['items'][p.customer])
                for boxes in candidate.packing.values() for p in boxes
                if p.customer in instance['items'])
            if orientation_compatible and all(original[key] == instance[key] for key in ('vehicles','items','weights','weight_capacity','revenues','costs')):
                _validate(instance,candidate,allow_rotations)
                if candidate.objective > best.objective: best = candidate
    upper = float(sum(max(0,r) for r in instance['revenues'].values()))
    cuts = iterations = 0
    final_status = 'TIME_LIMIT'
    cache = {}
    def shape(i):
        return tuple(sorted(instance['items'][i])) if allow_rotations else tuple(instance['items'][i])
    def signature(ids,C):
        return tuple(C),tuple(sorted(shape(i) for i in ids))
    def store_pack(ids,C,boxes):
        cache[signature(ids,C)] = [(shape(p.customer),p.position,p.dims) for p in boxes]
    for k,boxes in best.packing.items():
        store_pack([p.customer for p in boxes],instance['vehicles'][k],boxes)
    def snapshot(status):
        return replace(best,search_steps=iterations,solver_status=status,
                       objective_upper_bound=max(best.objective,upper),
                       relative_gap=max(0.,upper-best.objective)/max(1.,abs(best.objective)),
                       benders_cuts=cuts,elapsed_seconds=time.monotonic()-start)
    def publish(status):
        if progress_callback: progress_callback(snapshot(status))
    publish('RUNNING')
    model,y,arcs,active,objective = _master(instance)
    model.add(objective >= int(best.objective))
    if routing_bounds and time.monotonic() < deadline:
        from routing_bounds import add_completion_bounds
        add_completion_bounds(model, instance, y, arcs, best.objective,
                              deadline=deadline, stop_callback=stop_callback)
    _hint(model,y,arcs,active,best)
    master_budget = master_seconds
    oracle_budget = packing_seconds
    while time.monotonic() < deadline:
        if stop_callback and stop_callback():
            final_status = 'STOPPED'; break
        iterations += 1
        solver,status = _solve(model,min(master_budget,deadline-time.monotonic()),workers,seed,stop_callback)
        if status == cp.INFEASIBLE:
            raise RuntimeError('Routing master contradicts the validated feasible incumbent')
        if status not in (cp.OPTIMAL,cp.FEASIBLE):
            # UNKNOWN may have an uninitialized bound; never use it as a proof.
            master_budget *= 2
            publish('MASTER_LIMIT')
            continue
        upper = min(upper,max(best.objective,solver.best_objective_bound))
        routes = _routes(solver,arcs,instance['vehicles'])
        packing = {}
        unknown = rejected = False
        for k,r in routes.items():
            ids = r[1:-1]; C=instance['vehicles'][k]; key=signature(ids,C)
            if key in cache:
                stored = cache[key]
                if stored is None:
                    verdict, boxes = 'INFEASIBLE', None
                else:
                    buckets = defaultdict(list)
                    for i in ids: buckets[shape(i)].append(i)
                    boxes = [Placement(buckets[t].pop(),pos,dims) for t,pos,dims in stored]
                    verdict = 'FEASIBLE'
            else:
                verdict,boxes = feasibility_oracle(instance,ids,C,
                    time_limit=min(oracle_budget,deadline-time.monotonic()),workers=workers,
                    seed=seed,stop_callback=stop_callback,allow_rotations=allow_rotations)
                if verdict == 'FEASIBLE': store_pack(ids,C,boxes)
                elif verdict == 'INFEASIBLE': cache[key] = None
            if verdict == 'INFEASIBLE':
                for other,other_C in instance['vehicles'].items():
                    if tuple(other_C)==tuple(C):
                        model.add(sum(y[other,i] for i in ids) <= len(ids)-1)
                        cuts += 1
                rejected = True
            elif verdict == 'UNKNOWN':
                unknown = True
            else:
                packing[k] = boxes
        if not rejected and not unknown:
            candidate = _solution(instance,routes,packing)
            _validate(instance,candidate,allow_rotations)
            if candidate.objective < best.objective: raise RuntimeError('Master violated the incumbent objective bound')
            improved = candidate.objective > best.objective
            best = candidate
            model.add(objective >= int(best.objective))
            _hint(model,y,arcs,active,best)
            master_budget = master_seconds if improved else master_budget * 2
            if upper <= best.objective + 1e-7:
                upper = best.objective; final_status='OPTIMAL'; break
        if unknown:
            oracle_budget *= 2
        publish('PACKING_LIMIT' if unknown else 'RUNNING')
    if final_status != 'OPTIMAL' and stop_callback and stop_callback(): final_status='STOPPED'
    result = snapshot(final_status)
    _validate(instance,result,allow_rotations)
    if progress_callback: progress_callback(result)
    return result


def main():
    from instance_io import load_instance
    from bks_io import load_bks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--time-limit',type=float,default=300)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--no-rotations',action='store_true',help='Fix every box to its input dimension order')
    parser.add_argument('--no-routing-bounds',action='store_true',help='Disable automatic completion inequalities for comparison')
    parser.add_argument('--output',type=Path,required=True,help='New BKS-format output; existing files are not overwritten')
    args = parser.parse_args()
    if args.output.exists(): parser.error('Output already exists; choose a new filename')
    instance=load_instance(args.instance)
    def progress(s):
        print(f'{s.solver_status}: incumbent={s.objective:g} upper={s.objective_upper_bound:g} '
              f'gap={s.relative_gap:.2%} served={len(s.served)} cuts={s.benders_cuts} '
              f'elapsed={s.elapsed_seconds:.1f}s',flush=True)
    result=exact_benders(instance,time_limit=args.time_limit,workers=args.workers,seed=args.seed,progress_callback=progress,routing_bounds=not args.no_routing_bounds,allow_rotations=not args.no_rotations)
    source=Path(instance['source'])
    raw=dict(format='3dkp-cvrp-bks-v1',instance=str(source),
             instance_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             description='Exact logic-based Benders run. See solver_status; a limit is not an optimality proof.',
             allow_rotations=not args.no_rotations,
             solution=asdict(result))
    args.output.write_text(json.dumps(raw,indent=2)+'\n')
    load_bks(args.output)
    print('Saved and validated:',args.output)

if __name__ == '__main__': main()
