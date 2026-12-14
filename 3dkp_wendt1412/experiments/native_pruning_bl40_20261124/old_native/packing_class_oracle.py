"""Fixed-orientation packing-class feasibility by lazy CP-SAT constraints.

The master has only undirected overlap bits. P3 and small P2 inequalities are
static. Each candidate axis graph is checked for interval representability with
abstract endpoints (not physical coordinates). An UNSAT assumption core yields
a valid P1 cut. Weighted longest paths through its ordered nonedges either give
a P2 independent-set cut or physical coordinates. Thus any returned FEASIBLE
answer has an independently checked witness; exhaustive master UNSAT is a proof.

This is a prototype of the Fekete--Schepers characterization, not their original
specialized branch-and-bound. Auxiliary endpoint directions occur in the graph
recognition subproblems only. Repeated CP-SAT solves do not retain learned state.
"""
from itertools import combinations
import math
import time

from ortools.sat.python import cp_model as cp
from metaheuristics import Placement


def validate_witness(instance, ids, container, boxes, allow_rotations=False):
    assert sorted(p.customer for p in boxes) == sorted(ids)
    for k, p in enumerate(boxes):
        if allow_rotations:
            assert sorted(p.dims) == sorted(instance['items'][p.customer])
        else:
            assert tuple(p.dims) == tuple(instance['items'][p.customer])
        assert all(0 <= p.position[a] and p.position[a]+p.dims[a] <= container[a]
                   for a in range(3))
        for q in boxes[:k]:
            assert any(p.position[a]+p.dims[a] <= q.position[a] or
                       q.position[a]+q.dims[a] <= p.position[a] for a in range(3))


def _interval_model(n, pairs):
    model = cp.CpModel()
    starts = [model.new_int_var(0, 2*n, f'l{i}') for i in range(n)]
    ends = [model.new_int_var(0, 2*n, f'r{i}') for i in range(n)]
    for l, r in zip(starts, ends):
        model.add(l < r)
    overlaps = {}
    for i, j in pairs:
        e = overlaps[i,j] = model.new_bool_var(f'e{i}_{j}')
        before = model.new_bool_var(f'b{i}_{j}')
        after = model.new_bool_var(f'b{j}_{i}')
        model.add_exactly_one(e, before, after)
        model.add(ends[i] <= starts[j]).only_enforce_if(before)
        model.add(ends[j] <= starts[i]).only_enforce_if(after)
        model.add(starts[i] < ends[j]).only_enforce_if(e)
        model.add(starts[j] < ends[i]).only_enforce_if(e)
    return model, starts, ends, overlaps


def packing_class_oracle(instance, customers, container, time_limit=30,
                         workers=1, seed=0, allow_rotations=False, stats=None,
                         stop_callback=None):
    if allow_rotations:
        raise ValueError('Packing-class prototype currently requires fixed orientations')
    start = time.monotonic()
    deadline = start + time_limit
    info = stats if stats is not None else {}
    info.update(candidates=0, interval_checks=0, interval_cuts=0,
                capacity_cuts=0, static_capacity_cuts=0, master_seconds=0.,
                interval_seconds=0., master_branches=0, master_conflicts=0)
    ids = sorted(customers)
    dims = [tuple(instance['items'][i]) for i in ids]
    if any(v <= 0 or int(v) != v for row in [*dims, container] for v in row):
        raise ValueError('Positive integral dimensions required')
    def finish(status, witness=None):
        info['seconds'] = time.monotonic()-start
        return status, witness
    if time_limit <= 0:
        return finish('UNKNOWN')
    if not ids:
        return finish('FEASIBLE', [])
    if (sum(math.prod(d) for d in dims) > math.prod(container) or
        any(d[a] > container[a] for d in dims for a in range(3))):
        return finish('INFEASIBLE')
    n = len(ids)
    pairs = list(combinations(range(n), 2))
    model = cp.CpModel()
    edges = [{p: model.new_bool_var(f'e{a}_{p[0]}_{p[1]}') for p in pairs}
             for a in range(3)]
    for p in pairs:
        model.add(sum(edges[a][p] for a in range(3)) <= 2)
    # Every oversized independent set is forbidden. Pairs/triples give cheap
    # initial cuts; larger sets are separated from candidate interval graphs.
    for a in range(3):
        for size in (2, 3):
            for subset in combinations(range(n), size):
                if sum(dims[i][a] for i in subset) > container[a]:
                    model.add_bool_or([edges[a][p] for p in combinations(subset, 2)])
                    info['static_capacity_cuts'] += 1
    # One shared recognizer is reused across axis assignments, with assumptions.
    imodel, left, right, iedges = _interval_model(n, pairs)
    info['build_seconds'] = time.monotonic()-start
    def solve(m, kind):
        remaining = deadline-time.monotonic()
        if remaining <= 0 or (stop_callback and stop_callback()):
            return None, cp.UNKNOWN
        solver = cp.CpSolver()
        solver.parameters.max_time_in_seconds = remaining
        solver.parameters.num_search_workers = workers
        solver.parameters.random_seed = seed
        t = time.monotonic()
        status = solver.solve(m)
        info[kind+'_seconds'] += time.monotonic()-t
        if kind == 'master':
            info['master_branches'] += solver.num_branches
            info['master_conflicts'] += solver.num_conflicts
        if status == cp.MODEL_INVALID:
            raise RuntimeError(solver.response_stats())
        return solver, status
    while time.monotonic() < deadline:
        master, status = solve(model, 'master')
        if status == cp.INFEASIBLE:
            return finish('INFEASIBLE')
        if status not in (cp.FEASIBLE, cp.OPTIMAL):
            return finish('UNKNOWN')
        info['candidates'] += 1
        coordinates = [[0]*3 for _ in ids]
        cut = False
        for a in range(3):
            values = {p: master.boolean_value(v) for p,v in edges[a].items()}
            assumptions = [v if values[p] else v.Not() for p,v in iedges.items()]
            lookup = {lit.Index(): p for lit,p in zip(assumptions, pairs)}
            imodel.clear_assumptions()
            imodel.add_assumptions(assumptions)
            info['interval_checks'] += 1
            solver, status = solve(imodel, 'interval')
            if status == cp.INFEASIBLE:
                core = solver.sufficient_assumptions_for_infeasibility()
                assert core
                model.add_bool_or([edges[a][lookup[k]].Not() if values[lookup[k]]
                                   else edges[a][lookup[k]] for k in core])
                info['interval_cuts'] += 1
                cut = True
                continue
            if status not in (cp.FEASIBLE, cp.OPTIMAL):
                return finish('UNKNOWN')
            l = [solver.value(v) for v in left]
            r = [solver.value(v) for v in right]
            order = sorted(range(n), key=lambda i: (l[i], r[i], i))
            paths = [[] for _ in ids]
            for i in order:
                previous = [j for j in range(n) if r[j] <= l[i]]
                j = max(previous, key=lambda j: coordinates[j][a]+dims[j][a], default=None)
                if j is not None:
                    coordinates[i][a] = coordinates[j][a]+dims[j][a]
                    paths[i] = paths[j]+[j]
                if coordinates[i][a]+dims[i][a] > container[a]:
                    subset = sorted(paths[i]+[i])
                    assert all(not values[p] for p in combinations(subset, 2))
                    model.add_bool_or([edges[a][p] for p in combinations(subset, 2)])
                    info['capacity_cuts'] += 1
                    cut = True
                    break
        if not cut:
            boxes = [Placement(i, tuple(p), d) for i,p,d in zip(ids, coordinates, dims)]
            validate_witness(instance, ids, container, boxes)
            return finish('FEASIBLE', boxes)
    return finish('UNKNOWN')
