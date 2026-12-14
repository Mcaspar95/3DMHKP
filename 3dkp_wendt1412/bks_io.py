"""Load and save portable, validated best-known solution files."""
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

from instance_io import load_instance
from metaheuristics import Placement, Solution, validate_solution


def load_bks(path):
    """Return (instance, Solution) using the instance named relative to the BKS.

    BKS denotes a saved incumbent, not a certificate of global optimality.
    Geometry, coverage, rotations, weights and reported totals are checked.
    """
    path = Path(path).expanduser().resolve()
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        if raw['format'] != '3dkp-cvrp-bks-v1':
            raise ValueError('Unsupported BKS format')
        source = (path.parent / raw['instance']).resolve()
        if hashlib.sha256(source.read_bytes()).hexdigest() != raw['instance_sha256']:
            raise ValueError('The instance has changed since this BKS was saved')
        settings = raw.get('instance_settings', {})
        instance = load_instance(source, m=settings.get('m'), gamma=settings.get('gamma'))
        saved = raw['solution']
        routes = {int(k): list(r) for k, r in saved['routes'].items()}
        packing = {int(k): [Placement(p['customer'], tuple(p['position']), tuple(p['dims']))
                           for p in boxes] for k, boxes in saved['packing'].items()}
        vehicles = set(instance['vehicles'])
        if set(routes) != vehicles or set(packing) != vehicles:
            raise ValueError('BKS vehicle IDs do not match the instance')
        served = []
        for k, route in routes.items():
            if route != [0] and (len(route) < 3 or route[0] != 0 or route[-1] != 0):
                raise ValueError(f'Truck {k}: route must start and end at the depot')
            customers = route[1:-1]
            if any(type(i) is not int or i not in instance['items'] for i in customers):
                raise ValueError(f'Truck {k}: invalid customer in route')
            if Counter(customers) != Counter(p.customer for p in packing[k]):
                raise ValueError(f'Truck {k}: route and packing do not match')
            served.extend(customers)
            for p in packing[k]:
                if type(p.customer) is not int or p.customer not in instance['items']:
                    raise ValueError('Invalid packed customer')
                if len(p.position) != 3 or len(p.dims) != 3:
                    raise ValueError('Positions and dimensions must have three coordinates')
                if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                       for x in (*p.position, *p.dims)):
                    raise ValueError('Packing coordinates must be finite numbers')
                if sorted(p.dims) != sorted(instance['items'][p.customer]):
                    raise ValueError(f'Customer {p.customer}: invalid box rotation/dimensions')
        if len(served) != len(set(served)):
            raise ValueError('A customer occurs more than once')
        if Counter(saved['served']) != Counter(served):
            raise ValueError('Saved served customers do not match the routes')
        revenue = sum(instance['revenues'][i] for i in served)
        cost = sum(instance['costs'][a, b] for r in routes.values() for a, b in zip(r, r[1:]))
        for name, actual in [('revenue', revenue), ('travel_cost', cost), ('objective', revenue-cost)]:
            if not math.isfinite(saved[name]) or not math.isclose(saved[name], actual, rel_tol=1e-9, abs_tol=1e-7):
                raise ValueError(f'Saved {name} does not match the instance/routes')
        assignments = {i: k for k, r in routes.items() for i in r[1:-1]}
        solution = Solution(revenue-cost, revenue, cost, routes, packing, sorted(served),
                            tuple(assignments.get(i, 0) for i in sorted(instance['items'])),
                            tuple(range(instance['n'])), is_feasible=True,
                            constraint_violation=0.0, overlap_violation=0.0,
                            boundary_violation=0.0, capacity_violation=0.0,
                            overlap_box_count=0)
        validate_solution(instance, solution)
        return instance, solution
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Malformed BKS file: {exc}') from exc


def save_bks(path, instance, solution):
    """Save a feasible incumbent atomically, checking it with the BKS loader first.

    The source instance remains external; its relative path and fingerprint,
    plus the effective run settings, allow the same problem to be restored.
    """
    path = Path(path).expanduser().resolve()
    source = Path(instance['source']).expanduser().resolve()
    if path == source:
        raise ValueError('The BKS destination must not overwrite the instance')
    if solution.is_feasible is False:
        raise ValueError('An infeasible solution cannot be saved as a BKS')
    restored = load_instance(source, m=instance['m'], gamma=instance['gamma'])
    for key in ('vehicles', 'items', 'coords', 'weights', 'weight_capacity', 'revenues', 'costs'):
        if restored[key] != instance[key]:
            raise ValueError('The instance has changed since this solution was generated')
    raw = dict(
        format='3dkp-cvrp-bks-v1',
        instance=os.path.relpath(source, path.parent),
        instance_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        instance_settings=dict(m=instance['m'], gamma=instance['gamma']),
        solution=dict(
            objective=solution.objective, revenue=solution.revenue,
            travel_cost=solution.travel_cost, routes=solution.routes,
            packing={k: [dict(customer=p.customer, position=p.position, dims=p.dims)
                         for p in boxes] for k, boxes in solution.packing.items()},
            served=solution.served,
        ),
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                         dir=path.parent, suffix='.bks.json', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(raw, handle, indent=2, allow_nan=False)
            handle.write('\n')
        load_bks(temporary)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
