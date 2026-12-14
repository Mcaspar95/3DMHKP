"""Certified routing completion inequalities, computed only from instance data.

All certificate arithmetic is integral. No known tour optimum is assumed.
Directed matrices use a minimum outgoing-edge bound; symmetric matrices also
use minimum 1-trees with integer node potentials (Held-Karp relaxation).
"""
import logging
import math
import time

LOG = logging.getLogger(__name__)


def tsp_lower_bound(costs, nodes, deadline=math.inf, stop_callback=None):
    if len(nodes) < 2:
        return 0
    lower = sum(min(costs[a,b] for b in nodes if a != b) for a in nodes)
    if len(nodes) == 2 or any(costs[a,b] != costs[b,a] for a in nodes for b in nodes if a != b):
        return lower
    # Fixed-point integer potentials allow fractional steps without rounding
    # any certificate down incorrectly.
    scale = 100
    costs = {edge:int(value)*scale for edge,value in costs.items()}
    lower *= scale
    # A nearest-neighbor tour is used only to choose subgradient step sizes.
    remaining = set(nodes[1:]); last = nodes[0]; upper = 0
    while remaining:
        nxt = min(remaining, key=lambda b: (costs[last,b], b))
        upper += costs[last,nxt]; remaining.remove(nxt); last = nxt
    upper += costs[last,nodes[0]]
    potentials = dict.fromkeys(nodes, 0)
    factor = 2.0
    for iteration in range(600):
        if time.monotonic() >= deadline or (stop_callback and stop_callback()):
            break
        def weight(a,b): return costs[a,b] + potentials[a] + potentials[b]
        # Prim MST on all nodes except the root, plus its two cheapest edges.
        root = nodes[0]; rest = nodes[1:]; visited = {rest[0]}
        nearest = {b:(weight(rest[0],b),rest[0]) for b in rest[1:]}
        edges = []
        while nearest:
            b = min(nearest, key=lambda b:(nearest[b][0],b))
            value,a = nearest.pop(b); edges.append((a,b,value)); visited.add(b)
            for j in nearest:
                if weight(b,j) < nearest[j][0]: nearest[j] = (weight(b,j),b)
        for b in sorted(rest, key=lambda b:(weight(root,b),b))[:2]:
            edges.append((root,b,weight(root,b)))
        degrees = dict.fromkeys(nodes,0)
        for a,b,_ in edges: degrees[a] += 1; degrees[b] += 1
        value = sum(w for _,_,w in edges) - 2*sum(potentials.values())
        lower = max(lower,value)
        norm = sum((degrees[a]-2)**2 for a in nodes)
        if not norm or lower >= upper: break
        step = max(1,int(factor*(upper-value)/norm))
        for a in nodes: potentials[a] += step*(degrees[a]-2)
        if iteration % 30 == 29: factor *= .65
    return (int(lower)+scale-1)//scale


def completion_rows(instance, incumbent, deadline=math.inf, stop_callback=None):
    ids = sorted(instance['items']); nodes = [0]+ids; costs = {edge:int(value) for edge,value in instance['costs'].items()}
    lower = tsp_lower_bound(costs,nodes,deadline,stop_callback)
    # Concatenating two depot routes replaces a->0->b by a->b.
    delta = max([0]+[costs[a,b]-costs[a,0]-costs[0,b] for a in ids for b in ids if a != b])
    allowance = max(0,len(instance['vehicles'])-1)*delta
    revenues = {i:int(instance['revenues'][i]) for i in ids}
    budgets = []
    if ids and min(revenues.values()) >= 0:
        cap = max(0,sum(revenues.values())-int(incumbent))
        # Anchors change only at revenue values. Include the incumbent loss
        # budget; no assumption about multiples of a particular revenue.
        budgets = sorted({min(cap,r-1) for r in revenues.values() if r > 0} | {cap})
    rows = []
    for budget in [None]+budgets:
        if time.monotonic() >= deadline or (stop_callback and stop_callback()): break
        anchors = [0]+([a for a in ids if revenues[a] > budget] if budget is not None else [])
        bounds = {}
        for i in ids:
            if i in anchors:
                bounds[i] = 0  # It cannot be omitted under this guard.
                continue
            values = []
            for a in anchors:
                increments = [costs[a,i]+costs[i,j]-costs[a,j] for j in nodes if j not in (a,i)]
                if a == 0:
                    # Also covers reinserting into the empty depot-only tour.
                    increments.append(costs[0,i]+costs[i,0])
                values.append(max(increments))
            bounds[i] = min(values)
        rows.append((budget,bounds))
    return dict(tsp_lower=lower,merge_allowance=allowance,rows=rows)


def add_completion_bounds(model, instance, y, arcs, incumbent, deadline=math.inf, stop_callback=None):
    certificate = completion_rows(instance,incumbent,deadline,stop_callback)
    ids = sorted(instance['items'])
    omitted = {i:1-sum(y[k,i] for k in instance['vehicles']) for i in ids}
    lost = sum(int(instance['revenues'][i])*omitted[i] for i in ids)
    travel = sum(int(instance['costs'][a,b])*v for (k,a,b),v in arcs.items())
    floor = certificate['tsp_lower']-certificate['merge_allowance']
    for budget,bounds in certificate['rows']:
        cut = model.add(travel+sum(bounds[i]*omitted[i] for i in ids) >= floor)
        if budget is not None:
            guard = model.new_bool_var(f'completion_budget_{budget}')
            model.add(lost <= budget).only_enforce_if(guard)
            model.add(lost >= budget+1).only_enforce_if(guard.Not())
            cut.only_enforce_if(guard)
    LOG.info('Routing bounds: TSP lower=%s, merge allowance=%s, completion rows=%s',
             certificate['tsp_lower'],certificate['merge_allowance'],len(certificate['rows']))
    return certificate
