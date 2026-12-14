"""Resumable complete search for one truck's optional packing-and-tour problem.

Arithmetic uses integers or exact rationals of the supplied decimal values.
Every pending node covers an unresolved region and carries a valid upper bound.
Packing feasibility enumerates orientations and separating-axis disjunctions;
it does not treat an exhausted extreme-point heuristic as an infeasibility proof.
"""
from rotation_policy import rotation_policy
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
import math
import time

from metaheuristics import Placement


def number(value):
    if isinstance(value, (int, Fraction)):
        return value
    return int(value) if value.is_integer() else Fraction(str(value))


def upward(value):
    result = float(value)
    return math.nextafter(result, math.inf) if Fraction.from_float(result) < value else result


def fractional(profits, sizes, capacity):
    value = 0
    for i in sorted(profits, key=lambda i: Fraction(profits[i])/sizes[i]
                    if sizes[i] else math.inf, reverse=True):
        if profits[i] <= 0:
            continue
        if not sizes[i]:
            value += profits[i]
        else:
            used = min(capacity, sizes[i])
            value += Fraction(profits[i])*used/sizes[i]
            capacity -= used
    return value


class PackingFrontier:
    """Depth-first orientation/separation feasibility search; one step is atomic."""
    def __init__(self, items, container, ids, allow_rotations=True):
        self.ids = tuple(sorted(ids, key=lambda i: (-math.prod(items[i]), i)))
        self.items, self.container = items, container
        self.choices = {i: tuple(sorted({d for d in (permutations(items[i]) if allow_rotations else (tuple(items[i]),))
                         if all(x <= c for x, c in zip(d, container))})) for i in self.ids}
        self.pending = [((), ((), (), ()))]
        self.packing = None
        self.steps = 0

    def _coordinates(self, dims, edges):
        n = len(dims)
        coordinates = [[0, 0, 0] for _ in dims]
        for axis in range(3):
            successors = [[] for _ in dims]
            indegree = [0]*n
            for i, j in edges[axis]:
                successors[i].append(j)
                indegree[j] += 1
            ready = [i for i in range(n) if not indegree[i]]
            count = 0
            while ready:
                i = ready.pop()
                count += 1
                end = coordinates[i][axis]+dims[i][axis]
                if end > self.container[axis]:
                    return None
                for j in successors[i]:
                    coordinates[j][axis] = max(coordinates[j][axis], end)
                    indegree[j] -= 1
                    if not indegree[j]:
                        ready.append(j)
            if count != n:  # Positive-length cycle cannot fit.
                return None
        return coordinates

    def step(self):
        if not self.pending or self.packing is not None:
            return
        dims, edges = self.pending.pop()
        self.steps += 1
        if len(dims) < len(self.ids):
            for choice in reversed(self.choices[self.ids[len(dims)]]):
                # Every pair must admit separation along at least one axis.
                if all(any(old[a]+choice[a] <= self.container[a] for a in range(3))
                       for old in dims):
                    self.pending.append((dims+(choice,), edges))
            return
        coordinates = self._coordinates(dims, edges)
        if coordinates is None:
            return
        pair = next(((i, j) for i in range(len(dims)) for j in range(i+1, len(dims))
                     if all(coordinates[i][a] < coordinates[j][a]+dims[j][a] and
                            coordinates[j][a] < coordinates[i][a]+dims[i][a]
                            for a in range(3))), None)
        if pair is None:
            self.packing = tuple(Placement(i, tuple(p), d)
                                 for i, p, d in zip(self.ids, coordinates, dims))
            self.pending.clear()
            return
        i, j = pair
        # Any feasible completion must satisfy one of these six disjunctions.
        for axis in reversed(range(3)):
            for left, right in ((j, i), (i, j)):
                child = list(edges)
                child[axis] = edges[axis]+((left, right),)
                self.pending.append((dims, tuple(child)))


@dataclass
class Node:
    kind: str
    upper: object
    state: object


class AllocationSearch:
    def __init__(self, instance, vehicle, pool, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        pool = tuple(sorted(set(pool)))
        if 0 in pool:
            raise ValueError('Customer 0 is reserved for the depot')
        self.allow_rotations = instance.get("allow_rotations", True)
        self.container = tuple(map(number, instance['vehicles'][vehicle]))
        self.items = {i: tuple(map(number, instance['items'][i])) for i in pool}
        self.revenues = {i: number(instance['revenues'][i]) for i in pool}
        self.weights = {i: number(instance.get('weights', {}).get(i, 0)) for i in pool}
        cap = instance.get('weight_capacity')
        self.capacity = None if cap is None else number(cap)
        self.routing = bool(instance.get('gamma', 1))
        self.ids = tuple(sorted((i for i in pool if
                         all(x <= y for x, y in zip(sorted(self.items[i]), sorted(self.container)))
                         and (self.capacity is None or self.weights[i] <= self.capacity)),
                         key=lambda i: (-self.revenues[i], i)))
        nodes = (0, *self.ids)
        self.costs = {(i,j): number(instance['costs'][i,j]) if self.routing else 0
                      for i in nodes for j in nodes if i != j}
        self.volumes = {i: math.prod(self.items[i]) for i in self.ids}
        self.volume = math.prod(self.container)
        self.lower = 0
        self.packing, self.tour = (), (0,)
        self.steps = self.packing_steps = self.tour_steps = self.selection_steps = 0
        upper = self._selection_bound((), self.ids)
        self.pending = [Node('select', upper, ((), self.ids))] if upper > 0 else []

    @property
    def upper(self):
        return upward(max([self.lower]+[n.upper for n in self.pending]))

    @property
    def complete(self):
        return not self.pending

    def _selection_bound(self, selected, remaining):
        volume = self.volume-sum(self.volumes[i] for i in selected)
        weight = None if self.capacity is None else self.capacity-sum(self.weights[i] for i in selected)
        if volume < 0 or (weight is not None and weight < 0):
            return None
        allowed = (0, *selected, *remaining)
        if len(allowed) == 1:
            return 0
        # Each visited node pays half its incoming and outgoing arc; include the
        # depot, but preserve the empty-service alternative when selected is empty.
        charge = {i: Fraction(min(self.costs[i,j] for j in allowed if i != j)+
                              min(self.costs[j,i] for j in allowed if i != j), 2)
                  for i in allowed}
        fixed = sum(self.revenues[i]-charge[i] for i in selected)-charge[0]
        profits = {i: self.revenues[i]-charge[i] for i in remaining}
        extra = fractional(profits, self.volumes, volume)
        if weight is not None:
            extra = min(extra, fractional(profits, self.weights, weight))
        bound = fixed+extra
        return max(0, bound) if not selected else bound

    def _tour_bound(self, path, remaining, cost, revenue):
        if not remaining:
            return revenue-cost-self.costs[path[-1],0]
        sources, targets = (path[-1], *remaining), (*remaining, 0)
        outgoing = sum(min(self.costs[i,j] for j in targets if i != j) for i in sources)
        incoming = sum(min(self.costs[i,j] for i in sources if i != j) for j in targets)
        return revenue-cost-max(outgoing, incoming)

    def offer(self, packing, tour):
        """Accept only a witness feasible in the exact decimal model for pruning."""
        packing, tour = tuple(packing), tuple(tour)
        ids = tuple(p.customer for p in packing)
        if len(set(ids)) != len(ids) or not set(ids) <= set(self.ids):
            return False
        if not ids:
            return False
        if len(tour) < 3 or tour[0] != 0 or tour[-1] != 0 or sorted(tour[1:-1]) != sorted(ids):
            return False
        if self.capacity is not None and sum(self.weights[i] for i in ids) > self.capacity:
            return False
        boxes = tuple(Placement(p.customer, tuple(map(number, p.position)), tuple(map(number, p.dims)))
                      for p in packing)
        for k, p in enumerate(boxes):
            if len(p.position) != 3 or sorted(p.dims) != sorted(self.items[p.customer]) or any(
                    p.position[a] < 0 or p.position[a]+p.dims[a] > self.container[a] for a in range(3)):
                return False
            if any(all(p.position[a] < q.position[a]+q.dims[a] and
                       q.position[a] < p.position[a]+p.dims[a] for a in range(3)) for q in boxes[:k]):
                return False
        value = sum(self.revenues[i] for i in ids)-sum(self.costs[a,b] for a,b in zip(tour,tour[1:]))
        if value <= self.lower:
            return False
        self.lower, self.packing, self.tour = value, boxes, tour
        self.pending = [node for node in self.pending if node.upper > value]
        return True

    def _routes(self, packing, upper):
        ids = tuple(p.customer for p in packing)
        revenue = sum(self.revenues[i] for i in ids)
        if not self.routing:
            self.offer(packing, (0, *ids, 0))
        else:
            bound = min(upper, self._tour_bound((0,), ids, 0, revenue))
            if bound > self.lower:
                self.pending.append(Node('tour', bound, (packing, (0,), ids, 0, revenue)))

    def _step(self):
        node = self.pending.pop()
        if node.upper <= self.lower:
            return
        self.steps += 1
        if node.kind == 'select':
            self.selection_steps += 1
            selected, remaining = node.state
            if remaining:
                item, tail = remaining[0], remaining[1:]
                children = []
                for ids in (selected, selected+(item,)):
                    upper = self._selection_bound(ids, tail)
                    if upper is not None and min(upper, node.upper) > self.lower:
                        children.append(Node('select', min(upper, node.upper), (ids, tail)))
                self.pending.extend(sorted(children, key=lambda n: n.upper))
            elif selected:
                known = {p.customer:p for p in self.packing}
                if set(selected) <= set(known):
                    self._routes(tuple(known[i] for i in selected), node.upper)
                else:
                    self.pending.append(Node('pack', node.upper,
                                             PackingFrontier(self.items, self.container, selected, self.allow_rotations)))
        elif node.kind == 'pack':
            self.packing_steps += 1
            job = node.state
            job.step()
            if job.packing is not None:
                self._routes(job.packing, node.upper)
            elif job.pending:
                self.pending.append(node)  # UNKNOWN retains its bound and continuation.
        else:
            self.tour_steps += 1
            packing, path, remaining, cost, revenue = node.state
            if not remaining:
                self.offer(packing, (*path, 0))
                return
            children = []
            for item in remaining:
                tail = tuple(i for i in remaining if i != item)
                child_path, child_cost = (*path, item), cost+self.costs[path[-1],item]
                bound = min(node.upper, self._tour_bound(child_path, tail, child_cost, revenue))
                if bound > self.lower:
                    children.append(Node('tour', bound, (packing, child_path, tail, child_cost, revenue)))
            self.pending.extend(sorted(children, key=lambda n: n.upper))

    def advance(self, seconds, stop_callback=None, max_steps=None):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('seconds must be finite and positive')
        if max_steps is not None and (not isinstance(max_steps, int) or max_steps < 0):
            raise ValueError('max_steps must be a nonnegative integer')
        deadline = time.monotonic()+seconds
        count = 0
        while self.pending and time.monotonic() < deadline and not (stop_callback and stop_callback()):
            if max_steps is not None and count >= max_steps:
                break
            self._step()
            count += 1
        return self.upper

    def witness(self):
        # Public repository solutions use ordinary JSON-serializable coordinates.
        return tuple(Placement(p.customer, tuple(map(float,p.position)), tuple(map(float,p.dims)))
                     for p in self.packing), self.tour
