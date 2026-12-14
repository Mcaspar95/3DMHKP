"""Warm-startable, affected-vehicle large-neighborhood search.

All shared incumbents are validated feasible solutions. Internal priorities and
vehicle pools may contain rejected customers. No BKS/reference routes are read.
"""
from __future__ import annotations

from rotation_policy import rotation_policy
import math
import random
import time
from dataclasses import dataclass, replace
from itertools import permutations

from constructive_heuristics import run_heuristic
from metaheuristics import Decoder, Placement, Solution, validate_solution

AXES = tuple(permutations(range(3)))


def validate_incumbent(instance, solution):
    """Check exchanged states, including geometry metadata and multiplicities."""
    vehicles = set(instance['vehicles'])
    if set(solution.routes) != vehicles or set(solution.packing) != vehicles:
        raise ValueError('Incumbent must contain every vehicle')
    ids = []
    for v in vehicles:
        route = solution.routes[v]
        if route != [0] and (len(route) < 3 or route[0] != 0 or route[-1] != 0):
            raise ValueError('Invalid incumbent route')
        boxes = solution.packing[v]
        if sorted(route[1:-1]) != sorted(p.customer for p in boxes):
            raise ValueError('Incumbent route/packing multiplicities differ')
        for p in boxes:
            if p.customer not in instance['items'] or sorted(p.dims) != sorted(instance['items'][p.customer]):
                raise ValueError('Invalid incumbent item orientation')
            if len(p.position) != 3 or any(not math.isfinite(x) for x in (*p.position, *p.dims)):
                raise ValueError('Invalid incumbent coordinates')
            ids.append(p.customer)
    if len(ids) != len(set(ids)) or sorted(ids) != sorted(solution.served):
        raise ValueError('Invalid incumbent served customers')
    revenue = sum(instance['revenues'][i] for i in ids)
    cost = sum(instance['costs'][a, b] for r in solution.routes.values() for a, b in zip(r, r[1:])) if instance.get('gamma', 1) else 0.0
    if not all(math.isclose(actual, reported) for actual, reported in
               ((revenue, solution.revenue), (cost, solution.travel_cost), (revenue-cost, solution.objective))):
        raise ValueError('Invalid incumbent totals')
    validate_solution(instance, solution)


@dataclass
class SearchState:
    pools: dict
    axes: dict
    solution: Solution


class IntegratedSearch:
    """Persistent search session; advance() spends an additional wall-clock slice.

    Deadlines are cooperative at constructor/vehicle boundaries. A small final
    reserve covers validation; use the benchmark's process guard for a hard cap.
    """
    def __init__(self, instance, seed=42, warm_start=None, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        self.instance = instance
        self.rng = random.Random(seed)
        self.seed = seed
        self.decoder = Decoder(instance)
        self.axis_decoders = {}
        self.customers = sorted(instance['items'])
        self.vehicles = sorted(instance['vehicles'])
        self.revenues = instance['revenues']
        self.volumes = {i: math.prod(d) for i, d in instance['items'].items()}
        self.cache = {}
        self.steps = 0
        self.elapsed = 0.0
        self.history = []
        self.stats = {name: {'attempts': 0, 'accepted': 0, 'improvements': 0}
                      for name in ('priority', 'exchange', 'relocate', 'ruin', 'axes', 'shape_swap')}
        self.best = self._solution({v: [] for v in self.vehicles})
        if warm_start is not None:
            validate_incumbent(instance, warm_start)
            if warm_start.objective > self.best.objective:
                self.best = warm_start
        self.current = self._state(self.best)
        self.elite = [self.current]
        self.initialized = False
        self.initial_objective = self.best.objective

    def _state(self, solution):
        pools = {v: [p.customer for p in solution.packing[v]] for v in self.vehicles}
        assigned = set(solution.served)
        for i in self.customers:
            if i not in assigned:
                v = min(self.vehicles, key=lambda k: self._insertion(i, solution.routes[k]))
                pools[v].append(i)
        return SearchState(pools, {v: AXES[0] for v in self.vehicles}, solution)

    def _insertion(self, customer, route):
        if not self.decoder.routing_enabled:
            return 0.0
        c = self.instance['costs']
        route = [i for i in route if i != customer]
        if len(route) < 3:
            return c[0, customer] + c[customer, 0]
        return min(c[a, customer] + c[customer, b] - c[a, b]
                   for a, b in zip(route, route[1:]))

    def _solution(self, packing, old=None, affected=None):
        packing = dict(packing)
        routes = {} if old is None else dict(old.routes)
        for v in (self.vehicles if affected is None else affected):
            ids = {p.customer for p in packing[v]}
            route = [0]
            if old is not None:
                route += [i for i in old.routes[v][1:-1] if i in ids]
            remaining = ids - set(route)
            if len(route) > 1:
                route.append(0)
            for i in sorted(remaining, key=lambda i: -self.revenues[i]):
                if len(route) == 1:
                    route = [0, i, 0]
                elif self.decoder.routing_enabled:
                    c = self.instance['costs']
                    index = min(range(1, len(route)), key=lambda j:
                                c[route[j-1], i] + c[i, route[j]] - c[route[j-1], route[j]])
                    route.insert(index, i)
                else:
                    route.insert(-1, i)
            if self.decoder.routing_enabled:
                route = self.decoder._two_opt(route)
                # Reject visits whose removal saves more travel than their revenue.
                c = self.instance['costs']
                while len(route) > 2:
                    gains = [(c[a, i]+c[i, b]-c.get((a, b), 0)-self.revenues[i], j)
                             for j, (a, i, b) in enumerate(zip(route, route[1:], route[2:]), 1)]
                    gain, j = max(gains)
                    if gain <= 0:
                        break
                    route.pop(j)
                    if len(route) == 2:
                        route = [0]
                    route = self.decoder._two_opt(route)
                retained = set(route)
                packing[v] = [p for p in packing[v] if p.customer in retained]
            routes[v] = route
        served = sorted(p.customer for ps in packing.values() for p in ps)
        revenue = sum(self.revenues[i] for i in served)
        cost = sum(self.decoder._route_cost(r) for r in routes.values()) if self.decoder.routing_enabled else 0.0
        assigned = {p.customer: v for v, ps in packing.items() for p in ps}
        return Solution(revenue-cost, revenue, cost, routes, packing, served,
                        tuple(assigned.get(i, 0) for i in self.customers),
                        tuple(range(len(self.customers))), is_feasible=True)

    def _pack(self, vehicle, pool, axes):
        container = self.instance['vehicles'][vehicle]
        key = (tuple(container), tuple(pool), axes)
        if key in self.cache:
            return self.cache[key]
        # Permuting the coordinate frame varies the native decoder's tie breaks.
        decoder = self.axis_decoders.get(axes)
        if decoder is None:
            data = dict(self.instance)
            data['items'] = {i: tuple(d[a] for a in axes) for i, d in self.instance['items'].items()}
            decoder = Decoder(data)
            self.axis_decoders[axes] = decoder
        packed = decoder._greedy_pack(pool, tuple(container[a] for a in axes))
        inverse = tuple(axes.index(a) for a in range(3))
        result = [Placement(p.customer, tuple(p.position[a] for a in inverse),
                            tuple(p.dims[a] for a in inverse)) for p in packed]
        if len(self.cache) >= 10000:
            self.cache.clear()
        self.cache[key] = result
        return result

    def _record(self, state, started, callback):
        solution = state.solution
        if solution.objective > self.best.objective:
            validate_incumbent(self.instance, solution)
            self.best = solution
            self.history.append({'seconds': self.elapsed + time.monotonic()-started,
                                 'objective': solution.objective, 'served': len(solution.served)})
            if callback:
                callback(replace(solution, search_steps=self.steps,
                                 elapsed_seconds=self.history[-1]['seconds']))
        signature = tuple(tuple(sorted(p.customer for p in solution.packing[v])) for v in self.vehicles)
        if all(signature != tuple(tuple(sorted(p.customer for p in s.solution.packing[v]))
                                 for v in self.vehicles) for s in self.elite):
            self.elite.append(state)
            self.elite.sort(key=lambda s: s.solution.objective, reverse=True)
            del self.elite[8:]

    def _proposal(self):
        rng = self.rng
        old = self.current
        pools = {v: list(ids) for v, ids in old.pools.items()}
        axes = dict(old.axes)
        available = [v for v in self.vehicles if pools[v]]
        if not available:
            return 'priority', pools, axes, set()
        v = rng.choice(available)
        operators = ['priority', 'exchange', 'relocate', 'ruin', 'axes']
        weights = [4, 2, 3, 2, 1]
        if len(self.vehicles) > 1:
            operators.append('shape_swap')
            weights.append(5)
        name = rng.choices(operators, weights=weights)[0]
        affected = {v}
        if name == 'shape_swap':
            served = [(v, p.customer) for v, boxes in old.solution.packing.items() for p in boxes]
            item_weights = self.instance.get('weights', {})
            capacity = self.instance.get('weight_capacity')
            loads = {v: sum(item_weights.get(p.customer, 0) for p in boxes)
                     for v, boxes in old.solution.packing.items()}
            pairs = [(v, a, w, b) for index, (v, a) in enumerate(served)
                     for w, b in served[index+1:] if v != w
                     and (sorted(self.instance['items'][a]) == sorted(self.instance['items'][b]) if self.instance.get('allow_rotations', True) else tuple(self.instance['items'][a]) == tuple(self.instance['items'][b]))
                     and (capacity is None or
                          (loads[v]-item_weights.get(a, 0)+item_weights.get(b, 0) <= capacity+1e-9
                           and loads[w]-item_weights.get(b, 0)+item_weights.get(a, 0) <= capacity+1e-9))]
            if pairs:
                v, a, w, b = rng.choice(pairs)
                pools[v][pools[v].index(a)] = b
                pools[w][pools[w].index(b)] = a
                affected = {v, w}
            else:
                affected = set()
        elif name == 'axes':
            axes[v] = rng.choice(AXES)
        elif name == 'priority' or (len(self.vehicles) == 1 and name in ('exchange', 'relocate')):
            name = 'priority'
            pool = pools[v]
            outsiders = [i for i in pool if i not in old.solution.served]
            if outsiders and rng.random() < .55:
                incoming = rng.sample(outsiders, min(len(outsiders), rng.randint(1, 3)))
            else:
                incoming = rng.sample(pool, min(len(pool), rng.randint(1, 5)))
            pool[:] = [i for i in pool if i not in incoming]
            index = rng.randrange(len(pool)+1)
            pool[index:index] = incoming
        elif name == 'exchange' and len(self.vehicles) > 1:
            w = rng.choice([k for k in self.vehicles if k != v])
            if pools[w]:
                a, b = rng.choice(pools[v]), rng.choice(pools[w])
                ia, ib = pools[v].index(a), pools[w].index(b)
                pools[v][ia], pools[w][ib] = b, a
                affected.add(w)
        elif name == 'relocate' and len(self.vehicles) > 1:
            i = rng.choice(pools[v])
            targets = [w for w in self.vehicles if w != v]
            w = min(targets, key=lambda k: self._insertion(i, old.solution.routes[k]) + rng.random()*20)
            pools[v].remove(i)
            pools[w].insert(rng.randrange(len(pools[w])+1), i)
            affected.add(w)
        else:
            name = 'ruin'
            # Joint route-related removal and profit-aware reinsertion priorities.
            pivot = rng.choice(pools[v])
            count = rng.randint(2, min(12, max(2, len(self.customers))))
            if self.decoder.routing_enabled:
                ids = sorted(self.customers, key=lambda i: 0 if i == pivot else
                             self.instance['costs'][pivot, i])[:count]
            else:
                ids = rng.sample(pools[v], min(count, len(pools[v])))
            for k in self.vehicles:
                if any(i in pools[k] for i in ids):
                    affected.add(k)
                    pools[k] = [i for i in pools[k] if i not in ids]
            rng.shuffle(ids)
            for i in ids:
                w = min(self.vehicles, key=lambda k: self._insertion(i, old.solution.routes[k]) +
                        rng.random() * (40 if self.decoder.routing_enabled else 1))
                pools[w].insert(rng.randrange(min(5, len(pools[w]))+1), i)
                affected.add(w)
        return name, pools, axes, affected

    def advance(self, seconds=300, progress_callback=None, stop_callback=None):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('seconds must be finite and positive')
        started = time.monotonic()
        deadline = started + seconds
        # Proposals are transactional: discard a partially evaluated proposal.
        reserve = min(.05, seconds*.05)
        def stopped():
            return time.monotonic() >= deadline-reserve or (stop_callback and stop_callback())
        if not self.initialized and self.customers:
            for name in ('Greedy revenue', 'Constructive knapsack', 'VLSI greedy profit', 'VLSI greedy density'):
                if stopped():
                    break
                solution = run_heuristic(self.instance, name, self.seed)
                state = self._state(solution)
                self._record(state, started, progress_callback)
            self.current = self._state(self.best)
            self.initial_objective = self.best.objective
            self.initialized = True
        attempts_since_best = 0
        next_restart = started + min(1.0, seconds/5)
        restarts = 0
        while not stopped() and self.customers:
            if len(self.vehicles) > 1 and time.monotonic() >= next_restart:
                restarts += 1
                solution = run_heuristic(self.instance, 'Constructive knapsack',
                                         (self.seed or 0)+restarts)
                state = self._state(solution)
                self._record(state, started, progress_callback)
                self.current = state
                next_restart = time.monotonic()+1.0
                if stopped():
                    break
            name, pools, axes, affected = self._proposal()
            packing = dict(self.current.solution.packing)
            for v in sorted(affected):
                if stopped():
                    break
                if name == 'shape_swap':
                    removed = set(self.current.pools[v])-set(pools[v])
                    added = set(pools[v])-set(self.current.pools[v])
                    a, b = next(iter(removed)), next(iter(added))
                    packing[v] = [replace(p, customer=b) if p.customer == a else p
                                  for p in packing[v]]
                else:
                    packing[v] = self._pack(v, pools[v], axes[v])
                if len(self.vehicles) > 1 and name in ('relocate', 'exchange', 'ruin'):
                    deeper = self.decoder._solve_knapsack(
                        pools[v], self.instance['vehicles'][v],
                        deadline=min(deadline-reserve, time.monotonic()+.02))
                    # Compare packing alternatives using the affected route's net value.
                    alternatives = [packing[v], deeper]
                    packing[v] = max(alternatives, key=lambda boxes: self._solution(
                        {**packing, v: boxes}, self.current.solution, {v}).objective)
            else:
                solution = self._solution(packing, self.current.solution, affected)
                if stopped():
                    break
                proposal = SearchState(pools, axes, solution)
                self.steps += 1
                stat = self.stats[name]
                stat['attempts'] += 1
                improvement = solution.objective > self.best.objective
                fraction = min(1.0, (time.monotonic()-started)/seconds)
                # Moderate deterioration, with decreasing temperature per slice.
                temperature = max(1.0, abs(self.best.objective)*.002*(1-fraction))
                delta = solution.objective - self.current.solution.objective
                if delta >= 0 or self.rng.random() < math.exp(max(-700, delta/temperature)):
                    self.current = proposal
                    stat['accepted'] += 1
                if improvement:
                    stat['improvements'] += 1
                self._record(proposal, started, progress_callback)
                attempts_since_best = 0 if improvement else attempts_since_best+1
                if attempts_since_best >= 300:
                    self.current = self.rng.choice(self.elite)
                    attempts_since_best = 0
                continue
            break
        validate_incumbent(self.instance, self.best)
        self.elapsed += time.monotonic()-started
        return replace(self.best, search_steps=self.steps, elapsed_seconds=self.elapsed)


def integrated_search(instance, time_limit=300, seed=42, warm_start=None,
                      progress_callback=None, stop_callback=None, allow_rotations=None):
    """Convenience wrapper; initialization is charged to the requested budget."""
    instance = rotation_policy(instance, allow_rotations)
    started = time.monotonic()
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be finite and positive')
    session = IntegratedSearch(instance, seed=seed, warm_start=warm_start)
    remaining = time_limit - (time.monotonic()-started)
    result = session.best if remaining <= 0 else session.advance(
        remaining, progress_callback=progress_callback, stop_callback=stop_callback)
    return replace(result, elapsed_seconds=time.monotonic()-started)
