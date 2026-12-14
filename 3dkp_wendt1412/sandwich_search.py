"""Partition SA with persistent feasible/relaxed per-truck sandwiches.

Upper bounds concern a fixed customer pool, never the global partition problem.
Costs are already scaled by the instance loader. Negative travel costs are not
supported by these relaxations. Instances are copied to isolate cache semantics.
"""
from __future__ import annotations

from rotation_policy import rotation_policy
import copy
import math
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace

from allocation_search import AllocationSearch
from integrated_search import AXES, IntegratedSearch, validate_incumbent
from metaheuristics import Solution
from population_persistent import PopulationPersistentSearch


@dataclass
class AllocationEntry:
    pool: tuple
    eligible: tuple
    lower: float
    upper: float
    packing: tuple = ()
    tour: tuple = (0,)
    order: list = field(default_factory=list)
    visits: int = 0
    refinements: int = 0
    relaxation_stage: int = 0
    version: int = 0
    seconds: float = 0.0
    inner: object = field(default=None, repr=False, compare=False)
    inner_seconds: float = 0.0
    inner_generation: int = 0
    inner_seed: int | None = None
    bound_search: object = field(default=None, repr=False, compare=False)
    bound_seconds: float = 0.

    @property
    def midpoint(self):
        return (self.lower + self.upper) / 2


def fractional_bound(profits, sizes, capacity):
    """Continuous one-resource knapsack; nonpositive profits can be omitted."""
    value = 0.0
    remaining = capacity
    for i in sorted(profits, key=lambda i: profits[i]/sizes[i] if sizes[i] else math.inf,
                    reverse=True):
        if profits[i] <= 0:
            continue
        if sizes[i] == 0:
            value += profits[i]
        else:
            fraction = min(1.0, max(0.0, remaining)/sizes[i])
            value += fraction*profits[i]
            remaining -= fraction*sizes[i]
    # Conservative floating-point allowance; no integer rounding assumptions.
    return value + 1e-10 * max(1.0, sum(abs(p) for p in profits.values()))


class SandwichSearch:
    def __init__(self, instance, seed=42, warm_start=None, initial_temperature=None,
                 cooling=None, minimum_temperature=.01, cache_limit=10000,
                 inner_population_size=4, inner_slice_seconds=.1,
                 inner_cooling_horizon=None, active_inner_limit=16,
                 inner_cotrans_probability=1., inner_cooperation_share=.25,
                 inner_repair_timeout_fallback=False,
                 inner_cooperation_temperature='fitness', inner_cooperation_min_slice=.001,
                 inner_time_share=.25, master_cooling_horizon=30., bound_share=.5,
                 bound_focus="current", bound_min_visits=3, bound_resume_first=False, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        if initial_temperature is not None and (not math.isfinite(initial_temperature) or initial_temperature <= 0):
            raise ValueError('initial_temperature must be finite and positive')
        if cooling is not None and (not math.isfinite(cooling) or not 0 < cooling <= 1):
            raise ValueError('cooling must be in (0, 1]')
        if not math.isfinite(minimum_temperature) or minimum_temperature <= 0:
            raise ValueError('minimum_temperature must be finite and positive')
        if not isinstance(cache_limit, int) or cache_limit < len(instance['vehicles']):
            raise ValueError('cache_limit must be an integer at least the truck count')
        if not isinstance(inner_population_size, int) or inner_population_size < 2:
            raise ValueError('inner_population_size must be an integer at least two')
        if not math.isfinite(inner_slice_seconds) or inner_slice_seconds <= 0:
            raise ValueError('inner_slice_seconds must be finite and positive')
        if inner_cooling_horizon is not None and (not math.isfinite(inner_cooling_horizon) or inner_cooling_horizon <= 0):
            raise ValueError('inner_cooling_horizon must be finite and positive')
        if not isinstance(active_inner_limit, int) or active_inner_limit < 1:
            raise ValueError('active_inner_limit must be a positive integer')
        if not 0 <= inner_cotrans_probability <= 1 or not 0 <= inner_cooperation_share < 1:
            raise ValueError('Invalid inner cooperation probability/share')
        if inner_cooperation_temperature not in ('fitness', 'loss'):
            raise ValueError('Invalid inner cooperation temperature')
        if not .001 <= inner_cooperation_min_slice <= .02:
            raise ValueError('Invalid inner cooperation minimum slice')
        if not math.isfinite(inner_time_share) or not 0 <= inner_time_share < 1:
            raise ValueError('inner_time_share must be in [0, 1)')
        if not math.isfinite(master_cooling_horizon) or master_cooling_horizon <= 0:
            raise ValueError('master_cooling_horizon must be finite and positive')
        if not math.isfinite(bound_share) or not 0 <= bound_share <= 1:
            raise ValueError('bound_share must be in [0, 1]')
        if bound_focus not in ('current', 'decision'):
            raise ValueError('bound_focus must be current or decision')
        self.bound_focus = bound_focus
        if isinstance(bound_min_visits, bool) or not isinstance(bound_min_visits, int) or bound_min_visits < 3:
            raise ValueError('bound_min_visits must be an integer at least three')
        if not isinstance(bound_resume_first, bool):
            raise ValueError('bound_resume_first must be a boolean')
        self.bound_min_visits = bound_min_visits
        self.bound_resume_first = bound_resume_first
        self.bound_share = bound_share
        self.active_bounds = OrderedDict()
        self.inner_time_share = inner_time_share
        self.master_cooling_horizon = master_cooling_horizon
        self.inner_wall_seconds = 0.
        self.seed = seed
        self.inner_rng = random.Random(seed)
        self.inner_slice_seconds = inner_slice_seconds
        self.inner_cooling_horizon = inner_cooling_horizon
        self.active_inner_limit = active_inner_limit
        self.active_inners = OrderedDict()
        self.inner_options = dict(population_size=inner_population_size,
                                  cotrans_probability=inner_cotrans_probability,
                                  cooperation_share=inner_cooperation_share,
                                  repair_timeout_fallback=inner_repair_timeout_fallback,
                                  cooperation_temperature=inner_cooperation_temperature,
                                  cooperation_min_slice=inner_cooperation_min_slice)
        self.cache_limit = cache_limit
        self.instance = copy.deepcopy(instance)
        self.vehicles = sorted(instance['vehicles'])
        if not self.vehicles:
            raise ValueError('At least one truck is required')
        for dims in [*instance['items'].values(), *instance['vehicles'].values()]:
            if len(dims) != 3 or any(not math.isfinite(x) or x <= 0 for x in dims):
                raise ValueError('Dimensions must be finite and positive')
        if any(not math.isfinite(r) for r in instance['revenues'].values()):
            raise ValueError('Revenues must be finite')
        self.capacity = instance.get('weight_capacity')
        if self.capacity is not None and (not math.isfinite(self.capacity) or self.capacity < 0):
            raise ValueError('Weight capacity must be finite and nonnegative')
        if any(not math.isfinite(w) or w < 0 for w in instance.get('weights', {}).values()):
            raise ValueError('Weights must be finite and nonnegative')
        if instance.get('gamma', 1) and any(not math.isfinite(c) or c < 0 for c in instance['costs'].values()):
            raise ValueError('Sandwich bounds require finite nonnegative travel costs')
        self.helper = IntegratedSearch(self.instance, seed=seed, warm_start=warm_start)
        self.rng = random.Random(seed)
        self.revenues = self.instance['revenues']
        self.volumes = {i: math.prod(d) for i, d in self.instance['items'].items()}
        self.weights = self.instance.get('weights', {})
        self.cache = OrderedDict()
        self.stats = dict(hits=0, misses=0, refinements=0, upper_improvements=0,
                          lower_improvements=0, accepted=0, evictions=0, extra_refinements=0,
                          inner_starts=0, inner_evictions=0, inner_steps=0,
                          inner_seconds=0., geometry_seeds=0, bound_seconds=0.,
                          bound_starts=0, bound_evictions=0, bound_steps=0,
                          bound_upper_improvements=0, bound_frontier_improvements=0, bound_completions=0,
                          decision_checks=0, decision_uncertain=0, decision_refinements=0,
                          decision_refined_current=0, decision_refined_proposal=0,
                          decision_resolved=0, decision_committed_flips=0,
                          decision_flip_to_accept=0, decision_flip_to_reject=0,
                          decision_committed_upper_flips=0, decision_committed_lower_flips=0,
                          decision_aborted=0, bound_admission_deferred=0,
                          bound_resume_selections=0)
        self.steps = 0
        self.elapsed = 0.0
        self.best = self.helper.best
        self.initial_objective = self.best.objective
        self.history = []
        self.cooling = cooling
        self.minimum_temperature = minimum_temperature
        self.temperature = max(minimum_temperature, initial_temperature or
                               max(1.0, .01*sum(max(0, r) for r in self.revenues.values())))
        self.initial_temperature = self.temperature
        pools = {v: [] for v in self.vehicles}
        assigned = {p.customer: v for v, boxes in self.best.packing.items() for p in boxes}
        for i in sorted(self.instance['items']):
            v = assigned.get(i)
            if v is None:
                v = self.rng.choice(self.vehicles)
            pools[v].append(i)
        self.current = {v: self._entry(v, pool) for v, pool in pools.items()}
        for v, entry in self.current.items():
            if self.best.packing[v]:
                self._offer(entry, v, self.best.packing[v], self.best.routes[v])

    def _entry(self, vehicle, pool):
        pool = tuple(sorted(pool))
        container = tuple(self.instance['vehicles'][vehicle])
        # This cache is instance-local. All other truck constraints are shared.
        key = (container, self.capacity, pool)
        if key in self.cache:
            self.stats['hits'] += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.stats['misses'] += 1
        eligible = tuple(i for i in pool if
                         all(a <= b for a, b in zip(sorted(self.instance['items'][i]), sorted(container)))
                         and (self.capacity is None or self.weights.get(i, 0) <= self.capacity))
        profits = {i: max(0, self.revenues[i]) for i in eligible}
        upper = min(sum(profits.values()), fractional_bound(profits, self.volumes, math.prod(container)))
        if self.capacity is not None:
            upper = min(upper, fractional_bound(profits, {i: self.weights.get(i, 0) for i in eligible}, self.capacity))
        entry = AllocationEntry(pool, eligible, 0.0, upper,
                                order=sorted(eligible, key=lambda i: (-self.revenues[i]/self.volumes[i], i)))
        self.cache[key] = entry
        return entry

    def _offer(self, entry, vehicle, packing, tour=None):
        if any(p.customer not in entry.pool for p in packing):
            raise ValueError('Packing contains a customer outside its allocation')
        if tour is None:
            candidate = self.helper._solution({v: list(packing) if v == vehicle else [] for v in self.vehicles})
            packing, tour = candidate.packing[vehicle], candidate.routes[vehicle]
        value = sum(self.revenues[p.customer] for p in packing) - self.helper.decoder._route_cost(tour)
        if not self.helper.decoder.routing_enabled:
            value = sum(self.revenues[p.customer] for p in packing)
        if value > entry.upper + 1e-7*max(1, abs(value)):
            raise RuntimeError('Feasible value exceeds allocation upper bound')
        if value > entry.lower:
            entry.lower = value
            entry.upper = max(entry.upper, value)  # floating-point guard only
            entry.packing, entry.tour = tuple(packing), tuple(tour)
            entry.version += 1
            self.stats['lower_improvements'] += 1
            return True
        return False

    def _tighten(self, entry, vehicle):
        if entry.relaxation_stage >= 17:
            return
        ids = entry.eligible
        profits = {i: self.revenues[i] for i in ids}
        if self.helper.decoder.routing_enabled:
            costs = self.instance['costs']
            nodes = (0, *ids)
            # Half each selected node's cheapest incoming and outgoing arc.
            # Summing omits depot contributions and therefore underestimates
            # every feasible selected-subset tour, even on directed nonmetrics.
            profits = {i: profits[i] - .5*(min(costs[i, j] for j in nodes if j != i)
                                           + min(costs[j, i] for j in nodes if j != i)) for i in ids}
        volume = math.prod(self.instance['vehicles'][vehicle])
        alpha = entry.relaxation_stage/16
        if self.capacity is None or self.capacity == 0:
            sizes = {i: self.volumes[i]/volume for i in ids}
        else:
            sizes = {i: alpha*self.volumes[i]/volume + (1-alpha)*self.weights.get(i, 0)/self.capacity for i in ids}
        bound = fractional_bound(profits, sizes, 1.0)
        if bound < entry.lower - 1e-7*max(1, abs(entry.lower)):
            raise RuntimeError('Relaxation fell below feasible allocation value')
        upper = max(entry.lower, min(entry.upper, bound))
        if upper < entry.upper:
            entry.upper = upper
            entry.version += 1
            self.stats['upper_improvements'] += 1
        entry.relaxation_stage += 1

    def _local_instance(self, entry, vehicle):
        if len(self.vehicles) == 1 and entry.pool == tuple(sorted(self.instance['items'])):
            return self.instance
        # Restrict the entire customer universe: repairs/restarts must never
        # import customers assigned to another truck.
        ids = set(entry.pool)
        nodes = ids | {0}
        data = dict(self.instance, n=len(ids), m=1,
                    vehicles={1: self.instance['vehicles'][vehicle]})
        for name in ('items', 'revenues', 'weights'):
            data[name] = {i: value for i, value in self.instance.get(name, {}).items() if i in ids}
        data['coords'] = {i: value for i, value in self.instance.get('coords', {}).items() if i in nodes}
        data['costs'] = {(a, b): value for (a, b), value in self.instance['costs'].items() if a in nodes and b in nodes}
        data.pop('source', None)
        return data

    def _inner(self, entry, vehicle):
        key = id(entry)
        if entry.inner is not None:
            self.active_inners.move_to_end(key)
            return entry.inner
        while len(self.active_inners) >= self.active_inner_limit:
            _, previous = self.active_inners.popitem(last=False)
            previous.inner = None
            self.stats['inner_evictions'] += 1
        data = self._local_instance(entry, vehicle)
        local_vehicle = next(iter(data['vehicles']))
        warm = None
        if entry.packing:
            served = sorted(p.customer for p in entry.packing)
            revenue = sum(self.revenues[i] for i in served)
            cost = self.helper.decoder._route_cost(entry.tour) if self.helper.decoder.routing_enabled else 0.
            warm = Solution(entry.lower, revenue, cost,
                            {local_vehicle: list(entry.tour)}, {local_vehicle: list(entry.packing)}, served,
                            tuple(local_vehicle if i in served else 0 for i in sorted(data['items'])),
                            tuple(range(len(data['items']))), is_feasible=True)
            validate_incumbent(data, warm)
        if entry.inner_seed is None:
            entry.inner_seed = self.seed if len(self.vehicles) == 1 else self.inner_rng.randrange(2**31)
        seed = entry.inner_seed if not entry.inner_generation else self.inner_rng.randrange(2**31)
        engine = PopulationPersistentSearch(data, seed=seed, warm_start=warm,
                                           cooling_horizon=self.inner_cooling_horizon or 30.,
                                           **self.inner_options)
        # Dropping a live trajectory retains its best witness and cooling age.
        engine.elapsed = entry.inner_seconds
        entry.inner_generation += 1
        entry.inner = engine
        self.active_inners[key] = entry
        self.stats['inner_starts'] += 1
        return engine

    def _refine_bounds(self, entry, vehicle, seconds, stopped):
        if seconds <= 0 or stopped():
            return
        started = time.monotonic()
        try:
            key = id(entry)
            created = entry.bound_search is None
            if created:
                while len(self.active_bounds) >= self.active_inner_limit:
                    _, previous = self.active_bounds.popitem(last=False)
                    previous.bound_search = None
                    self.stats['bound_evictions'] += 1
                entry.bound_search = AllocationSearch(self.instance, vehicle, entry.eligible)
                self.active_bounds[key] = entry
                self.stats['bound_starts'] += 1
            else:
                self.active_bounds.move_to_end(key)
            search = entry.bound_search
            was_complete = search.complete and not created
            search.offer(entry.packing, entry.tour)
            steps = search.steps
            before_upper = search.upper
            remaining = seconds-(time.monotonic()-started)
            if remaining > 0 and not stopped():
                search.advance(remaining, stop_callback=stopped)
            self.stats['bound_steps'] += search.steps-steps
            if search.packing:
                packing, tour = search.witness()
                self._offer(entry, vehicle, packing, tour)
            upper = search.upper
            if upper < entry.lower-1e-7*max(1., abs(entry.lower)):
                raise RuntimeError('Allocation frontier bound fell below feasible value')
            upper = max(entry.lower, min(entry.upper, upper))
            if upper < entry.upper:
                entry.upper = upper
                entry.version += 1
                self.stats['upper_improvements'] += 1
                self.stats['bound_upper_improvements'] += 1
                if search.upper < before_upper:
                    self.stats['bound_frontier_improvements'] += 1
            if search.complete and not was_complete:
                self.stats['bound_completions'] += 1
        finally:
            spent = time.monotonic()-started
            entry.bound_seconds += spent
            self.stats['bound_seconds'] += spent

    def _refine_inner(self, entry, vehicle, seconds, stopped, callback=None):
        if seconds <= 0 or stopped():
            return
        started = time.monotonic()
        engine = self._inner(entry, vehicle)
        remaining = seconds-(time.monotonic()-started)
        if remaining <= 0 or stopped():
            return
        local_vehicle = next(iter(engine.instance['vehicles']))
        before_steps, before_seconds = engine.steps, engine.elapsed
        def publish(solution):
            if self._offer(entry, vehicle, solution.packing[local_vehicle], solution.routes[local_vehicle]):
                if callback:
                    callback()
        result = engine.advance(remaining, progress_callback=publish, stop_callback=stopped)
        publish(result)
        spent = engine.elapsed-before_seconds
        entry.inner_seconds += spent
        self.stats['inner_seconds'] += spent
        self.stats['inner_steps'] += engine.steps-before_steps

    def _inherit(self, entry, previous, vehicle):
        # Retain coordinates exactly; rebuild the route because deleting a visit
        # need not reduce travel cost on a nonmetric matrix.
        retained = [p for p in previous.packing if p.customer in entry.eligible]
        if retained and self._offer(entry, vehicle, retained):
            self.stats['geometry_seeds'] += 1
            if entry.inner is not None:
                # Improve the archives without overwriting exploring members.
                engine = entry.inner
                local_vehicle = next(iter(engine.instance['vehicles']))
                member = engine.members[0]
                solution = member._solution({local_vehicle: list(entry.packing)})
                state = member._state(solution)
                now = time.monotonic()
                member._record(state, now, None)
                engine._record(state, now, None)

    def _visit(self, entry, vehicle, stopped, deadline=math.inf, *, allow_inner=True):
        entry.visits += 1
        if stopped() or entry.upper-entry.lower <= 1e-9:
            return
        started = time.monotonic()
        if entry.refinements and allow_inner:
            self._refine_inner(entry, vehicle, min(self.inner_slice_seconds,
                               max(0., deadline-time.monotonic())), stopped)
        else:
            order = list(entry.order)
            if entry.refinements % 4 == 1:
                order.sort(key=lambda i: (-self.revenues[i], i))
            elif entry.refinements % 4 == 2:
                self.rng.shuffle(order)
            elif entry.refinements and order:
                item = self.rng.choice(order)
                order.remove(item)
                order.insert(0, item)
            packing = self.helper._pack(vehicle, order, AXES[entry.refinements % len(AXES)])
            self.helper.cache.clear()
            if self._offer(entry, vehicle, packing) or not entry.refinements:
                entry.order = order
        if entry.refinements and not stopped():
            self._tighten(entry, vehicle)
        entry.refinements += 1
        self.stats['refinements'] += 1
        entry.seconds += time.monotonic()-started

    def _advance_single(self, seconds, progress_callback, stop_callback):
        started = time.monotonic()
        deadline = started+seconds
        def stopped():
            return time.monotonic() >= deadline or bool(stop_callback and stop_callback())
        vehicle = self.vehicles[0]
        entry = self.current[vehicle]
        def record():
            self.steps = entry.inner.steps
            if entry.inner.live_temperature.current is not None:
                self.temperature = entry.inner.live_temperature.current
            self._record(self.current, started, progress_callback)
        if not stopped() and entry.pool and entry.upper-entry.lower > 1e-9:
            if self.inner_cooling_horizon is None:
                self.inner_cooling_horizon = entry.inner_seconds+seconds
            # No partition decision exists. Give the original cooperative engine
            # the entire remaining slice with the original seed and instance.
            entry.visits += 1
            self._refine_inner(entry, vehicle, max(0., deadline-time.monotonic()), stopped,
                               record)
            entry.refinements += 1
            self.stats['refinements'] += 1
        self._record(self.current, started, progress_callback)
        validate_incumbent(self.instance, self.best)
        self.elapsed += time.monotonic()-started
        self.steps = self.stats['inner_steps']
        temperature = entry.inner.live_temperature.current if entry.inner is not None else None
        return replace(self.best, search_steps=self.steps, elapsed_seconds=self.elapsed, temperature=temperature)

    def _fleet(self, entries):
        packing = {v: list(e.packing) for v, e in entries.items()}
        routes = {v: list(e.tour) for v, e in entries.items()}
        served = sorted(p.customer for boxes in packing.values() for p in boxes)
        revenue = sum(self.revenues[i] for i in served)
        cost = sum(self.helper.decoder._route_cost(r) for r in routes.values()) if self.helper.decoder.routing_enabled else 0.0
        assignments = {p.customer: v for v, boxes in packing.items() for p in boxes}
        return Solution(revenue-cost, revenue, cost, routes, packing, served,
                        tuple(assignments.get(i, 0) for i in sorted(self.instance['items'])),
                        tuple(range(len(self.instance['items']))), is_feasible=True)

    def _record(self, entries, started, callback):
        if sum(e.lower for e in entries.values()) <= self.best.objective + 1e-9:
            return
        solution = self._fleet(entries)
        validate_incumbent(self.instance, solution)
        self.best = solution
        self.history.append(dict(seconds=self.elapsed+time.monotonic()-started, objective=solution.objective))
        if callback:
            callback(replace(solution, search_steps=self.steps, temperature=self.temperature,
                             elapsed_seconds=self.history[-1]['seconds']))

    def _proposal(self):
        pools = {v: list(e.pool) for v, e in self.current.items()}
        sources = [v for v in self.vehicles if pools[v]]
        if len(self.vehicles) == 1 or not sources:
            return self.current.copy(), set(self.vehicles)
        v = self.rng.choice(sources)
        w = self.rng.choice([k for k in self.vehicles if k != v])
        a = self.rng.choice(pools[v])
        pools[v].remove(a)
        if pools[w] and self.rng.random() < .5:
            b = self.rng.choice(pools[w])
            pools[w].remove(b)
            pools[v].append(b)
        pools[w].append(a)
        proposal = self.current.copy()
        for k in (v, w):
            proposal[k] = self._entry(k, pools[k])
            self._inherit(proposal[k], self.current[k], k)
        return proposal, {v, w}

    def _trim_cache(self):
        if len(self.cache) <= self.cache_limit:
            return
        protected = {id(e) for e in self.current.values()}
        while len(self.cache) > self.cache_limit:
            key, entry = self.cache.popitem(last=False)
            if id(entry) in protected:
                self.cache[key] = entry
                continue
            self.active_inners.pop(id(entry), None)
            self.active_bounds.pop(id(entry), None)
            entry.inner = None
            entry.bound_search = None
            self.stats['evictions'] += 1

    def _cool_master(self, elapsed):
        if self.cooling is None:
            fraction = min(1., max(0., elapsed/self.master_cooling_horizon))
            self.temperature = self.initial_temperature * (
                self.minimum_temperature/self.initial_temperature)**fraction
        else:
            self.temperature = max(self.minimum_temperature, self.temperature*self.cooling)

    def _refinement_allowance(self, started, deadline):
        elapsed = self.elapsed+time.monotonic()-started
        credit = self.inner_time_share*elapsed-self.inner_wall_seconds
        return min(self.inner_slice_seconds, credit, deadline-time.monotonic())

    def _bound_due(self, allowance):
        return self.bound_share and self.stats['bound_seconds'] < self.bound_share*(self.inner_wall_seconds+allowance)

    def _decision_terms(self, proposal):
        # Cancel identical cached allocations across vehicles, not just at the
        # same vehicle index (e.g. a swap between equivalent trucks).
        terms = {}
        for sign, entries in ((-1, self.current), (1, proposal)):
            for vehicle, entry in entries.items():
                key = id(entry)
                coefficient = terms[key][0] if key in terms else 0
                terms[key] = (coefficient+sign, vehicle, entry)
        return [term for term in terms.values() if term[0]]

    @staticmethod
    def _decision_interval(terms):
        lower = sum(c*(e.lower if c > 0 else e.upper) for c, _, e in terms)
        upper = sum(c*(e.upper if c > 0 else e.lower) for c, _, e in terms)
        return lower, upper

    def _refine_decision(self, proposal, threshold, started, deadline, stopped):
        allowance = self._refinement_allowance(started, deadline)
        if allowance < .005 or stopped() or not self._bound_due(allowance):
            return None
        terms = self._decision_terms(proposal)
        self.stats['decision_checks'] += 1
        lower, upper = self._decision_interval(terms)
        if lower >= threshold or upper < threshold:
            return None  # Bounds already settle this sampled decision.
        self.stats['decision_uncertain'] += 1
        candidates = [(c, v, e) for c, v, e in terms if e.upper > e.lower]
        if not candidates:
            return None
        coefficient, vehicle, entry = max(candidates, key=lambda t:
                                          (abs(t[0])*(t[2].upper-t[2].lower), t[0] > 0))
        before = [(c, e, e.lower, e.upper) for c, _, e in terms]
        old_accept = sum(c*(lo+hi)/2 for c, _, lo, hi in before) >= threshold
        begin = time.monotonic()
        try:
            self._refine_bounds(entry, vehicle, allowance, stopped)
        finally:
            self.inner_wall_seconds += time.monotonic()-begin
        self.stats['decision_refinements'] += 1
        self.stats['decision_refined_proposal' if coefficient > 0 else 'decision_refined_current'] += 1
        lower, upper = self._decision_interval(terms)
        self.stats['decision_resolved'] += int(lower >= threshold or upper < threshold)
        new_accept = sum(c*e.midpoint for c, _, e in terms) >= threshold
        # Counterfactuals keep the same draw and hold the other side fixed.
        upper_only = sum(c*(lo+e.upper)/2 for c, e, lo, _ in before) >= threshold
        lower_only = sum(c*(e.lower+hi)/2 for c, e, _, hi in before) >= threshold
        return old_accept, new_accept, upper_only, lower_only

    def _refine_current(self, started, deadline, stopped):
        # Credit is earned by actual master work. Charge setup, publication and
        # any slice overrun, and carry debt across advance() calls.
        allowance = self._refinement_allowance(started, deadline)
        if allowance < .005 or stopped() or (self.bound_focus == 'decision' and self.bound_share == 1):
            return
        candidates = [(v, e) for v, e in self.current.items()
                      if e.visits >= 3 and e.upper-e.lower > 1e-9]
        if not candidates:
            return
        v, entry = max(candidates, key=lambda pair:
                       (pair[1].upper-pair[1].lower)/(.05+pair[1].inner_seconds+pair[1].bound_seconds))
        use_bound = self.bound_focus == 'current' and self._bound_due(allowance)
        if use_bound:
            # Admission applies only to new frontiers. Retained unfinished
            # frontiers can resume without paying setup/eviction costs again.
            bound_candidates = [(w, e) for w, e in candidates
                                if e.bound_search is not None or e.visits >= self.bound_min_visits]
            resumable = [(w, e) for w, e in bound_candidates
                         if e.bound_search is not None and not e.bound_search.complete]
            if self.bound_resume_first and resumable:
                bound_candidates = resumable
                self.stats['bound_resume_selections'] += 1
            if bound_candidates:
                v, entry = max(bound_candidates, key=lambda pair:
                               (pair[1].upper-pair[1].lower)/(.05+pair[1].inner_seconds+pair[1].bound_seconds))
            else:
                # Keep useful primal work running when no frontier qualifies.
                self.stats['bound_admission_deferred'] += 1
                use_bound = False
        begin = time.monotonic()
        try:
            # Alternate full slices using actual cumulative effort, rather than
            # splitting a tiny slice into two constructor-dominated fragments.
            if use_bound:
                self._refine_bounds(entry, v, allowance, stopped)
            else:
                self._refine_inner(entry, v, allowance, stopped)
        finally:
            self.inner_wall_seconds += time.monotonic()-begin

    @staticmethod
    def score(entries):
        return sum(e.midpoint for e in entries.values())

    def advance(self, seconds=300, progress_callback=None, stop_callback=None, max_steps=None):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('seconds must be finite and positive')
        if max_steps is not None and (not isinstance(max_steps, int) or max_steps < 0):
            raise ValueError('max_steps must be a nonnegative integer')
        if len(self.vehicles) == 1 and max_steps is None:
            return self._advance_single(seconds, progress_callback, stop_callback)
        started = time.monotonic()
        deadline = started+seconds
        def stopped():
            return time.monotonic() >= deadline or bool(stop_callback and stop_callback())
        for v, entry in self.current.items():
            if stopped():
                break
            self._visit(entry, v, stopped, deadline, allow_inner=False)
        self._record(self.current, started, progress_callback)
        completed = 0
        while not stopped() and self.instance['items'] and (max_steps is None or completed < max_steps):
            if len(self.vehicles) == 1 and all(e.upper-e.lower <= 1e-9 for e in self.current.values()):
                break
            if self.cooling is None:
                self._cool_master(self.elapsed+time.monotonic()-started)
            proposal, affected = self._proposal()
            for v in sorted(affected):
                if stopped():
                    break
                self._visit(proposal[v], v, stopped, deadline, allow_inner=False)
            else:
                # Spend at most one extra slice on decision uncertainty. Shared
                # entries cancel in the score difference, so exclude them.
                candidates = [(v, entry) for v in sorted(affected)
                              if proposal[v] is not self.current[v]
                              for entry in (self.current[v], proposal[v])]
                if candidates and not stopped():
                    uncertainty = sum(e.upper-e.lower for _, e in candidates)
                    if uncertainty > self.temperature:
                        v, entry = max(candidates, key=lambda pair: pair[1].upper-pair[1].lower)
                        self._visit(entry, v, stopped, deadline, allow_inner=False)
                        self.stats['extra_refinements'] += 1
                # Use one uniform draw in every variant, even for uphill moves.
                # Holding this threshold fixed makes refinement flips measurable
                # without introducing different draw policies between variants.
                threshold = self.temperature*math.log(max(self.rng.random(), 1e-300))
                decision = None
                if self.bound_focus == 'decision':
                    decision = self._refine_decision(proposal, threshold, started, deadline, stopped)
                # Refinement may change entries shared with the current state.
                # Always compute BOTH scores after all updates, never store fitness.
                self._record(self.current, started, progress_callback)
                self._record(proposal, started, progress_callback)
                if stopped():
                    self.stats['decision_aborted'] += int(decision is not None)
                    break
                # Net entry coefficients also avoid summation noise on swaps.
                delta = sum(c*e.midpoint for c, _, e in self._decision_terms(proposal))
                accepted = delta >= threshold
                if decision is not None:
                    before, after, upper_only, lower_only = decision
                    changed = before != accepted
                    self.stats['decision_committed_flips'] += int(changed)
                    self.stats['decision_committed_upper_flips'] += int(before != upper_only)
                    self.stats['decision_committed_lower_flips'] += int(before != lower_only)
                    if changed:
                        self.stats['decision_flip_to_accept' if accepted else 'decision_flip_to_reject'] += 1
                if accepted:
                    self.current = proposal
                    self.stats['accepted'] += 1
                self._trim_cache()
                self.steps += 1
                completed += 1
                self._refine_current(started, deadline, stopped)
                self._cool_master(self.elapsed+time.monotonic()-started)
                continue
            break
        # Completed entry updates remain valid even if a proposal was interrupted.
        self._record(self.current, started, progress_callback)
        self._trim_cache()
        validate_incumbent(self.instance, self.best)
        self.elapsed += time.monotonic()-started
        return replace(self.best, search_steps=self.steps, elapsed_seconds=self.elapsed,
                       temperature=self.temperature,
                       acceptance_rate=self.stats['accepted']/max(1, self.steps))

    def diagnostics(self):
        return dict(self.stats, inner_wall_seconds=self.inner_wall_seconds,
                    active_bound_sessions=len(self.active_bounds),
                    bound_frontier_nodes=sum(len(e.bound_search.pending) for e in self.active_bounds.values()),
                    master_cooling_horizon=self.master_cooling_horizon, cache_entries=len(self.cache), active_inner_sessions=len(self.active_inners),
                    current_lower=sum(e.lower for e in self.current.values()),
                    current_upper=sum(e.upper for e in self.current.values()),
                    current_midpoint=self.score(self.current), temperature=self.temperature)


def sandwich_search(instance, time_limit=300, seed=42, warm_start=None,
                    progress_callback=None, stop_callback=None, allow_rotations=None, **kwargs):
    instance = rotation_policy(instance, allow_rotations)
    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError('time_limit must be finite and positive')
    started = time.monotonic()
    session = SandwichSearch(instance, seed=seed, warm_start=warm_start, **kwargs)
    remaining = time_limit-(time.monotonic()-started)
    result = session.best if remaining <= 0 else session.advance(
        remaining, progress_callback=progress_callback, stop_callback=stop_callback)
    return replace(result, elapsed_seconds=time.monotonic()-started)
