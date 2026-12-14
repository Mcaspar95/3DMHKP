"""Experimental floorplanning-inspired SA; existing SA implementations are unchanged.

The representation is a packing priority, orientation and axis order, not a
B*-tree. Structural edits are decoded afresh, compacted, and refilled before
one Metropolis decision. Only feasible packings enter the search population.
"""
from __future__ import annotations

from rotation_policy import rotation_policy
from native_heuristics import BACKEND as _FAST_GEOMETRY
import math
import random
import time
from dataclasses import dataclass, replace
from itertools import permutations

from metaheuristics import Decoder, Placement, Solution, _orientations, validate_solution

AXES = tuple(permutations(range(3)))


@dataclass(frozen=True)
class Floorplan:
    assignment: tuple[int, ...]
    order: tuple[int, ...]
    orientations: tuple[int, ...]
    axes: tuple[tuple[int, ...], ...]


def compact(packing, axes):
    """Slide boxes to contact along each axis; never cross an obstacle.

    Coordinates only decrease. Repeated sweeps terminate at a stable packing.
    """
    packing = list(packing)
    if _FAST_GEOMETRY is not None and _FAST_GEOMETRY.supported(packing):
        return _FAST_GEOMETRY.compact(packing, axes)
    changed = True
    while changed:
        changed = False
        for axis in axes:
            for index in sorted(range(len(packing)), key=lambda i: packing[i].position[axis]):
                box = packing[index]
                lower = 0
                for other in packing:
                    if other.customer == box.customer:
                        continue
                    if (other.position[axis] + other.dims[axis] <= box.position[axis]
                            and all(box.position[a] < other.position[a] + other.dims[a]
                                    and other.position[a] < box.position[a] + box.dims[a]
                                    for a in range(3) if a != axis)):
                        lower = max(lower, other.position[axis] + other.dims[axis])
                if lower < box.position[axis]:
                    pos = list(box.position)
                    pos[axis] = lower
                    packing[index] = replace(box, position=tuple(pos))
                    changed = True
    return packing


class FloorplanDecoder:
    def __init__(self, instance, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        self.instance = instance
        self.base = Decoder(instance)
        self.customers = tuple(sorted(instance['items']))
        self.choices = tuple(_orientations(instance['items'][i], instance.get('allow_rotations', True)) for i in self.customers)
        self.index = {c: i for i, c in enumerate(self.customers)}
        self.cache = {}

    @staticmethod
    def points(packing):
        # Face corners and their projections onto container planes. Avoid the
        # cubic Cartesian product of all box faces.
        points = {(0, 0, 0)}
        for p in packing:
            for axis in range(3):
                pos = list(p.position)
                pos[axis] += p.dims[axis]
                points.add(tuple(pos))
                others = [a for a in range(3) if a != axis]
                for mask in (1, 2, 3):
                    projected = list(pos)
                    for bit, a in enumerate(others):
                        if mask & (1 << bit):
                            projected[a] = 0
                    points.add(tuple(projected))
        return points

    def fill(self, indices, state, vehicle, packing):
        container = self.instance['vehicles'][vehicle]
        indices = list(indices)
        capacity = self.instance.get('weight_capacity')
        dims = [self.choices[i][state.orientations[i]] for i in indices]
        if (_FAST_GEOMETRY is not None and (capacity is None or capacity >= 0)
                and _FAST_GEOMETRY.supported(packing, [container, *dims])):
            return _FAST_GEOMETRY.fill(indices, state, vehicle, packing, self)
        weights = self.instance.get('weights', {})
        capacity = self.instance.get('weight_capacity')
        axes = state.axes[vehicle - 1]
        points = self.points(packing)
        load = sum(weights.get(p.customer, 0.0) for p in packing)
        extent = [max((p.position[a] + p.dims[a] for p in packing), default=0)
                  for a in range(3)]
        for index in indices:
            customer = self.customers[index]
            dims = self.choices[index][state.orientations[index]]
            weight = weights.get(customer, 0.0)
            if capacity is not None and load + weight > capacity + 1e-9:
                continue
            best = None
            for pos in points:
                if any(pos[a] + dims[a] > container[a] for a in range(3)):
                    continue
                if any(Decoder._overlaps(pos, dims, p) for p in packing):
                    continue
                new_extent = tuple(max(extent[a], pos[a] + dims[a]) for a in range(3))
                score = (math.prod(new_extent), *(pos[a] for a in axes), pos)
                if best is None or score < best[0]:
                    best = score, pos, new_extent
            if best is None:
                continue
            _, pos, extent = best
            box = Placement(customer, pos, dims)
            packing.append(box)
            points.update(self.points([box]))
            points = {p for p in points if not all(
                pos[a] <= p[a] < pos[a] + dims[a] for a in range(3))}
            load += weight
        return packing

    def decode(self, state):
        if state in self.cache:
            return self.cache[state]
        packing, routes = {}, {}
        for vehicle in range(1, self.instance['m'] + 1):
            indices = [i for i in state.order if state.assignment[i] == vehicle]
            placed = self.fill(indices, state, vehicle, [])
            placed = compact(placed, state.axes[vehicle - 1])
            served = {p.customer for p in placed}
            # Compaction may expose a cavity for a previously rejected box.
            placed = self.fill([i for i in indices if self.customers[i] not in served],
                               state, vehicle, placed)
            packing[vehicle] = compact(placed, state.axes[vehicle - 1])
            route = [0] + [p.customer for p in packing[vehicle]]
            if len(route) > 1:
                route.append(0)
                if self.base.routing_enabled:
                    route = self.base._two_opt(route)
            routes[vehicle] = route
        served = sorted(p.customer for ps in packing.values() for p in ps)
        revenue = sum(self.instance['revenues'][i] for i in served)
        cost = sum(self.base._route_cost(r) for r in routes.values()) if self.base.routing_enabled else 0.0
        solution = Solution(revenue - cost, revenue, cost, routes, packing, served,
                            state.assignment, state.order, absolute_backend='vlsi-blend',
                            is_feasible=True, constraint_violation=0.0,
                            overlap_violation=0.0, boundary_violation=0.0,
                            capacity_violation=0.0, overlap_box_count=0)
        if len(self.cache) >= 2048:
            self.cache.clear()
        self.cache[state] = solution
        return solution


def exchange(state, solution, decoder, rng, max_group):
    """Displace a spatial group, promote outsiders, then refill victims last.

    This is a single compound proposal. Victims remain eligible for any leftover
    room; profit improvement is judged after complete reconstruction.
    """
    assignment, order = list(state.assignment), list(state.order)
    served = set(solution.served)
    outsiders = [i for i in order if decoder.customers[i] not in served]
    if not outsiders:
        return state
    vehicle = rng.randint(1, decoder.instance['m'])
    placed = solution.packing[vehicle]
    victims = []
    if placed:
        # Bias the pivot toward low profit density, but retain diversification.
        pivot = min(rng.sample(placed, min(3, len(placed))), key=lambda p:
                    decoder.instance['revenues'][p.customer] / math.prod(p.dims))
        nearby = sorted(placed, key=lambda p: (math.dist(p.position, pivot.position), p.customer))
        victims = [decoder.index[p.customer] for p in nearby[:rng.randint(1, min(max_group, len(placed)))]]
    # Choose a small profit-biased group rather than only a single replacement.
    pool = rng.sample(outsiders, min(len(outsiders), max_group * 3))
    pool.sort(key=lambda i: -decoder.instance['revenues'][decoder.customers[i]] /
              math.prod(decoder.instance['items'][decoder.customers[i]]))
    incoming = pool[:rng.randint(1, min(max_group, len(pool)))]
    for i in incoming:
        assignment[i] = vehicle
    removed = set(victims + incoming)
    remainder = [i for i in order if i not in removed]
    # Alternate local insertion and front priority, allowing a large new box
    # to reshape the packing instead of being blocked by retained prefixes.
    insertion = (min((order.index(i) for i in victims), default=0)
                 if rng.random() < .5 else 0)
    insertion = min(insertion, len(remainder))
    order = remainder[:insertion] + incoming + remainder[insertion:] + victims
    orientations = list(state.orientations)
    for i in incoming:
        orientations[i] = rng.randrange(len(decoder.choices[i]))
    return replace(state, assignment=tuple(assignment), order=tuple(order),
                   orientations=tuple(orientations))


def neighbor(state, solution, decoder, rng, exchange_probability, max_group):
    n = len(state.order)
    if not n:
        return state
    if rng.random() < exchange_probability:
        return exchange(state, solution, decoder, rng, max_group)
    order, orientations = list(state.order), list(state.orientations)
    assignment, axes = list(state.assignment), list(state.axes)
    move = rng.randrange(5)
    i = rng.randrange(n)
    if move == 0:
        orientations[i] = rng.randrange(len(decoder.choices[i]))
    elif move == 1 and n > 1:
        a, b = rng.sample(range(n), 2)
        order[a], order[b] = order[b], order[a]
    elif move == 2:
        start = rng.randrange(n)
        count = rng.randint(1, min(max_group, n - start))
        group = order[start:start + count]
        del order[start:start + count]
        pos = rng.randrange(len(order) + 1)
        order[pos:pos] = group
    elif move == 3:
        vehicle = rng.randrange(decoder.instance['m'])
        axes[vehicle] = rng.choice(AXES)
    else:
        assignment[i] = rng.randint(0, decoder.instance['m'])
    return Floorplan(tuple(assignment), tuple(order), tuple(orientations), tuple(axes))


def vlsi_blend_simulated_annealing(
        instance, iterations=20_000, initial_temperature=None, cooling_rate=.9995,
        seed=None, time_limit=None, population_size=4, exchange_probability=.35,
        max_group=3, progress_callback=None, progress_interval=100,
        temperature_control=None, stop_callback=None, capture_population=False,
        greedy_density_init=True, greedy_profit_init=True, allow_rotations=None):
    """Independent CPU SA with feasible structural repacking and group exchanges.

    An iteration is one proposal per chain. Acceptance uses actual profit minus
    route cost; equal-score rearrangements are accepted. Best-ever feasible
    output is retained separately. Population members are independent chains.
    Enabled greedy seeds occupy the first slots (density before profit); all
    remaining slots use randomized orders and orientations. Disabling both
    changes seeding only: the same constructive decoder evaluates every state.
    """
    instance = rotation_policy(instance, allow_rotations)
    for name, value, minimum in [('iterations', iterations, 0), ('population_size', population_size, 1),
                                  ('max_group', max_group, 1), ('progress_interval', progress_interval, 0)]:
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    if not math.isfinite(cooling_rate) or not 0 < cooling_rate <= 1:
        raise ValueError('cooling_rate must be in (0, 1]')
    if not math.isfinite(exchange_probability) or not 0 <= exchange_probability <= 1:
        raise ValueError('exchange_probability must be in [0, 1]')
    for name, value in [('initial_temperature', initial_temperature), ('time_limit', time_limit)]:
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be finite and nonnegative')
    started = time.monotonic()
    rng = random.Random(seed)
    decoder = FloorplanDecoder(instance)
    n, m = len(decoder.customers), instance['m']
    empty = Floorplan((0,) * n, tuple(range(n)), (0,) * n, (AXES[0],) * m)
    best = decoder.decode(empty)
    population, solutions = [], []

    def stopped():
        return ((stop_callback is not None and stop_callback()) or
                (time_limit is not None and time.monotonic() - started >= time_limit))

    greedy_seeds = (["density"] if greedy_density_init else []) + (["profit"] if greedy_profit_init else [])
    for chain in range(population_size):
        if stopped():
            population.append(empty)
            solutions.append(decoder.decode(empty))
            continue
        order = list(range(n))
        greedy_mode = greedy_seeds[chain] if chain < len(greedy_seeds) else None
        if greedy_mode is not None:
            order.sort(key=lambda i: -instance['revenues'][decoder.customers[i]] /
                       (math.prod(instance['items'][decoder.customers[i]]) if greedy_mode == 'density' else 1))
        else:
            rng.shuffle(order)
        state = Floorplan(tuple(rng.randint(1, m) for _ in order), tuple(order),
                          tuple(0 if greedy_mode is not None else rng.randrange(len(c)) for c in decoder.choices),
                          tuple(rng.choice(AXES) for _ in range(m)))
        solution = decoder.decode(state)
        population.append(state)
        solutions.append(solution)
        if solution.objective > best.objective:
            best = solution
    initial_revenue = best.revenue
    temperature = (max(1.0, sum(instance['revenues'].values()) * .05)
                   if initial_temperature is None else float(initial_temperature))
    attempted = accepted = completed = 0

    def snapshot():
        return replace(best, search_steps=completed, temperature=temperature,
                       population_members=tuple(solutions) if capture_population else (),
                       population_size=population_size, population_feasible_count=population_size,
                       population_unique=len(set(population)),
                       population_served_range=(min(len(s.served) for s in solutions),
                                                max(len(s.served) for s in solutions)),
                       population_average_objective=sum(s.objective for s in solutions) / population_size,
                       acceptance_rate=accepted / attempted if attempted else None,
                       initial_feasible_revenue=initial_revenue)

    if progress_callback:
        progress_callback(snapshot())
    for step in range(1, iterations + 1):
        if stopped() or n == 0:
            break
        if temperature_control is not None:
            requested = temperature_control()
            if requested is not None:
                if not math.isfinite(requested) or requested < 0:
                    raise ValueError('temperature control must be finite and nonnegative')
                temperature = float(requested)
        for chain in range(population_size):
            if stopped():
                break
            proposal = neighbor(population[chain], solutions[chain], decoder, rng,
                                exchange_probability, max_group)
            proposed = decoder.decode(proposal)
            delta = proposed.objective - solutions[chain].objective
            attempted += 1
            if delta >= 0 or (temperature > 0 and rng.random() < math.exp(delta / temperature)):
                population[chain], solutions[chain] = proposal, proposed
                accepted += 1
            if proposed.objective > best.objective:
                best = proposed
        completed = step
        temperature *= cooling_rate
        if progress_callback and progress_interval and step % progress_interval == 0:
            progress_callback(snapshot())
    result = snapshot()
    validate_solution(instance, result)
    return result
