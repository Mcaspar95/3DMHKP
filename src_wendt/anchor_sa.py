"""Cooperative SA over historical absolute anchors with exact repaired fitness."""

from __future__ import annotations

from rotation_policy import rotation_policy
import math
import random
import time
from dataclasses import dataclass, replace

from metaheuristics import (Candidate, Decoder, Placement, Solution, _initial_candidate,
                            _orientations, validate_solution)
from native_decoder import BACKEND


@dataclass(frozen=True)
class AnchorState:
    assignment: tuple[int, ...]
    order: tuple[int, ...]
    orientations: tuple[int, ...]
    anchors: tuple[tuple[tuple[int, int, int], ...], ...]


class AnchorDecoder:
    def __init__(self, instance: dict, cache_size: int = 50_000, allow_rotations=None):
        instance = rotation_policy(instance, allow_rotations)
        if BACKEND is None or not hasattr(BACKEND, "anchor_pack"):
            raise RuntimeError("Anchor-Repair SA requires the native C decoder")
        self.instance = instance
        self.base = Decoder(instance)
        self.customers = tuple(sorted(instance["items"]))
        self.m = instance["m"]
        self.cache_size = cache_size
        self.cache: dict[AnchorState, Solution] = {}

    def decode(self, state: AnchorState) -> Solution:
        cached = self.cache.get(state)
        if cached is not None:
            return cached
        packing: dict[int, list[Placement]] = {}
        routes: dict[int, list[int]] = {}
        index_weights = {i: self.instance.get("weights", {}).get(customer, 0.0)
                         for i, customer in enumerate(self.customers)}
        capacity = self.instance.get("weight_capacity")
        for vehicle in range(1, self.m + 1):
            indices = [i for i in state.order if state.assignment[i] == vehicle]
            dims = {}
            for index in indices:
                choices = _orientations(self.instance["items"][self.customers[index]], self.instance.get('allow_rotations', True))
                dims[index] = choices[state.orientations[index] % len(choices)]
            raw = BACKEND.anchor_pack(
                indices, dims, {i: state.anchors[vehicle - 1][i] for i in indices},
                index_weights, capacity, self.instance["vehicles"][vehicle])
            packing[vehicle] = [Placement(self.customers[i], pos, oriented)
                                for i, pos, oriented in raw]
            route = [0] + [placement.customer for placement in packing[vehicle]]
            if len(route) > 1:
                route.append(0)
                if self.base.routing_enabled:
                    route = self.base._two_opt(route)
            routes[vehicle] = route
        served = sorted(p.customer for values in packing.values() for p in values)
        revenue = sum(self.instance["revenues"][i] for i in served)
        cost = (sum(self.base._route_cost(route) for route in routes.values())
                if self.base.routing_enabled else 0.0)
        solution = Solution(revenue - cost, revenue, cost, routes, packing, served,
                            state.assignment, state.order,
                            absolute_backend="historical-anchor")
        validate_solution(self.instance, solution)
        if len(self.cache) >= self.cache_size:
            self.cache.clear()
        self.cache[state] = solution
        return solution


def _random_state(decoder: AnchorDecoder, rng: random.Random) -> AnchorState:
    n = len(decoder.customers)
    assignment = tuple(rng.randint(1, decoder.m) for _ in range(n))
    order = list(range(n)); rng.shuffle(order)
    orientations = tuple(rng.randrange(len(_orientations(
        decoder.instance["items"][customer], decoder.instance.get('allow_rotations', True)))) for customer in decoder.customers)
    anchors = tuple(tuple(tuple(rng.randint(0, decoder.instance["vehicles"][v][axis])
                                      for axis in range(3)) for _ in range(n))
                    for v in range(1, decoder.m + 1))
    return AnchorState(assignment, tuple(order), orientations, anchors)


def _constructive_state(decoder: AnchorDecoder, rng: random.Random) -> AnchorState:
    """Encode the constructive knapsack packing, followed by rejected boxes."""
    seed = _initial_candidate(decoder.base, rng)
    if not getattr(decoder, "allow_unassigned", True):
        seed = replace(seed, assignment=tuple(v or rng.randint(1, decoder.m)
                                              for v in seed.assignment))
    solution = decoder.base.decode(Candidate(seed.assignment, seed.order))
    n = len(decoder.customers)
    order, orientations = [], [0] * n
    anchors = [[tuple(rng.randint(0, decoder.instance["vehicles"][v][axis])
                              for axis in range(3)) for _ in range(n)]
               for v in range(1, decoder.m + 1)]
    seen = set()
    for vehicle in range(1, decoder.m + 1):
        for placement in solution.packing[vehicle]:
            index = decoder.customers.index(placement.customer)
            if index not in seen:
                order.append(index); seen.add(index)
            anchors[vehicle - 1][index] = placement.position
            orientations[index] = _orientations(
                decoder.instance["items"][placement.customer], decoder.instance.get('allow_rotations', True)).index(placement.dims)
    order.extend(i for i in range(n) if i not in seen)
    return AnchorState(seed.assignment, tuple(order), tuple(orientations),
                       tuple(tuple(values) for values in anchors))


def _neighbor(state: AnchorState, decoder: AnchorDecoder,
              rng: random.Random) -> AnchorState:
    assignment, order = list(state.assignment), list(state.order)
    orientations = list(state.orientations)
    anchors = [[list(position) for position in vehicle] for vehicle in state.anchors]
    n = len(assignment)
    allow_unassigned = getattr(decoder, "allow_unassigned", True)
    # Redistribute assignment moves when there is only one permissible truck.
    move = rng.randrange(6) if allow_unassigned or decoder.m > 1 else rng.randrange(1, 6)
    index = rng.randrange(n)
    if move == 0:
        choices = [v for v in range(0 if allow_unassigned else 1, decoder.m + 1)
                   if v != assignment[index]]
        assignment[index] = rng.choice(choices)
    elif move == 1:
        vehicle = max(1, assignment[index]) - 1
        axis = rng.randrange(3)
        anchors[vehicle][index][axis] = rng.randint(
            0, decoder.instance["vehicles"][vehicle + 1][axis])
    elif move == 2:
        vehicle = max(1, assignment[index]) - 1
        axis = rng.randrange(3)
        limit = decoder.instance["vehicles"][vehicle + 1][axis]
        anchors[vehicle][index][axis] = min(limit, max(
            0, anchors[vehicle][index][axis] + rng.randint(-3, 3)))
    elif move == 3:
        count = len(_orientations(decoder.instance["items"][decoder.customers[index]], decoder.instance.get('allow_rotations', True)))
        orientations[index] = rng.choice([o for o in range(count)
                                          if o != orientations[index]]) if count > 1 else 0
    elif move == 4 and n > 1:
        a, b = rng.sample(range(n), 2)
        ia, ib = order.index(a), order.index(b)
        order[ia], order[ib] = order[ib], order[ia]
    elif n > 1:
        old = order.index(index)
        order.pop(old); order.insert(rng.randrange(n), index)
    return AnchorState(tuple(assignment), tuple(order), tuple(orientations),
                       tuple(tuple(tuple(p) for p in vehicle) for vehicle in anchors))


def _cooperate(state: AnchorState, peer: AnchorState, decoder: AnchorDecoder,
               rng: random.Random) -> AnchorState:
    index = rng.randrange(len(state.assignment))
    assignment, order = list(state.assignment), list(state.order)
    orientations = list(state.orientations)
    anchors = [[list(position) for position in vehicle] for vehicle in state.anchors]
    vehicle = peer.assignment[index] or rng.randint(1, decoder.m)
    assignment[index] = vehicle
    orientations[index] = peer.orientations[index]
    anchors[vehicle - 1][index] = list(peer.anchors[vehicle - 1][index])
    peer_pos = peer.order.index(index)
    predecessor = peer.order[peer_pos - 1] if peer_pos else None
    order.remove(index)
    order.insert(0 if predecessor is None else order.index(predecessor) + 1, index)
    return AnchorState(tuple(assignment), tuple(order), tuple(orientations),
                       tuple(tuple(tuple(p) for p in values) for values in anchors))


def anchor_repair_simulated_annealing(
        instance: dict, iterations: int = 20_000,
        initial_temperature: float | None = None, cooling_rate: float = .9995,
        seed: int | None = None, time_limit: float | None = None,
        progress_callback=None, progress_interval: int = 100,
        temperature_control=None, population_size: int = 50,
        cotrans_probability: float = .1, cooperative_interval: int = 1,
        stop_callback=None, capture_population: bool = False,
        allow_unassigned: bool = True, constructive_seed: bool = False, allow_rotations=None, population_temperature_control=None, best_observer=None, diagnostics_observer=None, individual_temperature_control=None,
        schedule: str | None = None) -> Solution:
    """Run anchor-repair SA, by default cooperating after each local round.

    For a native timed single chain (population_size=1, cotrans_probability=0),
    schedule="reheating" or "relaxation" uses the wall-clock budget instead
    of the iteration and progress counters. Omit schedule for manual controls.

    individual_temperature_control receives current objectives in candidate order
    before each block and returns one temperature per candidate. Both local and
    cooperation proposals use the recipient's temperature. The scalar snapshot
    temperature is their mean; callers can log the full vector in the callback.
    This callback owns the schedule and cannot be combined with scalar controls.
    """
    instance = rotation_policy(instance, allow_rotations)
    if iterations < 0 or population_size < 1 or cooperative_interval < 1:
        raise ValueError("invalid Anchor-Repair SA iteration/population parameters")
    if population_size == 1 and cotrans_probability != 0:
        raise ValueError("population size 1 requires zero cooperation")
    if not 0 <= cotrans_probability <= 1 or not 0 < cooling_rate <= 1:
        raise ValueError("invalid Anchor-Repair SA probability/cooling parameter")
    if initial_temperature is not None and initial_temperature < 0:
        raise ValueError("Anchor-Repair SA temperature must not be negative")
    if individual_temperature_control is not None and (temperature_control is not None or population_temperature_control is not None):
        raise ValueError("individual temperature control cannot be combined with scalar controls")

    options = dict(locals())
    try:
        from native_anchor import supported, backend, run
    except Exception:
        supported = backend = run = None

    if schedule is not None:
        if schedule not in ("reheating", "relaxation"):
            raise ValueError("Unknown AnchorSA schedule")
        if time_limit is None or not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("Timed AnchorSA requires a positive, finite time limit")
        if temperature_control is not None or initial_temperature is not None or cooling_rate != .9995:
            raise ValueError("Timed AnchorSA schedules control temperature and cooling automatically")
        if supported is None or backend is None or run is None:
            raise ValueError("Timed AnchorSA schedule requires native_anchor support in the active Python path")
        if not supported(instance, options):
            raise ValueError("Timed AnchorSA requires native single-chain mode, one truck, "
                             "zero travel cost, 1–128 boxes, integer profits, no weight capacity "
                             "and an unsigned 64-bit seed. For other settings choose Manual / cooperative.")
        return run(instance, options, backend())

    if supported is not None and backend is not None and run is not None and supported(instance, options):
        try:
            native = backend()
        except (OSError, RuntimeError, __import__('subprocess').CalledProcessError):
            native = None
        if native is not None:
            return run(instance, options, native)

    rng = random.Random(seed)
    decoder = AnchorDecoder(instance)
    decoder.allow_unassigned = allow_unassigned
    population = [_constructive_state(decoder, rng)] if constructive_seed else []
    population.extend(_random_state(decoder, rng)
                      for _ in range(population_size - len(population)))
    solutions = [decoder.decode(state) for state in population]
    best = max(solutions, key=lambda value: value.objective)
    if best_observer is not None: best_observer(best)
    temperature = (max(1.0, sum(instance["revenues"].values()) * .05)
                   if initial_temperature is None else float(initial_temperature))
    accepted = attempted = completed = 0

    move_stats = {kind: dict(attempts=0, unchanged=0, accepted=0,
                  accepted_changed=0, recipient_improvements=0, archive_improvements=0)
                  for kind in ('local', 'cooperation')}

    def record_move(kind, old, proposal, delta, accept, archive_improvement):
        if diagnostics_observer is None: return
        st = move_stats[kind]
        changed = proposal != old
        st['attempts'] += 1
        st['unchanged'] += not changed
        st['accepted'] += accept
        st['accepted_changed'] += accept and changed
        st['recipient_improvements'] += delta > 0
        st['archive_improvements'] += archive_improvement

    def snapshot(solution):
        if diagnostics_observer is not None:
            packing_keys = [tuple(sorted((v, p.customer, tuple(p.position), tuple(p.dims))
                            for v, boxes in sol.packing.items() for p in boxes)) for sol in solutions]
            diagnostics_observer(dict(steps=completed,
                moves={k:dict(v) for k,v in move_stats.items()},
                state_unique=len(set(population)), packing_unique=len(set(packing_keys)),
                served_set_unique=len({tuple(sorted(sol.served)) for sol in solutions})))
        return replace(solution, search_steps=completed, temperature=temperature,
                       best_feasible_solution=best,
                       population_members=tuple(solutions) if capture_population else (),
                       population_unique=len(set(population)),
                       population_served_range=(min(len(s.served) for s in solutions),
                                                max(len(s.served) for s in solutions)),
                       population_average_objective=sum(s.objective for s in solutions)/population_size,
                       acceptance_rate=accepted/attempted if attempted else None)

    if progress_callback:
        progress_callback(snapshot(max(solutions, key=lambda value: value.objective)))
    started = time.monotonic(); next_report = progress_interval
    while completed < iterations:
        if stop_callback is not None and stop_callback(): break
        if time_limit is not None and time.monotonic()-started >= time_limit: break
        if temperature_control is not None:
            requested = temperature_control()
            if requested is not None:
                if requested < 0:
                    raise ValueError("temperature control must not return a negative value")
                temperature = float(requested)
        individual_temperatures = None
        if individual_temperature_control is not None:
            individual_temperatures = tuple(individual_temperature_control(tuple(s.objective for s in solutions)))
            if len(individual_temperatures) != population_size or any(not math.isfinite(t) or t < 0 for t in individual_temperatures):
                raise ValueError("individual temperatures must be finite, nonnegative and match population size")
            temperature = sum(individual_temperatures)/population_size
        block = min(cooperative_interval, iterations-completed)
        for _ in range(block):
            for i in range(population_size):
                proposal = _neighbor(population[i], decoder, rng)
                proposed = decoder.decode(proposal)
                delta = proposed.objective-solutions[i].objective
                attempted += 1
                accept = delta >= 0 or rng.random() < math.exp(delta/max(individual_temperatures[i] if individual_temperatures is not None else temperature,1e-12))
                record_move('local', population[i], proposal, delta, accept, proposed.objective > best.objective)
                if accept:
                    population[i], solutions[i] = proposal, proposed; accepted += 1
                if proposed.objective > best.objective: best = proposed
        completed += block
        original = list(population)
        for i in range(population_size):
            if rng.random() >= cotrans_probability: continue
            peer = rng.randrange(population_size-1)
            if peer >= i: peer += 1
            proposal = _cooperate(population[i], original[peer], decoder, rng)
            proposed = decoder.decode(proposal)
            delta = proposed.objective-solutions[i].objective; attempted += 1
            accept = delta >= 0 or rng.random() < math.exp(delta/max(individual_temperatures[i] if individual_temperatures is not None else temperature,1e-12))
            record_move('cooperation', population[i], proposal, delta, accept, proposed.objective > best.objective)
            if accept:
                population[i], solutions[i] = proposal, proposed; accepted += 1
            if proposed.objective > best.objective: best = proposed
        if best_observer is not None: best_observer(best)
        if population_temperature_control is not None:
            temperature = float(population_temperature_control(
                completed, sum(s.objective for s in solutions)/population_size, temperature))
            if not math.isfinite(temperature) or temperature < 0:
                raise ValueError("population temperature control must return a finite nonnegative temperature")
        temperature *= cooling_rate ** block
        if progress_callback and progress_interval > 0 and completed >= next_report:
            progress_callback(snapshot(max(solutions, key=lambda value: value.objective)))
            while next_report <= completed: next_report += progress_interval
    return snapshot(best)
