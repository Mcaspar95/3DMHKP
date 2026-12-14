"""Weight-aware multi-vehicle master around the historical single-bin C GA."""

from __future__ import annotations

from rotation_policy import rotation_policy
import math
import random
import time
from dataclasses import replace

from compare_knapsack_heuristics import historical_genetic_algorithm
from metaheuristics import Decoder, Solution, validate_solution


def _vehicle_instance(instance: dict, vehicle: int, customers: set[int]) -> dict:
    nodes = {0, *customers}
    return {
        "name": f"{instance.get('name', 'instance')} vehicle {vehicle}",
        "allow_rotations": instance.get("allow_rotations", True),
        "n": len(customers), "m": 1, "gamma": 0.0,
        "coords": {i: instance["coords"][i] for i in nodes},
        "vehicles": {1: instance["vehicles"][vehicle]},
        "items": {i: instance["items"][i] for i in customers},
        "revenues": {i: instance["revenues"][i] for i in customers},
        "weights": {i: instance.get("weights", {}).get(i, 0.0) for i in customers}
                   if instance.get("weights") else {},
        "weight_capacity": instance.get("weight_capacity"),
        "costs": {(i, j): 0.0 for i in nodes for j in nodes if i != j},
    }


def historical_hybrid_ga(instance: dict, master_iterations: int = 30,
                         local_search_seconds: float = .1,
                         initial_temperature: float | None = None,
                         cooling_rate: float = .97,
                         population_size: int = 150,
                         mutation_rate: float = .005,
                         heuristic_mutation_rate: float = .005,
                         crossover_rate: float = .6,
                         selection_pressure: float = 2.0,
                         niche_size: int = 0,
                         location_code: str = "absolute",
                         scaling: int = 1, annealing: int = 0,
                         seed: int | None = None,
                         time_limit: float | None = None,
                         progress_callback=None, progress_interval: int = 1,
                         stop_callback=None, capture_population: bool = False, allow_rotations=None) -> Solution:
    """Search item-to-vehicle assignments while C GA optimizes affected bins."""
    instance = rotation_policy(instance, allow_rotations)
    if master_iterations < 0 or local_search_seconds <= 0:
        raise ValueError("Hybrid iterations must be nonnegative and local seconds positive")
    if initial_temperature is not None and initial_temperature < 0:
        raise ValueError("Hybrid initial temperature must not be negative")
    if not 0 < cooling_rate <= 1:
        raise ValueError("Hybrid cooling rate must be in (0, 1]")
    rng = random.Random(seed)
    customers = sorted(instance["items"])
    vehicles = sorted(instance["vehicles"])
    weights = instance.get("weights", {})
    capacity = instance.get("weight_capacity")
    loads = {vehicle: 0.0 for vehicle in vehicles}
    assignment: dict[int, int] = {}
    # Profit/weight-first seeding avoids wasting scarce payload while volume
    # balancing gives each historical packing agent a plausible initial pool.
    ordered = sorted(customers, key=lambda i: (
        -instance["revenues"][i] / max(float(weights.get(i, 0.0)), 1.0),
        -instance["revenues"][i], -__import__("math").prod(instance["items"][i])))
    for customer in ordered:
        feasible = [v for v in vehicles if capacity is None or
                    loads[v] + float(weights.get(customer, 0.0)) <= float(capacity)]
        choices = feasible or vehicles
        vehicle = min(choices, key=lambda v: (loads[v], rng.random()))
        assignment[customer] = vehicle
        loads[vehicle] += float(weights.get(customer, 0.0))

    cache: dict[tuple, list] = {}
    local_populations = {}
    call_number = 0

    def optimize(vehicle: int, candidate_assignment: dict[int, int]):
        nonlocal call_number
        pool = {i for i, v in candidate_assignment.items() if v == vehicle}
        key = (vehicle, tuple(sorted(pool)))
        if key in cache:
            return cache[key]
        if not pool:
            cache[key] = []
            return []
        local = _vehicle_instance(instance, vehicle, pool)
        call_number += 1
        solution = historical_genetic_algorithm(
            local, seed=(1 if seed is None else seed) + call_number,
            time_limit=local_search_seconds, population_size=population_size,
            mutation_rate=mutation_rate,
            heuristic_mutation_rate=heuristic_mutation_rate,
            crossover_rate=crossover_rate, selection_pressure=selection_pressure,
            niche_size=niche_size, location_code=location_code,
            scaling=scaling, annealing=annealing,
            # In pure single-bin mode the local solution is already a complete
            # global solution. Forward it before the outer wall deadline.
            progress_callback=(progress_callback if vehicles == [1] and
                               not instance.get("gamma", 1) else None),
            stop_callback=stop_callback, capture_population=capture_population,
        )
        local_populations[key] = solution.population_members
        cache[key] = solution.packing[1]
        return cache[key]

    route_decoder = Decoder(instance)

    def combine(packings: dict[int, list], step: int) -> Solution:
        routes, served, revenue, cost = {}, [], 0.0, 0.0
        for vehicle in vehicles:
            ids = [p.customer for p in packings[vehicle]]
            route = [0] + ids + ([0] if ids else [])
            if ids and route_decoder.routing_enabled:
                route = route_decoder._two_opt(route)
                cost += route_decoder._route_cost(route)
            routes[vehicle] = route
            served.extend(ids)
            revenue += sum(instance["revenues"][i] for i in ids)
        solution = Solution(
            revenue - cost, revenue, cost, routes, packings, sorted(served),
            tuple(assignment.get(i, 0) for i in customers), tuple(range(len(customers))),
            search_steps=step,
        )
        validate_solution(instance, solution)
        return solution

    current_packings = {v: optimize(v, assignment) for v in vehicles}
    current = best = combine(current_packings, 0)
    temperature = (max(1.0, sum(instance["revenues"].values()) * .05)
                   if initial_temperature is None else float(initial_temperature))
    accepted = attempted = 0

    def snapshot(solution: Solution, step: int, final: bool = False) -> Solution:
        members = []
        if capture_population:
            for vehicle in vehicles:
                key = (vehicle, tuple(sorted(i for i, v in assignment.items() if v == vehicle)))
                local_members = local_populations.get(key, ())
                for index, member in enumerate(local_members, 1):
                    packings = dict(current_packings)
                    packings[vehicle] = member.packing[1]
                    members.append(replace(combine(packings, step), population_label=
                        f"Vehicle {vehicle} local GA member {index}/{len(local_members)}"))
        if members and not final:
            solution = max(members, key=lambda member: member.objective)
        return replace(solution, search_steps=step, temperature=temperature,
                       population_members=tuple(members),
                       acceptance_rate=(accepted / attempted if attempted else None))

    if progress_callback:
        progress_callback(snapshot(current, 0))
    started = time.monotonic()
    for step in range(1, master_iterations + 1):
        if stop_callback is not None and stop_callback():
            break
        if time_limit is not None and time.monotonic() - started >= time_limit:
            break
        proposal = dict(assignment)
        affected: set[int]
        if len(vehicles) > 1 and rng.random() < .65:
            customer = rng.choice(customers)
            old = proposal[customer]
            new = rng.choice([v for v in vehicles if v != old])
            proposal[customer] = new
            affected = {old, new}
        else:
            pairs = [(a, b) for a in customers for b in customers
                     if a < b and proposal[a] != proposal[b]]
            if not pairs:
                continue
            a, b = rng.choice(pairs)
            affected = {proposal[a], proposal[b]}
            proposal[a], proposal[b] = proposal[b], proposal[a]
        proposed_packings = dict(current_packings)
        for vehicle in affected:
            proposed_packings[vehicle] = optimize(vehicle, proposal)
        old_assignment = assignment
        assignment = proposal
        proposed = combine(proposed_packings, step)
        delta = proposed.objective - current.objective
        attempted += 1
        if delta >= 0 or rng.random() < math.exp(delta / max(temperature, 1e-12)):
            current, current_packings = proposed, proposed_packings
            accepted += 1
            if proposed.objective > best.objective:
                best = proposed
        else:
            assignment = old_assignment
        temperature *= cooling_rate
        if progress_callback and step % max(1, progress_interval) == 0:
            progress_callback(snapshot(current, step))
    return snapshot(best, step if master_iterations else 0, final=True)
