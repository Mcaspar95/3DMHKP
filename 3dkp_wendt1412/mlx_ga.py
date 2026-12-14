"""GPU-resident coordinate GA with Deb feasibility-first selection.

Integer-grid orthogonal packing, optional item selection and multiple containers;
no routing. No geometric repair occurs during evolution or result conversion.
"""
from __future__ import annotations

from rotation_policy import rotation_policy
import math
import random
import time
from dataclasses import replace

from metaheuristics import Placement, Solution, _orientations, validate_solution


def better(mx, revenue_a, violation_a, revenue_b, violation_b):
    """Strict comparison; equal scores tie, including equal infeasible penalties."""
    feasible_a, feasible_b = violation_a == 0, violation_b == 0
    return ((feasible_a & ~feasible_b)
            | (feasible_a & feasible_b & (revenue_a > revenue_b))
            | (~feasible_a & ~feasible_b & (violation_a < violation_b)))


def evaluate_population(mx, positions, assignments, dimensions, revenues, containers,
                        weights, capacity):
    """Return revenue, total normalized violation, and its three components.

    Each unordered pair contributes intersection volume / smaller box volume.
    Boundary violation is the outside fraction of each selected box's volume.
    Capacity violation is fractional overload per truck. No profit multiplier.
    """
    active = assignments > 0
    volumes = mx.prod(dimensions, axis=-1)
    lower = positions
    upper = positions + dimensions
    intersections = mx.maximum(mx.minimum(upper[:, :, None, :], upper[:, None, :, :])
                               - mx.maximum(lower[:, :, None, :], lower[:, None, :, :]), 0)
    n = assignments.shape[1]
    pairs = mx.arange(n)[:, None] < mx.arange(n)[None, :]
    same = ((assignments[:, :, None] == assignments[:, None, :])
            & active[:, :, None] & active[:, None, :] & pairs[None, :, :])
    pair_volume = mx.prod(intersections, axis=-1)
    overlap = mx.sum(mx.where(same, pair_volume / mx.minimum(
        volumes[:, :, None], volumes[:, None, :]), 0), axis=(1, 2))
    limits = containers[mx.maximum(assignments - 1, 0)]
    inside = mx.maximum(mx.minimum(upper, limits) - mx.maximum(lower, 0), 0)
    boundary = mx.sum(mx.where(active, mx.maximum(1 - mx.prod(inside / dimensions, axis=-1), 0), 0), axis=1)
    truck_ids = mx.arange(containers.shape[0]) + 1
    loads = mx.sum((assignments[:, :, None] == truck_ids[None, None, :]) * weights[None, :, None], axis=1)
    overload = mx.sum(mx.maximum(loads - capacity, 0) / mx.maximum(capacity, 1), axis=1)
    revenue = mx.sum(active * revenues[None, :], axis=1)
    return revenue, overlap + boundary + overload, overlap, boundary, overload


def rank_population(mx, revenue, violation):
    """Exact lexicographic ranks, deterministic index order only for ties."""
    wins = better(mx, revenue[:, None], violation[:, None], revenue[None, :], violation[None, :])
    tied = ~wins & ~mx.transpose(wins)
    index = mx.arange(revenue.shape[0])
    ranks = mx.sum(wins | (tied & (index[:, None] < index[None, :])), axis=0)
    return mx.argsort(ranks)


def tournament(mx, revenue, violation, contestants):
    """Vectorized tournaments; random draw order breaks equal-score ties."""
    winner = contestants[..., 0]
    for k in range(1, contestants.shape[-1]):
        challenger = contestants[..., k]
        wins = better(mx, revenue[challenger], violation[challenger], revenue[winner], violation[winner])
        winner = mx.where(wins, challenger, winner)
    return winner


def mutation_rates(mx, assignments, selected_budget, excluded_budget):
    """Per-box probabilities with independently capped group expectations."""
    active = assignments > 0
    selected_count = mx.sum(active, axis=1, keepdims=True)
    excluded_count = assignments.shape[1] - selected_count
    return mx.where(active, mx.minimum(selected_budget / mx.maximum(selected_count, 1), 1),
                    mx.minimum(excluded_budget / mx.maximum(excluded_count, 1), 1))


def swap_positions(mx, positions, assignments, key, probability):
    """Exchange two selected boxes' positions and truck slots, in parallel."""
    keys = mx.random.split(key, 3)
    active = assignments > 0
    shape = assignments.shape
    first = mx.argmin(mx.where(active, mx.random.uniform(shape=shape, key=keys[0]), 2), axis=1)
    remaining = active & (mx.arange(shape[1])[None, :] != first[:, None])
    second = mx.argmin(mx.where(remaining, mx.random.uniform(shape=shape, key=keys[1]), 2), axis=1)
    enabled = (mx.sum(active, axis=1) >= 2) & (mx.random.uniform(shape=(shape[0],), key=keys[2]) < probability)
    batch = mx.arange(shape[0])
    at_first = enabled[:, None] & (mx.arange(shape[1])[None, :] == first[:, None])
    at_second = enabled[:, None] & (mx.arange(shape[1])[None, :] == second[:, None])
    new_positions = mx.where(at_first[..., None], positions[batch, second][:, None, :],
                            mx.where(at_second[..., None], positions[batch, first][:, None, :], positions))
    new_assignments = mx.where(at_first, assignments[batch, second][:, None],
                              mx.where(at_second, assignments[batch, first][:, None], assignments))
    return new_positions, new_assignments


def replace_box(mx, positions, assignments, key, probability):
    """Remove one selected box and put one excluded box at its former slot."""
    keys = mx.random.split(key, 3)
    active = assignments > 0
    shape = assignments.shape
    outgoing = mx.argmin(mx.where(active, mx.random.uniform(shape=shape, key=keys[0]), 2), axis=1)
    incoming = mx.argmin(mx.where(~active, mx.random.uniform(shape=shape, key=keys[1]), 2), axis=1)
    enabled = mx.any(active, axis=1) & mx.any(~active, axis=1) & (
        mx.random.uniform(shape=(shape[0],), key=keys[2]) < probability)
    batch = mx.arange(shape[0])
    remove = enabled[:, None] & (mx.arange(shape[1])[None, :] == outgoing[:, None])
    insert = enabled[:, None] & (mx.arange(shape[1])[None, :] == incoming[:, None])
    new_positions = mx.where(insert[..., None], positions[batch, outgoing][:, None, :], positions)
    new_assignments = mx.where(remove, 0, mx.where(insert, assignments[batch, outgoing][:, None], assignments))
    return new_positions, new_assignments


def _kernels(mx, tables, orientation_counts, revenues, containers, weights, capacity,
             population_size, elite_count, immigrant_count, tournament_size,
             crossover_rate, expected_mutations, allow_unassigned, mutation_scale,
             excluded_mutations=.25, swap_probability=.2, replacement_probability=.2):
    n, m = tables.shape[0], containers.shape[0]
    child_count = population_size - elite_count - immigrant_count
    item_ids = mx.arange(n)[None, :]
    first_truck = 0 if allow_unassigned else 1
    choices = m + 1 - first_truck

    def dimensions(orientation):
        return tables[item_ids, orientation]

    def score(pos, assignment, orientation):
        return evaluate_population(mx, pos, assignment, dimensions(orientation), revenues,
                                   containers, weights, capacity)

    def immigrants(key, count):
        keys = mx.random.split(key, 5)
        ori = (mx.random.uniform(shape=(count, n), key=keys[0]) * orientation_counts).astype(mx.int32)
        truck = mx.random.randint(1, m + 1, shape=(count, n), key=keys[1])
        if allow_unassigned:
            # Mix sparse and dense candidates, rather than only fully colliding layouts.
            density = mx.random.uniform(shape=(count, 1), key=keys[2])
            truck = mx.where(mx.random.uniform(shape=(count, n), key=keys[3]) < density, truck, 0)
        limits = containers[mx.maximum(truck - 1, 0)]
        pos = mx.round(mx.random.uniform(shape=(count, n, 3), key=keys[4]) * mx.maximum(limits - dimensions(ori), 0))
        return pos, truck, ori, mx.full((count,), mutation_scale)

    def generation(pos, assignment, ori, sigma, key):
        keys = mx.random.split(key, 16)
        revenue, violation, *_ = score(pos, assignment, ori)
        elites = rank_population(mx, revenue, violation)[:elite_count]
        contestants = mx.random.randint(0, population_size,
            shape=(child_count, 2, tournament_size), key=keys[0])
        parents = tournament(mx, revenue, violation, contestants)
        a, b = parents[:, 0], parents[:, 1]
        exchange = ((mx.random.uniform(shape=(child_count, n), key=keys[1]) < .5)
                    & (mx.random.uniform(shape=(child_count, 1), key=keys[2]) < crossover_rate))
        # Item linkage: never take a box's assignment from one parent and its
        # orientation/coordinates from the other during crossover.
        cp = mx.where(exchange[..., None], pos[b], pos[a])
        ca = mx.where(exchange, assignment[b], assignment[a])
        co = mx.where(exchange, ori[b], ori[a])
        cs = mx.clip(sigma[a] * mx.exp(.15 * mx.random.normal(shape=(child_count,), key=keys[3])), .002, .25)
        rate = mutation_rates(mx, ca, expected_mutations, excluded_mutations)
        moved = mx.random.uniform(shape=(child_count, n), key=keys[4]) < rate
        limits = containers[mx.maximum(ca - 1, 0)]
        displacement = mx.round(mx.random.normal(shape=(child_count, n, 3), key=keys[5])
                                * mx.maximum(cs[:, None, None] * limits, 1))
        cp = cp + moved[..., None] * displacement
        rotated = mx.random.uniform(shape=(child_count, n), key=keys[6]) < rate * .5
        offset = 1 + (mx.random.uniform(shape=(child_count, n), key=keys[7])
                      * mx.maximum(orientation_counts - 1, 1)).astype(mx.int32)
        co = mx.where(rotated, (co + offset) % orientation_counts, co)
        if choices > 1:
            changed = mx.random.uniform(shape=(child_count, n), key=keys[8]) < rate
            offset = mx.random.randint(1, choices, shape=(child_count, n), key=keys[9])
            ca = mx.where(changed, (ca - first_truck + offset) % choices + first_truck, ca)
        # Contact proposals jump to a wall or another box's far face; collisions
        # and out-of-container placements are scored, never repaired away.
        contact = mx.random.uniform(shape=(child_count, n), key=keys[10]) < rate * .5
        axis = mx.random.randint(0, 3, shape=(child_count, n), key=keys[11])
        other = mx.random.randint(0, n, shape=(child_count, n), key=keys[12])
        batch = mx.arange(child_count)[:, None]
        faces = cp[batch, other] + dimensions(co)[batch, other]
        same_truck = (ca[batch, other] == ca) & (ca > 0)
        use_face = same_truck & (mx.random.uniform(shape=(child_count, n), key=keys[13]) < .5)
        target = mx.where(use_face[..., None], faces, 0)
        cp = mx.where(contact[..., None] & (mx.arange(3) == axis[..., None]), target, cp)
        # Additional keys do not disturb the existing proposal random streams.
        coordinated_keys = mx.random.split(keys[15], 3)
        if swap_probability:
            cp, ca = swap_positions(mx, cp, ca, coordinated_keys[0], swap_probability)
        if allow_unassigned and replacement_probability:
            cp, ca = replace_box(mx, cp, ca, coordinated_keys[1], replacement_probability)
        # A broad numerical domain, not a container-feasibility clamp.
        limits = containers[mx.maximum(ca - 1, 0)]
        cp = mx.clip(cp, -limits, 2 * limits)
        ip, ia, io, isig = immigrants(keys[14], immigrant_count)
        return (mx.concatenate((pos[elites], cp, ip)),
                mx.concatenate((assignment[elites], ca, ia)),
                mx.concatenate((ori[elites], co, io)),
                mx.concatenate((sigma[elites], cs, isig)), coordinated_keys[2])

    return mx.compile(score), mx.compile(generation), immigrants


def mlx_genetic_algorithm(instance, population_size=128, generations=10000,
                          tournament_size=2, elite_fraction=0.0, immigrant_fraction=.05,
                          crossover_rate=.8, expected_mutations=1., mutation_scale=.05,
                          seed=None, time_limit=None, progress_callback=None,
                          progress_interval=50, stop_callback=None, capture_population=False,
                          allow_unassigned=True, excluded_mutations=.25,
                          swap_probability=.2, replacement_probability=.2, allow_rotations=None):
    """Evolve direct integer-grid layouts; return best by feasibility-first order.

    If no feasible layout exists in the searched population (possible with truck
    0 disabled), return the least-violating layout with is_feasible=False.
    Integer dimensions up to 1e6 keep contact/boundary comparisons exact in fp32.
    """
    instance = rotation_policy(instance, allow_rotations)
    if float(instance.get('gamma', 1)) != 0:
        raise ValueError('MLX Genetic Algorithm requires Travel multiplier = 0')
    if population_size < 4 or generations < 0 or tournament_size < 2 or progress_interval < 1:
        raise ValueError('Population >= 4, generations >= 0, tournament >= 2 and output interval >= 1 required')
    if not (0 <= elite_fraction < 1 and 0 <= immigrant_fraction < 1 and elite_fraction + immigrant_fraction < 1):
        raise ValueError('Elite/immigrant fractions must leave room for offspring')
    if not 0 <= crossover_rate <= 1:
        raise ValueError('Crossover must be in [0,1]')
    if any(not math.isfinite(v) or v < 0 for v in (expected_mutations, excluded_mutations)):
        raise ValueError('Selected and excluded mutation budgets must be nonnegative and finite')
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (swap_probability, replacement_probability)):
        raise ValueError('Swap and replacement probabilities must be in [0,1]')
    if not math.isfinite(mutation_scale) or not .002 <= mutation_scale <= .25:
        raise ValueError('Mutation scale must be between 0.002 and 0.25 of container dimensions')
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError('Time limit must be positive and finite')
    customers = sorted(instance['items'])
    if not customers:
        raise ValueError('MLX Genetic Algorithm requires at least one item')
    trucks = sorted(instance['vehicles'])
    if trucks != list(range(1, instance['m'] + 1)):
        raise ValueError('Container IDs must be consecutive starting at 1')
    for dims in [*instance['items'].values(), *instance['vehicles'].values()]:
        if len(dims) != 3 or any(not math.isfinite(v) or v != int(v) or not 0 < v <= 1e6 for v in dims):
            raise ValueError('MLX GA currently requires positive integer dimensions <= 1,000,000')
    revenues = [float(instance['revenues'][i]) for i in customers]
    if any(not math.isfinite(v) or v < 0 for v in revenues) or sum(revenues) > 2**24:
        raise ValueError('MLX GA requires nonnegative finite revenues with total <= 2^24')
    # Integral profit/weight data make selection and feasibility exact in fp32.
    if any(v != int(v) for v in revenues):
        raise ValueError('MLX GA currently requires integer revenues')
    weights = [float(instance.get('weights', {}).get(i, 0)) for i in customers]
    capacity = instance.get('weight_capacity')
    if any(not math.isfinite(v) or v < 0 or v != int(v) for v in weights) or sum(weights) > 2**24:
        raise ValueError('MLX GA requires nonnegative integer weights with total <= 2^24')
    if any(weights) and (capacity is None or not math.isfinite(capacity) or capacity <= 0 or capacity != int(capacity) or capacity > 2**24):
        raise ValueError('MLX GA requires a positive integer weight capacity <= 2^24')
    import mlx.core as mx
    n, m = len(customers), len(trucks)
    rng = random.Random(seed)
    key = mx.random.key(rng.getrandbits(32))
    choices = [_orientations(instance['items'][i], instance.get('allow_rotations', True)) for i in customers]
    tables = mx.array([list(c) + [c[-1]] * (6 - len(c)) for c in choices], dtype=mx.float32)
    counts = mx.array([len(c) for c in choices], dtype=mx.int32)
    cont = mx.array([instance['vehicles'][v] for v in trucks], dtype=mx.float32)
    elite_count = int(population_size * elite_fraction)
    immigrant_count = min(population_size - elite_count - 1, max(1, int(population_size * immigrant_fraction))) if immigrant_fraction else 0
    score, advance, immigrants = _kernels(mx, tables, counts, mx.array(revenues), cont,
        mx.array(weights), mx.array(float(capacity if any(weights) else 2**24)),
        population_size, elite_count, immigrant_count, tournament_size,
        crossover_rate, expected_mutations, allow_unassigned, mutation_scale,
        excluded_mutations, swap_probability, replacement_probability)
    key, initial_key = mx.random.split(key, 2)
    pos, assignment, orientation, sigma = immigrants(initial_key, population_size)
    # All individuals are random. The archive is observational only: it never
    # enters tournaments, offspring, immigrants, or live population snapshots.
    initial_scores = score(pos, assignment, orientation)
    initial_index = rank_population(mx, initial_scores[0], initial_scores[1])[:1]
    archived_pos, archived_assignment, archived_orientation = (pos[initial_index],
        assignment[initial_index], orientation[initial_index])

    def update_archive(pos, assignment, orientation, archived_pos, archived_assignment, archived_orientation):
        scores = score(pos, assignment, orientation)
        index = rank_population(mx, scores[0], scores[1])[:1]
        previous = score(archived_pos, archived_assignment, archived_orientation)
        improved = better(mx, scores[0][index], scores[1][index], previous[0], previous[1])
        return (mx.where(improved[:, None, None], pos[index], archived_pos),
                mx.where(improved[:, None], assignment[index], archived_assignment),
                mx.where(improved[:, None], orientation[index], archived_orientation))

    update_archive = mx.compile(update_archive)
    completed = 0
    initial_best = None
    initial_recorded = False

    def snapshot(include_members, final=False):
        nonlocal initial_best, initial_recorded
        scores = score(pos, assignment, orientation)
        order = rank_population(mx, scores[0], scores[1])
        take = mx.arange(population_size) if include_members else order[:1]
        selected_pos, selected_assignment, selected_ori = pos[take], assignment[take], orientation[take]
        selected_scores = [value[take] for value in scores]
        mx.eval(selected_pos, selected_assignment, selected_ori, *selected_scores, order)
        pp, aa, oo = selected_pos.tolist(), selected_assignment.tolist(), selected_ori.tolist()
        ss = [value.tolist() for value in selected_scores]
        def adapt(positions, assigned, orientations, values):
            packing = {v: [] for v in trucks}
            for j, customer in enumerate(customers):
                truck = assigned[j]
                if truck:
                    packing[truck].append(Placement(customer, tuple(positions[j]), choices[j][orientations[j]]))
            served = sorted(p.customer for values in packing.values() for p in values)
            routes = {v: [0] + [p.customer for p in values] + ([0] if values else []) for v, values in packing.items()}
            solution = Solution(values[0], values[0], 0., routes, packing, served,
                                tuple(assigned), tuple(range(n)), search_steps=completed,
                                absolute_backend='mlx-ga', constraint_violation=values[1],
                                overlap_violation=values[2], boundary_violation=values[3],
                                capacity_violation=values[4], is_feasible=values[1] == 0)
            if solution.is_feasible:
                validate_solution(instance, solution)
            return solution

        members = [adapt(pp[i], aa[i], oo[i], [value[i] for value in ss]) for i in range(len(pp))]
        best = members[order[0].item()] if include_members else members[0]
        if final:
            archived_scores = score(archived_pos, archived_assignment, archived_orientation)
            mx.eval(archived_pos, archived_assignment, archived_orientation, *archived_scores)
            best = adapt(archived_pos.tolist()[0], archived_assignment.tolist()[0],
                         archived_orientation.tolist()[0], [value.item() for value in archived_scores])
        if not initial_recorded:
            initial_best = best.objective if best.is_feasible else None
            initial_recorded = True
        feasible_count = int(mx.sum(scores[1] == 0).item())
        return replace(best, population_members=tuple(members) if include_members else (),
                       population_average_objective=float(mx.mean(scores[0]).item()),
                       population_feasible_count=feasible_count, population_size=population_size,
                       initial_feasible_revenue=initial_best)

    first = snapshot(capture_population)
    if progress_callback:
        progress_callback(first)
    started = time.monotonic()
    while completed < generations:
        if stop_callback is not None and stop_callback():
            break
        if time_limit is not None and time.monotonic() - started >= time_limit:
            break
        block = min(10, generations - completed, progress_interval - completed % progress_interval)
        for _ in range(block):
            pos, assignment, orientation, sigma, key = advance(pos, assignment, orientation, sigma, key)
            archived_pos, archived_assignment, archived_orientation = update_archive(
                pos, assignment, orientation, archived_pos, archived_assignment, archived_orientation)
        mx.eval(pos, assignment, orientation, sigma, key,
                archived_pos, archived_assignment, archived_orientation)
        completed += block
        if progress_callback and completed % progress_interval == 0:
            progress_callback(snapshot(capture_population))
    # Only the final result uses the best-ever archive; live snapshots remain current.
    return snapshot(capture_population, final=True)
