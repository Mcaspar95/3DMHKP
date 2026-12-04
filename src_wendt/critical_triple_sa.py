"""Experimental critical-path neighborhoods for fixed-orientation single-bin 3DKP.

Uses the existing sequence-triple decoder. This is a controlled neighborhood
experiment, not a reproduction of the paper's complete annealing schedule.
"""
import math
import random
import time
from itertools import count

from metaheuristics import Decoder, Placement, Solution, validate_solution


def ranks_of(genome):
    return [{i: r for r, i in enumerate(s)} for s in genome[:3]]


def relation(ranks, i, j):
    """Return directed separating edge (predecessor, successor, axis)."""
    if ranks[1][i] > ranks[1][j]:
        i, j = j, i
    a, c = ranks[0][i] < ranks[0][j], ranks[2][i] < ranks[2][j]
    return i, j, 0 if a and not c else 1 if c and not a else 2


def swap(genome, i, j, mask):
    sequences = []
    for axis, seq in enumerate(genome[:3]):
        seq = list(seq)
        if mask & (1 << axis):
            u, v = seq.index(i), seq.index(j)
            seq[u], seq[v] = seq[v], seq[u]
        sequences.append(tuple(seq))
    return (*sequences, genome[3])


def binding_edges(genome, positions, dims, target, axis):
    """All edges on all longest paths to target along the violated axis."""
    ranks = ranks_of(genome)
    pending, visited, edges = [target], set(), set()
    while pending:
        child = pending.pop()
        if child in visited:
            continue
        visited.add(child)
        for parent in genome[1][:ranks[1][child]]:
            if (relation(ranks, parent, child)[2] == axis
                    and positions[parent][axis] + dims[parent][axis] == positions[child][axis]):
                edges.add((parent, child))
                pending.append(parent)
    return sorted(edges)


def propose(genome, positions, dims, profits, container, rng, guided_probability):
    n = len(genome[0])
    if n < 2:
        return genome, False
    if rng.random() < guided_probability:
        targets, weights = [], []
        for i in genome[1]:
            excess = [max(0, (positions[i][a] + dims[i][a] - container[a]) / container[a]) for a in range(3)]
            # Fixed-orientation boxes individually too large cannot be recovered.
            if any(excess) and all(dims[i][a] <= container[a] for a in range(3)) and profits[i] > 0:
                targets.append((i, excess))
                weights.append(profits[i] / (1 + sum(excess)))
        if targets:
            target, excess = rng.choices(targets, weights=weights, k=1)[0]
            axis = rng.choices(range(3), weights=excess, k=1)[0]
            edges = binding_edges(genome, positions, dims, target, axis)
            if edges:
                i, j = rng.choice(edges)
                original = relation(ranks_of(genome), i, j)
                # Only select masks which change the targeted directed constraint.
                options = [trial for mask in range(1, 8)
                           if relation(ranks_of(trial := swap(genome, i, j, mask)), i, j) != original]
                return rng.choice(options), True
    i, j = rng.sample(range(n), 2)
    return swap(genome, i, j, rng.randrange(1, 8)), False


def critical_triple_sa(instance, *, seed=1, seconds=2.0, iterations=None,
                       guided_probability=0.8, initial_temperature=0.05,
                       final_temperature=0.0001, collect_history=False,
                       progress_callback=None):
    """Return (best feasible Solution, diagnostics); rotations are disabled.

    Temperature is a fraction of total item profit, cooled geometrically by
    elapsed wall time (or iteration fraction when seconds=None).
    """
    if instance['m'] != 1 or instance.get('gamma', 0) != 0 or instance.get('weight_capacity') is not None:
        raise ValueError('This experiment requires one bin, no routing and no weight capacity')
    if (not 0 <= guided_probability <= 1
            or (iterations is not None and iterations < 1)
            or (iterations is None and seconds is None)):
        raise ValueError('Invalid probability or iteration budget')
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError('seconds must be positive or None')
    if not 0 < final_temperature <= initial_temperature:
        raise ValueError('Require 0 < final_temperature <= initial_temperature')
    decoder = Decoder(instance, allow_rotations=False)
    ids, container = decoder.customers, instance['vehicles'][1]
    n, rng = len(ids), random.Random(seed)
    profits = {i: instance['revenues'][c] for i, c in enumerate(ids)}
    sequences = []
    for _ in range(3):
        seq = list(range(n))
        rng.shuffle(seq)
        sequences.append(tuple(seq))
    genome = (*sequences, (0,) * n)

    def evaluate(g):
        order, dims, positions = decoder._sequence_triple_state(ids, container, g)
        inside = [i for i in order if all(positions[i][a] + dims[i][a] <= container[a] for a in range(3))]
        return sum(profits[i] for i in inside), positions, dims, inside

    start = time.monotonic()
    score, positions, dims, inside = evaluate(genome)
    best_score, best_genome, best_positions, best_inside = score, genome, positions, inside
    initial_score, accepted, guided, steps = score, 0, 0, 0
    history = []

    def record_best():
        event = dict(step=steps, seconds=time.monotonic() - start, objective=best_score)
        if collect_history:
            history.append(event)
        if progress_callback is not None:
            progress_callback(event.copy())

    if collect_history or progress_callback is not None:
        record_best()
    scale = max(1, sum(profits.values()))
    for step in count() if iterations is None else range(iterations):
        elapsed = time.monotonic() - start
        if seconds is not None and elapsed >= seconds:
            break
        fraction = elapsed / seconds if seconds is not None else step / iterations
        temperature = scale * initial_temperature * (final_temperature / initial_temperature) ** fraction
        trial, was_guided = propose(genome, positions, dims, profits, container, rng, guided_probability)
        value, trial_positions, _, trial_inside = evaluate(trial)
        steps += 1
        guided += was_guided
        if value >= score or rng.random() < math.exp((value - score) / temperature):
            genome, score, positions, inside = trial, value, trial_positions, trial_inside
            accepted += 1
            if score > best_score:
                best_score, best_genome, best_positions, best_inside = score, genome, positions, inside
                if collect_history or progress_callback is not None:
                    record_best()
    search_seconds = time.monotonic() - start
    packing = [Placement(ids[i], best_positions[i], dims[i]) for i in best_inside]
    served = [p.customer for p in packing]
    solution = Solution(best_score, best_score, 0, {1: [0] + served + ([0] if served else [])},
                        {1: packing}, sorted(served), (1,) * n, best_genome[1], search_steps=steps)
    validate_solution(decoder.instance, solution)
    return solution, dict(initial_objective=initial_score, steps=steps, guided_moves=guided,
                          accepted=accepted, seconds=search_seconds,
                          genome=best_genome, history=history)
