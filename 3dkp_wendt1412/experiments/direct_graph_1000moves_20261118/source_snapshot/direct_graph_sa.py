"""JSSP-style single-edge reversal experiment; fixed pair axes, no rotations."""
import math
import random
import time
from itertools import combinations

from critical_triple_sa import ranks_of, relation
from metaheuristics import Decoder, Placement, Solution, validate_solution


def decode(n, dims, edges):
    """Longest-path coordinates; return None if any individual axis has a cycle."""
    pos = [[0, 0, 0] for _ in range(n)]
    for axis in range(3):
        successors = [[] for _ in range(n)]
        degree = [0] * n
        for u, v, a in edges:
            if a == axis:
                successors[u].append(v)
                degree[v] += 1
        ready = [i for i in range(n) if degree[i] == 0]
        seen = 0
        while ready:
            u = ready.pop()
            seen += 1
            end = pos[u][axis] + dims[u][axis]
            for v in successors[u]:
                pos[v][axis] = max(pos[v][axis], end)
                degree[v] -= 1
                if degree[v] == 0:
                    ready.append(v)
        if seen != n:
            return None
    return pos


def critical_edges(edges, pos, dims, target, axis):
    incoming = [[] for _ in pos]
    for k, (u, v, a) in enumerate(edges):
        if a == axis and pos[u][a] + dims[u][a] == pos[v][a]:
            incoming[v].append((u, k))
    stack, seen, selected = [target], set(), set()
    while stack:
        v = stack.pop()
        if v in seen:
            continue
        seen.add(v)
        for u, k in incoming[v]:
            selected.add(k)
            stack.append(u)
    return sorted(selected)


def direct_graph_sa(instance, *, seed=1, seconds=5, iterations=None,
                    guided_probability=1.0, initial_temperature=.05,
                    final_temperature=.0001):
    if instance['m'] != 1 or instance.get('gamma', 0) != 0 or instance.get('weight_capacity') is not None:
        raise ValueError('Requires single bin, no routing or weight capacity')
    if not 0 <= guided_probability <= 1 or not 0 < final_temperature <= initial_temperature:
        raise ValueError('Invalid guidance or temperature')
    if (seconds is not None and (not math.isfinite(seconds) or seconds <= 0)) or (iterations is not None and iterations < 1) or (seconds is None and iterations is None):
        raise ValueError('Positive budget required')
    decoder = Decoder(instance, allow_rotations=False)
    ids, container = decoder.customers, instance['vehicles'][1]
    n, rng = len(ids), random.Random(seed)
    sequences = []
    for _ in range(3):
        seq = list(range(n)); rng.shuffle(seq); sequences.append(tuple(seq))
    genome = (*sequences, (0,) * n)
    _, dims, original = decoder._sequence_triple_state(ids, container, genome)
    ranks = ranks_of(genome)
    edges = [relation(ranks, i, j) for i, j in combinations(range(n), 2)]
    profits = [instance['revenues'][c] for c in ids]
    pos = decode(n, dims, edges)
    assert pos == [list(original[i]) for i in range(n)], 'Initial layouts differ'

    def evaluate(p):
        inside = [i for i in range(n) if all(p[i][a] + dims[i][a] <= container[a] for a in range(3))]
        return sum(profits[i] for i in inside), inside

    score, inside = evaluate(pos)
    initial = best = score
    best_pos, best_inside, best_edges = pos, inside, edges.copy()
    steps = accepted = guided = cycles = idle = worse_accepted = 0
    scale = max(1, sum(profits))
    start = time.monotonic()
    while (iterations is None or steps < iterations) and (seconds is None or time.monotonic() - start < seconds):
        fraction = (time.monotonic() - start) / seconds if seconds is not None else steps / iterations
        temperature = scale * initial_temperature * (final_temperature / initial_temperature) ** fraction
        steps += 1
        k = None
        is_guided = False
        if edges and rng.random() < guided_probability:
            targets, weights = [], []
            for i in range(n):
                excess = [max(0, (pos[i][a] + dims[i][a] - container[a]) / container[a]) for a in range(3)]
                if any(excess) and all(dims[i][a] <= container[a] for a in range(3)) and profits[i] > 0:
                    targets.append((i, excess)); weights.append(profits[i] / (1 + sum(excess)))
            if targets:
                target, excess = rng.choices(targets, weights=weights, k=1)[0]
                axis = rng.choices(range(3), weights=excess, k=1)[0]
                candidates = critical_edges(edges, pos, dims, target, axis)
                if candidates:
                    k = rng.choice(candidates)
                    is_guided = True
        if k is None and edges:
            # As in the baseline, unavailable guidance falls back to a random move.
            k = rng.randrange(len(edges))
        if k is None:
            idle += 1
            continue
        guided += is_guided
        u, v, a = edges[k]
        edges[k] = (v, u, a)
        trial = decode(n, dims, edges)
        if trial is None:
            edges[k] = (u, v, a)
            if is_guided:
                raise AssertionError('Critical-edge reversal introduced a cycle')
            cycles += 1
            continue
        value, trial_inside = evaluate(trial)
        if value >= score or rng.random() < math.exp((value - score) / temperature):
            worse_accepted += value < score
            accepted += 1
            pos, score, inside = trial, value, trial_inside
            if score > best:
                best, best_pos, best_inside, best_edges = score, pos, inside, edges.copy()
        else:
            edges[k] = (u, v, a)
    elapsed = time.monotonic() - start
    packing = [Placement(ids[i], tuple(best_pos[i]), dims[i]) for i in best_inside]
    served = [p.customer for p in packing]
    solution = Solution(best, best, 0, {1: [0] + served + ([0] if served else [])},
                        {1: packing}, sorted(served), (1,) * n, genome[1], search_steps=steps)
    validate_solution(decoder.instance, solution)
    assert decode(n, dims, best_edges) == best_pos
    return solution, dict(initial_objective=initial, steps=steps, accepted=accepted,
                          guided_moves=guided, cycle_rejections=cycles, idle_moves=idle,
                          accepted_worse=worse_accepted, seconds=elapsed,
                          edges=best_edges, positions=best_pos)
