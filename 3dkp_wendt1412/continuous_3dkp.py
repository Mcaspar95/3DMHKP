"""Fixed-orientation geometric 3DKP experiment: continuous Adam and binary MLX SA.

All methods share initialization and host feasible-subset extraction. No routing,
rotations, weight constraints, constructive placement, or movement during repair.
"""
from functools import lru_cache
import math
import random
import time

import mlx.core as mx
from metaheuristics import Decoder, Placement, Solution, validate_solution


def check_instance(instance):
    if instance['m'] != 1 or set(instance['vehicles']) != {1} or instance.get('gamma', 1) != 0:
        raise ValueError('requires one truck and gamma=0')
    if instance.get('weight_capacity') is not None:
        raise ValueError('this geometric pilot does not support weight capacity')
    values = [*instance['vehicles'][1], *(v for d in instance['items'].values() for v in d)]
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('dimensions must be finite and positive')
    if any(not math.isfinite(v) for v in instance['revenues'].values()):
        raise ValueError('revenues must be finite')


def continuous_loss(state, dims, profits, eligible, tau, integrality, overlap_strength=10.0):
    """Sum of independent chain losses; normalized coordinates and revenue.

    Smooth minimum of the six directional separation depths avoids the flat
    intersection-volume plateau when one box contains another. Softplus makes
    the contact penalty smooth. This is a surrogate, not a bound on profit.
    """
    p, a = state[..., :3], state[..., 3] * eligible
    forward = p[:, :, None, :] + dims[None, :, None, :] - p[:, None, :, :]
    backward = p[:, None, :, :] + dims[None, None, :, :] - p[:, :, None, :]
    depths = mx.concatenate([forward, backward], axis=-1)
    penetration = -tau * mx.logsumexp(-depths / tau, axis=-1)
    contact = tau * mx.logaddexp(penetration / tau, mx.array(0.0))
    n = dims.shape[0]
    pairs = mx.arange(n)[:, None] < mx.arange(n)[None, :]
    scale = mx.minimum(mx.min(dims, axis=-1)[:, None], mx.min(dims, axis=-1)[None, :])
    pair_profit = mx.sqrt(mx.maximum(profits[:, None] * profits[None, :], 0))
    collision = mx.sum(pairs * pair_profit * a[:, :, None] * a[:, None, :] * contact / scale)
    return (-mx.sum(a * profits) + overlap_strength * collision
            + integrality * mx.sum(profits * a * (1-a)))


@lru_cache(maxsize=1)
def adam_step():
    gradient = mx.grad(continuous_loss)

    def step(state, first, second, dims, profits, eligible, tau, beta, iteration, overlap_strength=10.0):
        g = gradient(state, dims, profits, eligible, tau, beta, overlap_strength)
        first = .9 * first + .1 * g
        second = .999 * second + .001 * g * g
        update = (first / (1 - .9 ** iteration)) / (mx.sqrt(second / (1 - .999 ** iteration)) + 1e-8)
        state = state - mx.array([.01, .01, .01, .03]) * update
        p = mx.minimum(mx.maximum(state[..., :3], 0), mx.maximum(1-dims, 0))
        a = mx.clip(state[..., 3], 0, 1) * eligible
        return mx.concatenate([p, a[..., None]], axis=-1), first, second
    return mx.compile(step)


@lru_cache(maxsize=1)
def continuous_sa_step():
    """One symmetric single-box proposal per chain, with Metropolis acceptance."""
    def step(state, dims, profits, eligible, tau, beta, temperature,
             boxes, noise, fresh, reinsert, uniform):
        upper = mx.concatenate([mx.maximum(1-dims, 0), mx.ones((dims.shape[0], 1))], axis=-1)
        widths = mx.where(upper > 0, upper, 1.)
        moved = state + noise[:, None, :]
        # Reflection preserves a symmetric random-walk proposal at the walls.
        moved = mx.abs((moved + widths) % (2*widths) - widths)
        moved = mx.where(upper > 0, moved, 0.)
        moved = mx.where(reinsert[:, None, None], fresh[:, None, :]*upper, moved)
        chosen = mx.arange(dims.shape[0])[None, :] == boxes[:, None]
        proposal = mx.where(chosen[..., None], moved, state)
        energy = mx.vmap(lambda x: continuous_loss(x[None, ...], dims, profits, eligible, tau, beta))
        delta = energy(proposal) - energy(state)
        accept = (delta <= 0) | (uniform < mx.exp(-delta/mx.maximum(temperature, 1e-12)))
        return mx.where(accept[:, None, None], proposal, state), accept
    return mx.compile(step)


def extract_solution(instance, positions, strengths, *, repair=True, chain_scores=None):
    """Threshold at 0.5; retain best of profit and density greedy subsets.

    Exact host geometry is authoritative. Repair only deletes boxes; it never
    moves, rotates, adds below-threshold boxes, or feeds back into search.
    """
    ids = sorted(instance['items'])
    container = instance['vehicles'][1]
    best = []
    for coords, scores in zip(positions, strengths):
        chain_best = 0.
        candidates = []
        for i, point, score in zip(ids, coords, scores):
            dims = tuple(instance['items'][i])
            if score < .5 or instance['revenues'][i] <= 0 or any(d > c for d, c in zip(dims, container)):
                continue
            # Roundoff-only wall clamping, shared by both solver families.
            if any(x < -1e-5 or x+d > c+1e-5 for x, d, c in zip(point, dims, container)):
                continue
            point = tuple(min(max(float(x), 0), c-d) for x, c, d in zip(point, container, dims))
            candidates.append(Placement(i, point, dims))
        for density in ((False, True) if repair else (False,)):
            ordered = sorted(candidates, key=lambda b: (-instance['revenues'][b.customer] /
                             (math.prod(b.dims) if density else 1), b.customer))
            placed = []
            for box in ordered:
                if any(Decoder._overlaps(box.position, box.dims, other) for other in placed):
                    if not repair:
                        placed = []
                        break
                    continue
                placed.append(box)
            chain_best = max(chain_best, sum(instance['revenues'][b.customer] for b in placed))
            if sum(instance['revenues'][b.customer] for b in placed) > sum(instance['revenues'][b.customer] for b in best):
                best = placed
        if chain_scores is not None:
            chain_scores.append(chain_best)
    served = sorted(b.customer for b in best)
    revenue = sum(instance['revenues'][i] for i in served)
    result = Solution(revenue, revenue, 0., {1: [0, *served, 0] if served else [0]},
                      {1: best}, served, tuple(int(i in served) for i in ids), tuple(range(len(ids))))
    validate_solution(instance, result)
    assert all(b.dims == tuple(instance['items'][b.customer]) for b in best)
    return result


def explore_state(state, first, second, ages, dims, rng, restart, reinsert):
    """Reset selected boxes and their complete Adam state; other boxes unchanged.

    Full restarts use fresh uniform positions and inclusion in [.25,.75].
    Reinsertions give previously excluded boxes a small .1 inclusion strength.
    """
    values = state.tolist()
    sizes = dims.tolist()
    selected = []
    for chain, row in enumerate(values):
        flags = []
        for box, value in enumerate(row):
            reset = restart[chain] or reinsert[chain][box]
            flags.append([reset])
            if reset:
                value[:3] = [rng.random()*max(1-d, 0) for d in sizes[box]]
                value[3] = rng.uniform(.25, .75) if restart[chain] else .1
        selected.append(flags)
    selected = mx.array(selected)
    return (mx.array(values), mx.where(selected, 0., first),
            mx.where(selected, 0., second), mx.where(selected, 0., ages))


def solve(instance, *, method='continuous', seconds=5., population=20, seed=1,
          max_steps=10**9, block_size=10, restart_after=30., reinsert_every=2., warm_start_seconds=15.):
    """End-to-end wall budget, checked between blocks; compilation included.

    Benchmark driver warms every method/shape separately. Return Solution and
    diagnostics. Binary alternatives use the existing MLX kernels unchanged.
    """
    check_instance(instance)
    if method not in ('continuous', 'continuous_explore', 'continuous_sa', 'adam_sa', 'binary_sa', 'binary_force'):
        raise ValueError('unknown method')
    if not math.isfinite(seconds) or seconds <= 0 or population < 1 or block_size < 1 or max_steps < 0:
        raise ValueError('invalid search budget')
    if any(not math.isfinite(v) or v <= 0 for v in (restart_after, reinsert_every)):
        raise ValueError('exploration intervals must be finite and positive')
    if not math.isfinite(warm_start_seconds) or warm_start_seconds <= 0:
        raise ValueError('warm_start_seconds must be finite and positive')
    if method == 'adam_sa' and warm_start_seconds >= seconds:
        raise ValueError('Adam warm start must be shorter than the total budget')
    # Remove impossible/nonprofitable boxes before every method, so they cannot
    # consume binary moves or exert artificial pressure on useful boxes.
    original_ids = sorted(instance['items'])
    fitting = [i for i in original_ids if instance['revenues'][i] > 0 and
               all(d <= c for d, c in zip(instance['items'][i], instance['vehicles'][1]))]
    if len(fitting) != len(original_ids):
        reduced = {**instance, 'n': len(fitting),
                   'items': {i: instance['items'][i] for i in fitting},
                   'revenues': {i: instance['revenues'][i] for i in fitting}}
        result, stats = solve(reduced, method=method, seconds=seconds, population=population,
                              seed=seed, max_steps=max_steps, block_size=block_size,
                              restart_after=restart_after, reinsert_every=reinsert_every,
                              warm_start_seconds=warm_start_seconds)
        result.assignment = tuple(int(i in result.served) for i in original_ids)
        result.order = tuple(range(len(original_ids)))
        return result, stats
    start = time.perf_counter()
    ids = sorted(instance['items'])
    if not ids:
        return extract_solution(instance, [], []), {'steps': 0, 'elapsed_seconds': time.perf_counter()-start,
                'initial_profit': 0., 'raw_feasible_profit': 0., 'history': [], 'mean_fractionality': 0.}
    c = instance['vehicles'][1]
    dims = [instance['items'][i] for i in ids]
    revenues = [instance['revenues'][i] for i in ids]
    eligible = [r > 0 and all(d <= upper for d, upper in zip(ds, c)) for ds, r in zip(dims, revenues)]
    rng = random.Random(seed)
    positions = [[[rng.random()*max(upper-d, 0) for upper, d in zip(c, ds)] for ds in dims] for _ in range(population)]
    strengths = [[rng.uniform(.25, .75) if ok else 0. for ok in eligible] for _ in range(population)]
    chain_best = []
    incumbent = extract_solution(instance, positions, strengths, chain_scores=chain_best)
    raw = extract_solution(instance, positions, strengths, repair=False)
    initial = incumbent.objective
    history = [{'seconds': time.perf_counter()-start, 'profit': initial}]
    d = mx.array([[v / c[a] for a, v in enumerate(ds)] for ds in dims])
    profits = mx.array(revenues) / max(1., max(revenues))
    mask = mx.array(eligible)
    state = mx.array([[[*([v/c[a] for a, v in enumerate(point)]), score] for point, score in zip(coords, scores)]
                      for coords, scores in zip(positions, strengths)])
    first, second = mx.zeros_like(state), mx.zeros_like(state)
    exploring = method == 'continuous_explore'
    ages = mx.zeros((population, len(ids), 1))
    exploration_rng = random.Random(seed ^ 593827)
    last_improvement = [time.perf_counter()-start] * population
    last_reinsert = time.perf_counter()-start
    events = []
    active = [[s >= .5 for s in row] for row in strengths]
    steps = 0
    sa_steps = 0
    phase_change = None
    accepted = 0.
    attempted = 0
    warm_best = list(chain_best)
    warm_positions = [list(row) for row in positions]
    warm_strengths = [list(row) for row in strengths]
    while steps < max_steps and time.perf_counter()-start < seconds:
        elapsed_now = time.perf_counter()-start
        fraction = min(1., elapsed_now/seconds)
        count = min(block_size, max_steps-steps)
        warming = method == 'adam_sa' and elapsed_now < warm_start_seconds
        if method == 'adam_sa' and not warming and phase_change is None:
            positions = warm_positions
            active = []
            for coords, scores in zip(positions, warm_strengths):
                feasible = extract_solution(instance, [coords], [scores])
                active.append([i in feasible.served for i in ids])
            phase_change = {'seconds': elapsed_now, 'feasible_profit': incumbent.objective, 'adam_steps': steps}
        if method in ('continuous', 'continuous_explore') or warming:
            if warming:
                fraction = min(1., elapsed_now/warm_start_seconds)
            now = time.perf_counter()-start
            if exploring:
                restart = [now-t >= restart_after for t in last_improvement]
                due = now-last_reinsert >= reinsert_every
                reinsert = [[due and not restart[k] and a <= .01 and exploration_rng.random() < .25
                             for a in row] for k, row in enumerate(strengths)]
                if any(restart) or any(any(row) for row in reinsert):
                    state, first, second, ages = explore_state(
                        state, first, second, ages, d, exploration_rng, restart, reinsert)
                    events.append({'seconds': now, 'restarted_chains': sum(restart),
                                   'reinserted_boxes': sum(map(sum, reinsert))})
                    for k, reset in enumerate(restart):
                        if reset:
                            chain_best[k] = 0.
                            last_improvement[k] = now
                if due:
                    last_reinsert = now
            tau = .03 * (.0001/.03)**fraction
            beta = .5 * fraction**2
            for _ in range(count):
                steps += 1
                if exploring:
                    ages = ages + 1
                state, first, second = adam_step()(state, first, second, d, profits, mask,
                    mx.array(tau), mx.array(beta), ages if exploring else mx.array(float(steps)))
            mx.eval(state, first, second)
            positions = (state[..., :3] * mx.array(c)).tolist()
            strengths = state[..., 3].tolist()
            candidates = [(positions, strengths)]
        elif method == 'continuous_sa':
            keys = mx.random.split(mx.random.key(seed + steps + 38291), 5)
            boxes = mx.random.randint(0, len(ids), shape=(count, population), key=keys[0])
            noise = mx.random.normal(shape=(count, population, 4), key=keys[1]) * mx.array([.03, .03, .03, .15])
            fresh = mx.random.uniform(shape=(count, population, 4), key=keys[2])
            reinsertion = mx.random.uniform(shape=(count, population), key=keys[3]) < .08
            uniforms = mx.random.uniform(shape=(count, population), key=keys[4])
            tau = mx.array(.03 * (.0001/.03)**fraction)
            beta = mx.array(.5 * fraction**2)
            initial_t = max(1., sum(revenues)*.05)/max(1., max(revenues))
            temperature = mx.array(initial_t * (1e-6/initial_t)**fraction)
            block_accepted = mx.array(0.)
            for t in range(count):
                state, accept = continuous_sa_step()(state, d, profits, mask, tau, beta,
                    temperature, boxes[t], noise[t], fresh[t], reinsertion[t], uniforms[t])
                block_accepted = block_accepted + mx.sum(accept)
            mx.eval(state, block_accepted)
            accepted += block_accepted.item()
            attempted += count*population
            positions = (state[..., :3]*mx.array(c)).tolist()
            strengths = state[..., 3].tolist()
            candidates = [(positions, strengths)]
            steps += count
        else:
            from mlx_relaxation import anneal_population
            from mlx_force_sa import anneal_force_population
            if method == 'adam_sa':
                fraction = min(1., (elapsed_now-phase_change['seconds'])/max(seconds-phase_change['seconds'], 1e-9))
            temperature = max(1., sum(max(r, 0) for r in revenues)*.05) * (1e-6/max(1., sum(max(r, 0) for r in revenues)*.05))**fraction
            penalty = 1.1 * max(max(r, 0)/math.prod(ds) for r, ds in zip(revenues, dims))
            kernel = anneal_population if method in ('binary_sa', 'adam_sa') else anneal_force_population
            extra = {} if method in ('binary_sa', 'adam_sa') else {'mode': 'packing'}
            # Array scalars avoid recompiling the force kernel for every temperature.
            if method == 'binary_force':
                temperature, penalty = mx.array(temperature), mx.array(penalty)
            result = kernel(positions, [dims]*population, [revenues]*population, [c]*population,
                active, count, temperature, seed + sa_steps + 104729, penalty,
                rotation_probability=0., return_feasible=True, **extra)
            positions, active, best_p, best_a = result[:4]
            archive_p, _, archive_a = result[-1]
            strengths = active
            candidates = [(positions, active), (best_p, best_a), (archive_p, archive_a)]
            steps += count
            sa_steps += count
        for coords, scores in candidates:
            per_chain = [] if exploring or warming else None
            recovered = extract_solution(instance, coords, scores, chain_scores=per_chain)
            if warming:
                for k, value in enumerate(per_chain):
                    if value > warm_best[k]:
                        warm_best[k] = value
                        warm_positions[k] = list(coords[k])
                        warm_strengths[k] = list(scores[k])
            if exploring:
                for k, value in enumerate(per_chain):
                    if value > chain_best[k]:
                        chain_best[k] = value
                        last_improvement[k] = time.perf_counter()-start
            complete = extract_solution(instance, coords, scores, repair=False)
            if recovered.objective > incumbent.objective:
                incumbent = recovered
                history.append({'seconds': time.perf_counter()-start, 'profit': incumbent.objective})
            if complete.objective > raw.objective:
                raw = complete
    elapsed = time.perf_counter()-start
    incumbent.search_steps = steps
    incumbent.elapsed_seconds = elapsed
    incumbent.absolute_backend = 'mlx'
    return incumbent, {'steps': steps, 'elapsed_seconds': elapsed, 'initial_profit': initial,
        'raw_feasible_profit': raw.objective, 'history': history,
        'phase_change': phase_change,
        'continuous_sa_acceptance': accepted/attempted if attempted else None,
        'exploration_events': events,
        'restarted_chains': sum(e['restarted_chains'] for e in events),
        'reinserted_boxes': sum(e['reinserted_boxes'] for e in events),
        'mean_fractionality': sum(4*float(a)*(1-float(a)) for row in strengths for a in row)/(population*len(ids))}
