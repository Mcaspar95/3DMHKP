"""Profile actual inter-truck moves and measure MLX branch-node batch overhead.

This is a diagnostic prototype, not a replacement branch-and-bound traversal.
It replays captured real nodes with exact CPU ranking and charges GPU transfers.
"""
import argparse
import cProfile
import inspect
import json
import math
from pathlib import Path
import pstats
import statistics
import sys
import time

from bks_io import load_bks
from metaheuristics import Decoder, Placement, _orientations
from persistent_search import PersistentSearch


def scalar_options(node):
    placed, points, orientations, container = node
    options = []
    for dims in orientations:
        for pos in points:
            if any(pos[a]+dims[a] > container[a] for a in range(3)):
                continue
            if any(Decoder._overlaps(pos, dims, other) for other in placed):
                continue
            extent = tuple(max([pos[a]+dims[a]] +
                               [p.position[a]+p.dims[a] for p in placed]) for a in range(3))
            options.append(((math.prod(extent), pos[2], pos[1], pos[0]), pos, dims))
    return sorted(options)


def children(node, options):
    placed, points, _, container = node
    result = []
    for _, pos, dims in options:
        x, y, z = pos
        dx, dy, dz = dims
        new_points = set(points)
        new_points.update(((x+dx, y, z), (x, y+dy, z), (x, y, z+dz)))
        result.append((list(placed)+[Placement(0, pos, dims)], sorted(new_points), container))
    return result


def scalar_expand(node):
    options = scalar_options(node)
    pruned = []
    for placed, points, container in children(node, options):
        pruned.append(tuple(p for p in points
                            if all(p[a] <= container[a] for a in range(3))
                            and not any(all(q.position[a] <= p[a] < q.position[a]+q.dims[a]
                                            for a in range(3)) for q in placed)))
    return options, pruned


class NodeBatch:
    def __init__(self):
        import mlx.core as mx
        self.mx = mx

        def kernel(points, dims, starts, ends, obstacles, containers, valid_points):
            upper = points[:, None, :, :] + dims[:, :, None, :]
            inside = mx.all(upper <= containers[:, None, None, :], axis=-1)
            overlap = mx.all((points[:, None, :, None, :] < ends[:, None, None, :, :])
                             & (starts[:, None, None, :, :] < upper[:, :, :, None, :]), axis=-1)
            return inside & valid_points[:, None, :] & ~mx.any(
                overlap & obstacles[:, None, None, :], axis=-1)

        self.kernel = mx.compile(kernel)

        def prune(points, starts, ends, obstacles, containers, valid_points):
            contained = mx.all((points[:, :, None, :] >= starts[:, None, :, :])
                               & (points[:, :, None, :] < ends[:, None, :, :]), axis=-1)
            return valid_points & mx.all(points <= containers[:, None, :], axis=-1) & ~mx.any(
                contained & obstacles[:, None, :], axis=-1)

        self.prune = mx.compile(prune)

    def expand(self, nodes):
        mx = self.mx
        options = self(nodes)
        child_nodes = [child for node, opts in zip(nodes, options) for child in children(node, opts)]
        pruned = []
        for offset in range(0, len(child_nodes), 128):
            group = child_nodes[offset:offset+128]
            pcount = 1 << (max(len(n[1]) for n in group)-1).bit_length()
            ncount = 1 << (max(len(n[0]) for n in group)-1).bit_length()
            points, starts, ends, active, containers, valid = ([] for _ in range(6))
            for placed, positions, container in group:
                points.append(positions+[(0, 0, 0)]*(pcount-len(positions)))
                starts.append([p.position for p in placed]+[(0, 0, 0)]*(ncount-len(placed)))
                ends.append([tuple(p.position[a]+p.dims[a] for a in range(3)) for p in placed]
                            +[(0, 0, 0)]*(ncount-len(placed)))
                active.append([True]*len(placed)+[False]*(ncount-len(placed)))
                containers.append(container)
                valid.append([True]*len(positions)+[False]*(pcount-len(positions)))
            with mx.stream(mx.gpu):
                masks = self.prune(mx.array(points, dtype=mx.int32), mx.array(starts, dtype=mx.int32),
                                   mx.array(ends, dtype=mx.int32), mx.array(active),
                                   mx.array(containers, dtype=mx.int32), mx.array(valid)).tolist()
            pruned.extend(tuple(p for p, keep in zip(child[1], mask) if keep)
                          for child, mask in zip(group, masks))
        result, offset = [], 0
        for opts in options:
            result.append((opts, pruned[offset:offset+len(opts)]))
            offset += len(opts)
        return result

    def __call__(self, nodes):
        mx = self.mx
        pcount = 1 << (max(1, max(len(n[1]) for n in nodes))-1).bit_length()
        ncount = 1 << (max(1, max(len(n[0]) for n in nodes))-1).bit_length()
        points, dims, starts, ends, active, containers, valid_points = ([] for _ in range(7))
        for placed, positions, orientations, container in nodes:
            points.append(list(positions)+[(0, 0, 0)]*(pcount-len(positions)))
            dims.append(list(orientations)+[orientations[0]]*(6-len(orientations)))
            starts.append([p.position for p in placed]+[(0, 0, 0)]*(ncount-len(placed)))
            ends.append([tuple(p.position[a]+p.dims[a] for a in range(3)) for p in placed]
                        + [(0, 0, 0)]*(ncount-len(placed)))
            active.append([True]*len(placed)+[False]*(ncount-len(placed)))
            containers.append(container)
            valid_points.append([True]*len(positions)+[False]*(pcount-len(positions)))
        with mx.stream(mx.gpu):
            mask = self.kernel(mx.array(points, dtype=mx.int32), mx.array(dims, dtype=mx.int32),
                               mx.array(starts, dtype=mx.int32), mx.array(ends, dtype=mx.int32),
                               mx.array(active), mx.array(containers, dtype=mx.int32),
                               mx.array(valid_points)).tolist()
        results = []
        for node, flags in zip(nodes, mask):
            placed, positions, orientations, container = node
            options = []
            for d, legal in zip(orientations, flags):
                for pos, valid in zip(positions, legal):
                    if valid:
                        extent = tuple(max([pos[a]+d[a]] +
                                           [p.position[a]+p.dims[a] for p in placed])
                                       for a in range(3))
                        options.append(((math.prod(extent), pos[2], pos[1], pos[0]), pos, d))
            results.append(sorted(options))
        return results


def diagnose(bks, output, proposal_count=60, sample_count=256):
    data, incumbent = load_bks(bks)
    session = PersistentSearch(data, seed=42, warm_start=incumbent, local_repair=False)
    proposals = []
    while len(proposals) < proposal_count:
        proposal = session._proposal()
        if proposal[0] in ('exchange', 'relocate', 'ruin') and len(proposal[3]) > 1:
            proposals.append(proposal)
    totals = {name: dict(calls=0, seconds=0.) for name in ('_pack', '_solve_knapsack', '_solution')}
    pool_sizes = []

    def instrument(obj, name):
        original = getattr(obj, name)
        def timed(*args, **kwargs):
            if name == '_solve_knapsack':
                pool_sizes.append(len(args[0]))
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                totals[name]['calls'] += 1
                totals[name]['seconds'] += time.perf_counter()-started
        setattr(obj, name, timed)
        return original

    originals = [(session, '_pack', instrument(session, '_pack')),
                 (session.decoder, '_solve_knapsack', instrument(session.decoder, '_solve_knapsack')),
                 (session, '_solution', instrument(session, '_solution'))]
    started = time.perf_counter()
    for proposal in proposals:
        session._ordinary(*proposal, time.monotonic()+60, lambda: False)
    wall = time.perf_counter()-started
    for obj, name, original in originals:
        setattr(obj, name, original)
    # A separate profiled pass attributes the bounded search's Python work.
    session.cache.clear()
    session.decoder._knapsack_cache.clear()
    profile = cProfile.Profile()
    profile.enable()
    for proposal in proposals[:20]:
        session._ordinary(*proposal, time.monotonic()+60, lambda: False)
    profile.disable()
    profile.dump_stats(str(output/'intertruck.prof'))
    with (output/'profile.txt').open('w') as f:
        pstats.Stats(profile, stream=f).sort_stats('cumulative').print_stats(30)

    # Capture only actual B&B node states, outside all timing measurements.
    source, first = inspect.getsourcelines(Decoder._solve_knapsack)
    options_line = first + next(i for i, line in enumerate(source) if line.strip() == 'options = []')
    filename = inspect.getsourcefile(Decoder)
    nodes, seen = [], set()
    def trace(frame, event, arg):
        if event == 'call':
            return trace if frame.f_code.co_name == 'search' and frame.f_code.co_filename == filename else None
        if event == 'line' and frame.f_lineno == options_line:
            local = frame.f_locals
            placed = tuple(local['placed'])
            points = tuple(sorted(local['points']))
            orientations = tuple(_orientations(data['items'][local['customer']]))
            container = tuple(local['container'])
            key = (tuple((p.position, p.dims) for p in placed), points, orientations, container)
            if key not in seen:
                seen.add(key)
                nodes.append((placed, points, orientations, container))
            if len(nodes) >= sample_count:
                sys.settrace(None)
        return trace

    for _, pools, _, affected in proposals:
        for vehicle in sorted(affected):
            if len(nodes) >= sample_count:
                break
            if not 1 <= len(pools[vehicle]) <= 14:
                continue
            session.decoder._knapsack_cache.clear()
            sys.settrace(trace)
            try:
                session.decoder._solve_knapsack(pools[vehicle], data['vehicles'][vehicle],
                                                deadline=time.monotonic()+.1)
            finally:
                sys.settrace(None)
        if len(nodes) >= sample_count:
            break
    if not nodes:
        raise RuntimeError('No branch-and-bound nodes captured')
    expected = [scalar_options(n) for n in nodes]
    expected_expansion = [scalar_expand(n) for n in nodes]
    gpu = NodeBatch()
    rows = []
    for batch_size in (1, 2, 5, 16, 64, 256):
        groups = [nodes[i:i+batch_size] for i in range(0, len(nodes), batch_size)]
        actual = [value for group in groups for value in gpu(group)]
        if actual != expected:
            raise AssertionError(f'Option list mismatch for batch size {batch_size}')
        times = {'cpu': [], 'mlx': []}
        for repeat in range(3):
            names = ('cpu', 'mlx') if repeat % 2 == 0 else ('mlx', 'cpu')
            for name in names:
                start = time.perf_counter()
                if name == 'cpu':
                    [scalar_options(n) for n in nodes]
                else:
                    [gpu(group) for group in groups]
                times[name].append(time.perf_counter()-start)
        median = {k: statistics.median(v) for k, v in times.items()}
        rows.append(dict(batch_size=batch_size, nodes=len(nodes), exact_parity=True,
                         timings=times, median_seconds=median,
                         speedup=median['cpu']/median['mlx']))
        actual_expansion = [value for group in groups for value in gpu.expand(group)]
        if actual_expansion != expected_expansion:
            raise AssertionError(f'Child-point mismatch for batch size {batch_size}')
        times = {'cpu': [], 'mlx': []}
        for repeat in range(3):
            for name in (('cpu', 'mlx') if repeat % 2 == 0 else ('mlx', 'cpu')):
                start = time.perf_counter()
                if name == 'cpu':
                    [scalar_expand(n) for n in nodes]
                else:
                    [gpu.expand(group) for group in groups]
                times[name].append(time.perf_counter()-start)
        median = {k: statistics.median(v) for k, v in times.items()}
        rows[-1]['expansion'] = dict(exact_parity=True, timings=times, median_seconds=median,
                                    speedup=median['cpu']/median['mlx'])
    result = dict(source_bks=str(bks), proposals=len(proposals), ordinary_seconds=wall,
                  timings=totals, affected_pool_sizes=pool_sizes,
                  captured_nodes=len(nodes),
                  node_placed_counts=[len(n[0]) for n in nodes],
                  node_point_counts=[len(n[1]) for n in nodes],
                  node_option_counts=[len(x) for x in expected], node_batches=rows,
                  note='Frozen incumbent; identical captured real B&B nodes. GPU timings include host preparation, transfers, sync, exact CPU ranking. Compilation warmed. No branch traversal or frontier formation is included in node timings; current search exposes one DFS node per truck, not a broad GPU frontier.')
    (output/'intertruck.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'timings': totals, 'ordinary_seconds': wall,
                      'captured_nodes': len(nodes), 'node_batches': rows}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    diagnose(args.bks, args.output)
