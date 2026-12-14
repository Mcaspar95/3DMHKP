"""Matched benchmark: sequence triples, reversals, and checked axis transfers."""
import argparse
from functools import partial
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import statistics

from critical_triple_sa import critical_triple_sa
from direct_graph_sa import direct_graph_sa
from instance_io import load_instance

NAMES = ['ep3-20-C-C-50', 'ep3-40-D-R-50', 'ep3-60-U-R-90']
VARIANTS = [('triple80', critical_triple_sa, .8),
            ('direct80', direct_graph_sa, .8),
            ('transfer80', partial(direct_graph_sa, axis_transfer_probability=.5), .8)]
SOURCES = ['native_graph.py', 'native_graph.c', 'test_native_graph.py', 'benchmark_axis_transfer.py', 'test_axis_transfer_sa.py', 'audit_axis_transfer.py', 'native_decoder.c', 'direct_graph_sa.py', 'critical_triple_sa.py',
           'test_direct_graph_sa.py', 'metaheuristics.py', 'native_decoder.py', 'instance_io.py']


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def report(rows, metadata):
    budget = f"{metadata['iterations']} proposals" if metadata['iterations'] else f"{metadata['seconds']} seconds"
    lines = ['# Checked axis-transfer pilot', '',
             f"{metadata['seeds']} paired seeds; {budget}/run; sequential execution, rotated variant order.",
             'Fixed orientations, unshaded decoder, identical initial layouts and profit acceptance schedule.', '',
             '| Instance | Variant | Mean profit | Best | Mean moves | Mean gain from start | W/T/L vs triple |',
             '|---|---|---:|---:|---:|---:|---|']
    for name in NAMES:
        base = {r['seed']: r for r in rows if r['instance'] == name and r['variant'] == 'triple80'}
        for label, _, _ in VARIANTS:
            group = [r for r in rows if r['instance'] == name and r['variant'] == label]
            diffs = [r['objective'] - base[r['seed']]['objective'] for r in group]
            w, t, l = (sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs))
            lines.append(f"| {name} | {label} | {statistics.mean(r['objective'] for r in group):,.1f} | {max(r['objective'] for r in group):,} | {statistics.mean(r['steps'] for r in group):,.0f} | {statistics.mean(r['objective']-r['initial_objective'] for r in group):,.1f} | {w}/{t}/{l} |")
    lines += ['', '## Transfer versus reversal-only', '',
              '| Instance | Mean profit change | Transfer wins/ties/losses | Mean accepted transfers | Mean changed pair axes in best |',
              '|---|---:|---:|---:|---:|']
    for name in NAMES:
        base = {r['seed']: r for r in rows if r['instance'] == name and r['variant'] == 'direct80'}
        group = [r for r in rows if r['instance'] == name and r['variant'] == 'transfer80']
        diffs = [r['objective'] - base[r['seed']]['objective'] for r in group]
        w, t, l = sum(d > 0 for d in diffs), sum(d == 0 for d in diffs), sum(d < 0 for d in diffs)
        lines.append(f"| {name} | {statistics.mean(diffs):+,.1f} | {w}/{t}/{l} | {statistics.mean(r['accepted_transfers'] for r in group):,.1f} | {statistics.mean(r['best_axis_changes'] for r in group):,.1f} |")
    lines += ['', '## Protocol and limits', '',
              'triple80 is the unchanged earlier unshaded sequence-triple search. direct80 reverses a single edge on its existing axis. transfer80 selects pairs in exactly the same way as direct80, then proposes a reversal with probability 0.5 or a transfer with probability 0.5. A transfer chooses uniformly among the four other-axis directions. These parameters were fixed before running the benchmark.', '',
              'All variants attempt critical guidance on 80% of proposals; otherwise they select a random pair. Unavailable guidance falls back to random selection. Transfers are rejected when the destination axis has a path from the proposed successor to the proposed predecessor. Every resulting graph is additionally decoded with a full cycle check. Cyclic attempts count toward the budget. The theorem only guarantees same-axis critical reversals, not transfers.', '',
              'Five paired seeds, three original pilot instances, fixed orientations, identical initial packings, no routing or weight capacity. Geometric cooling from 0.05 to 0.0001 times total profit; same profit-only Metropolis acceptance as before. Random streams diverge after initialization. No reheating, restarts, or reinsertion. Best feasible subsets are retained.', '',
              'Equal-time comparison includes implementation throughput: the triple decoder can use native C, and graph decoding/reachability use the backend recorded in each result (native by default when available). Equal-proposal comparison measures progress per attempt, including rejected cyclic proposals. All variants are freshly rerun; no old wall-time measurements are reused.', '',
              'This is a short exploratory pilot. Returned solutions pass the project validator; full states, coordinates, counters, snapshots, and hashes are retained. Run audit_axis_transfer.py on a results directory for independent state reconstruction and checks.']
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=float, default=3)
    p.add_argument('--iterations', type=int)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.seeds < 1 or args.seconds <= 0 or (args.iterations is not None and args.iterations < 1):
        p.error('Positive budgets required')
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = args.output / 'source_snapshot'; snapshot.mkdir()
    for source in SOURCES:
        shutil.copy2(source, snapshot / source)
    inputs = {name: Path('instances/Pisinger_Egeblad_09') / (name + '.json') for name in NAMES}
    metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                    seconds=None if args.iterations else args.seconds, iterations=args.iterations,
                    seeds=args.seeds, rotations=False, workers=1,
                    guidance_probability=.8, transfer_probability=.5, transfer_directions="uniform four other-axis directions",
                    source_hashes={s: hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in SOURCES},
                    input_hashes={n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in inputs.items()})
    for name, path in inputs.items():
        shutil.copy2(path, args.output / path.name)
    rows = []
    for ni, (name, path) in enumerate(inputs.items()):
        instance = load_instance(path, m=1, gamma=0)
        for seed in range(1, args.seeds + 1):
            shift = (seed + ni) % len(VARIANTS)
            variants = VARIANTS[shift:] + VARIANTS[:shift]
            initials = []
            for label, solver, probability in variants:
                atomic(args.output / 'status.json', dict(status='running', completed=len(rows), total=3*len(NAMES)*args.seeds,
                       current=dict(instance=name, seed=seed, variant=label)))
                solution, stats = solver(instance, seed=seed, seconds=None if args.iterations else args.seconds,
                                         iterations=args.iterations, guided_probability=probability)
                initials.append(stats['initial_objective'])
                row = dict(instance=name, seed=seed, variant=label, objective=solution.objective,
                           served=len(solution.served), packing=[dict(customer=p.customer, position=p.position, dimensions=p.dims) for p in solution.packing[1]], **stats)
                # Solution contains validated placements; search states above retain reconstructible best layouts.
                rows.append(row)
                atomic(args.output / 'results.json', dict(metadata=metadata, results=rows))
                print(json.dumps({k: row[k] for k in ('instance', 'seed', 'variant', 'objective', 'initial_objective', 'steps')}), flush=True)
            assert len(set(initials)) == 1, 'Paired starts differ'
    (args.output / 'RESULTS.md').write_text(report(rows, metadata))
    atomic(args.output / 'status.json', dict(status='complete', completed=len(rows), finished_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
