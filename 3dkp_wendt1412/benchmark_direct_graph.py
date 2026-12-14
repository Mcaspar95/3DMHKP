"""Matched initialization, cooling, and budgets: triple swaps vs direct reversals."""
import argparse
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
            ('direct80', direct_graph_sa, .8), ('direct100', direct_graph_sa, 1.)]
SOURCES = ['native_graph.py', 'native_graph.c', 'test_native_graph.py', 'benchmark_direct_graph.py', 'direct_graph_sa.py', 'critical_triple_sa.py',
           'test_direct_graph_sa.py', 'metaheuristics.py', 'native_decoder.py', 'instance_io.py']


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def report(rows, metadata):
    budget = f"{metadata['iterations']} proposals" if metadata['iterations'] else f"{metadata['seconds']} seconds"
    lines = ['# Direct critical-edge reversal pilot', '',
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
    lines += ['', '## Interpretation and limits', '',
              'direct100 selects only binding critical edges when guidance is available; it falls back to random reversal if guidance is unavailable. direct80 also attempts random reversals on 20% of proposals. Random reversals that create an axis cycle are rejected and count against the proposal budget. Every guided reversal is checked and a cycle would abort the experiment.', '',
              'Direct moves reverse exactly one edge, keeping its separating axis fixed. The triple baseline can change many pair relations and their axes. Thus this tests the proposed fixed-axis neighborhood, not a complete six-way pair-reassignment solver. Pure reversals cannot change the initial axis allocation.', '',
              'Temperature: geometric 0.05 to 0.0001 times total item profit, matching the earlier Python pilot. Binding paths target excluded boxes and use the earlier profit/excess target weighting. Three random starting permutations per seed are shared; graph conversion is checked for exact coordinate equality. No rotations, reinsertion, restarts, or axis transfers.', '',
              'Equal-time results include implementation throughput; the triple decoder may use its existing native backend, while graph kernels use the backend recorded in each result (native by default when available). Equal-proposal results help separate throughput from move quality but still count random cyclic proposals as rejected moves. Search timing excludes setup; setup is not identical across implementations.', '',
              'This is a short exploratory benchmark, not a comparison against the later shaded C++ solver or evidence of asymptotic performance. All returned packings were independently checked by the project validator. Saved states and source/input hashes permit reconstruction. No tuning was performed between variants.']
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
