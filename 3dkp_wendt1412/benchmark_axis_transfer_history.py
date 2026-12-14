"""Three matched 300-second searches with best-profit transition histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil

from audit_axis_transfer import audit
from benchmark_axis_transfer import atomic
from critical_triple_sa import critical_triple_sa
from direct_graph_sa import direct_graph_sa
from instance_io import load_instance

VARIANTS = ('triple80', 'direct80', 'transfer80')
LABELS = {'triple80': 'Sequence triple', 'direct80': 'Direct reversals',
          'transfer80': 'Reversals + axis changes'}
COLORS = {'triple80': '#2563eb', 'direct80': '#64748b', 'transfer80': '#db6600'}
SOURCES = ['native_graph.py', 'native_graph.c', 'test_native_graph.py', 'benchmark_axis_transfer_history.py', 'benchmark_axis_transfer.py',
           'audit_axis_transfer.py', 'critical_triple_sa.py', 'direct_graph_sa.py',
           'instance_io.py', 'metaheuristics.py', 'native_decoder.py', 'native_decoder.c',
           'test_search_history.py']


def worker(label, instance_path, output, seed, seconds):
    root = Path(output)
    instance = load_instance(Path(instance_path), m=1, gamma=0)
    with (root / f'{label}.history.jsonl').open('w') as stream:
        def progress(event):
            stream.write(json.dumps(event) + '\n')
            stream.flush()
            atomic(root / f'{label}.progress.json', dict(status='running', last_improvement=event))
        options = dict(seed=seed, seconds=seconds, guided_probability=.8,
                       collect_history=True, progress_callback=progress)
        if label == 'triple80':
            solution, stats = critical_triple_sa(instance, **options)
        else:
            solution, stats = direct_graph_sa(instance, axis_transfer_probability=.5 if label == 'transfer80' else 0., **options)
    row = dict(instance=Path(instance_path).stem, seed=seed, variant=label,
               objective=solution.objective, served=len(solution.served),
               packing=[dict(customer=p.customer, position=p.position, dimensions=p.dims)
                        for p in solution.packing[1]], **stats)
    atomic(root / f'{label}.json', row)
    atomic(root / f'{label}.progress.json', dict(status='complete', objective=row['objective'],
            steps=row['steps'], seconds=row['seconds'], last_improvement=row['history'][-1]))
    return row


def validate_histories(root, rows):
    for row in rows:
        h = row['history']
        assert h[0]['step'] == 0 and h[0]['objective'] == row['initial_objective']
        assert h[-1]['objective'] == row['objective']
        assert h[-1]['step'] <= row['steps'] and h[-1]['seconds'] <= row['seconds']
        for a, b in zip(h, h[1:]):
            assert a['step'] < b['step'] and a['objective'] < b['objective']
            assert a['seconds'] <= b['seconds']
        log = [json.loads(line) for line in (root / f"{row['variant']}.history.jsonl").read_text().splitlines()]
        assert h == log
    assert len({r['initial_objective'] for r in rows}) == 1


def plot(root, rows, metadata):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    for ax, key, title, xlabel in zip(axes, ('step', 'seconds'),
            ('Progress over transitions', 'Progress over wall time'),
            ('Attempted transitions (including rejected moves)', 'Elapsed search time (seconds)')):
        for row in rows:
            label = row['variant']
            h = row['history']
            end = row['steps'] if key == 'step' else row['seconds']
            x = [0] + [e[key] for e in h[1:]] + [end]
            y = [e['objective'] for e in h] + [row['objective']]
            ax.step(x, y, where='post', color=COLORS[label], lw=2, label=LABELS[label])
            ax.scatter([end], [row['objective']], color=COLORS[label], s=25, zorder=5)
        ax.axhline(rows[0]['initial_objective'], color='#94a3b8', ls=':', lw=1)
        ax.set(title=title, xlabel=xlabel, ylabel='Best feasible profit', xlim=(0, None))
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.grid(alpha=.2)
        ax.legend(loc='lower right', fontsize=9)
    fig.suptitle(f"{metadata['instance']} | {metadata['seconds']:g}s per method | seed {metadata['seed']}", fontsize=14)
    fig.text(.5, .025, 'Matched initial packing; fixed orientations; 3 concurrent processes. '
             'Cooling follows wall time, so equal transition counts need not have equal temperatures.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .93))
    fig.savefig(root / 'convergence.png', dpi=180)
    fig.savefig(root / 'convergence.svg')
    plt.close(fig)


def report(root, rows, metadata):
    lines = ['# 300-second transition-history comparison', '',
             f"Instance: {metadata['instance']}; seed {metadata['seed']}; {metadata['seconds']:g} seconds per method.",
             'Three concurrent worker processes, identical initial packing and cooling schedule; fixed orientations.', '',
             '| Method | Initial profit | Best profit | Gain | Transitions | Accepted moves | Improvements | Last improvement (s) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {LABELS[r['variant']]} | {r['initial_objective']:,.0f} | {r['objective']:,.0f} | {r['objective']-r['initial_objective']:,.0f} | {r['steps']:,} | {r['accepted']:,} | {len(r['history'])-1} | {r['history'][-1]['seconds']:.2f} |")
    lines += ['', '![Best profit versus transitions and time](convergence.png)', '',
              'Transition means an attempted proposal, including cyclic or Metropolis-rejected moves. Histories record every strict best-profit improvement, starting at transition zero; curves extend to the actual run endpoints. No interpolation or extrapolation beyond completed transitions.', '',
              'All variants use 80% critical guidance and geometric temperature 0.05 to 0.0001 times total item profit. The transfer variant proposes axis changes on 50% of selected pairs, uniformly among the four other-axis directions, rejecting cycles. The direct-only variant keeps pair axes fixed. No restarts, rotations, or parameter retuning.', '',
              'Time includes history logging and search, but excludes setup and final verification. Three separate processes run concurrently; CPU contention can affect throughput. Triple decoding may use native C, and direct graph decoding uses the backend recorded in each result (native by default when available). Cooling is time-based: the transition plot is not an equal-temperature or equal-transition-budget experiment.', '',
              'This is a single paired seed on one instance, not a multi-seed performance estimate. All returned packings pass the project validator and independent saved-state reconstruction. History monotonicity, endpoints, and JSONL correspondence are checked. Sources and inputs are snapshotted and hashed.']
    (root / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=300)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--instance', type=Path, default=Path('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error('Positive finite time budget required')
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    (root / 'source_snapshot').mkdir()
    for name in SOURCES:
        shutil.copy2(name, root / 'source_snapshot' / name)
    instance_path = args.instance.resolve()
    shutil.copy2(instance_path, root / instance_path.name)
    metadata = dict(instance=instance_path.stem, seed=args.seed, seeds=1, seconds=args.seconds,
        started_utc=datetime.now(timezone.utc).isoformat(), workers=3, logical_cpus=os.cpu_count(),
        python=platform.python_version(), platform=platform.platform(), rotations=False,
        cooling='wall-time geometric: 0.05 to 0.0001 times total profit',
        source_hashes={name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in SOURCES},
        input_hashes={instance_path.stem: hashlib.sha256(instance_path.read_bytes()).hexdigest()})
    rows = []
    atomic(root / 'results.json', dict(metadata=metadata, results=rows))
    try:
        with ProcessPoolExecutor(max_workers=3) as executor:
            active = {executor.submit(worker, label, str(instance_path), str(root), args.seed, args.seconds): label for label in VARIANTS}
            while active:
                done, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                for future in done:
                    label = active.pop(future)
                    row = future.result(); rows.append(row)
                    print(json.dumps(dict(variant=label, objective=row['objective'], steps=row['steps'])), flush=True)
                    atomic(root / 'results.json', dict(metadata=metadata, results=rows))
                atomic(root / 'status.json', dict(status='running', completed=len(rows), active=list(active.values()), updated_utc=datetime.now(timezone.utc).isoformat()))
        rows.sort(key=lambda row: VARIANTS.index(row['variant']))
        atomic(root / 'results.json', dict(metadata=metadata, results=rows))
        audit(root)
        validate_histories(root, rows)
        plot(root, rows, metadata)
        report(root, rows, metadata)
        atomic(root / 'status.json', dict(status='complete', completed=3, histories_validated=True,
            finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as exc:
        atomic(root / 'status.json', dict(status='failed', completed=len(rows), error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
