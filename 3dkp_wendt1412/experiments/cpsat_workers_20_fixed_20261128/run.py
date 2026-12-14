"""Serial, repeated CP-SAT worker scaling benchmark on two frozen 20-box models."""
import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
from packing_bounds import exact
from integrated import solve
import ortools

NAMES = ['ep3-20-L-C-50', 'ep3-20-U-R-90']
EXPECTED = {'ep3-20-L-C-50': 20835, 'ep3-20-U-R-90': 189167}
LIMIT = 120


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def load(name):
    with (ROOT / 'inputs' / (name + '.3kp')).open() as handle:
        rows = list(csv.reader(handle))
    return dict(name=name, container=list(map(int, rows[0][1:4])),
                allow_rotations=False,
                items=[dict(id=r[1], dimensions=list(map(int, r[2:5])),
                            profit=int(r[5]), copies=int(r[6])) for r in rows[1:] if r])


def run_one(name, workers, repeat):
    key = f'{name}.w{workers}.r{repeat}'
    log = []
    def progress(event):
        write(ROOT / 'current.json', dict(key=key, pid=os.getpid(),
              updated_utc=now(), workers=workers, repeat=repeat, progress=event))
    result = solve(load(name), time_limit=LIMIT, progress=progress,
                   workers=workers, seed=0, solver_log=log.append)
    payload = exact.prepare(load(name))
    assert exact.validate_packing(payload, result['packing']) == result['lower_bound']
    assert result['lower_bound'] <= EXPECTED[name] <= result['upper_bound']
    if result['status'] == 'OPTIMAL':
        assert result['lower_bound'] == EXPECTED[name]
    result.update(workers=workers, repeat=repeat, seed=0, key=key,
                  validated=True, completed_utc=now())
    (ROOT / 'logs' / (key + '.log')).write_text(''.join(log))
    write(ROOT / 'runs' / (key + '.json'), result)


def collect():
    rows = [json.loads(p.read_text()) for p in sorted((ROOT / 'runs').glob('*.json'))]
    write(ROOT / 'results.json', rows)
    summaries = []
    for name in NAMES:
        own = [r for r in rows if r['name'] == name]
        if not own:
            continue
        assert len({r['stats']['model_sha256'] for r in own}) == 1, 'Model changed'
        assert len({json.dumps(r['initial_packing'], sort_keys=True) for r in own}) == 1
        base = [r['stats']['solver_seconds'] for r in own if r['workers'] == 1]
        base_complete = len(base) == 3 and all(r['status'] == 'OPTIMAL' for r in own if r['workers'] == 1)
        for workers in range(1, 5):
            group = [r for r in own if r['workers'] == workers]
            if not group:
                continue
            times = [r['stats']['solver_seconds'] for r in group]
            med = statistics.median(times)
            complete = len(group) == 3 and all(r['status'] == 'OPTIMAL' for r in group)
            summaries.append(dict(name=name, workers=workers, repeats=len(group),
                optimal=sum(r['status'] == 'OPTIMAL' for r in group),
                median_solver_seconds=med, min_solver_seconds=min(times), max_solver_seconds=max(times),
                median_total_seconds=statistics.median(r['seconds'] for r in group),
                median_cpu_seconds=statistics.median(r['stats']['solver_cpu_seconds'] for r in group),
                speedup=(statistics.median(base) / med if base_complete and complete else None)))
    write(ROOT / 'summary.json', summaries)
    return rows, summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--one')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--repeat', type=int)
    args = parser.parse_args()
    if args.one:
        run_one(args.one, args.workers, args.repeat)
        return
    assert not list((ROOT / 'runs').glob('*.json')), 'Refusing to overwrite an existing benchmark'
    # Rotate order between repetitions and reverse it for the second instance.
    orders = [[1, 2, 3, 4], [3, 4, 1, 2], [4, 2, 3, 1]]
    schedule = []
    for repeat, order in enumerate(orders, 1):
        for index, name in enumerate(NAMES):
            for workers in (order if index == 0 else list(reversed(order))):
                schedule.append(dict(name=name, workers=workers, repeat=repeat))
    sources = [ROOT / 'run.py', ROOT / 'integrated.py',
               *(ROOT / 'src').rglob('*.py'), *(ROOT / 'inputs').glob('*.3kp')]
    write(ROOT / 'protocol.json', dict(
        started_utc=now(), python=platform.python_version(), ortools=ortools.__version__,
        architecture=platform.machine(), visible_cpu_count=os.cpu_count(),
        cpu_report='Apple M4 (Virtual), 4 physical / 4 logical CPUs exposed by sysctl',
        model_source='integrated_60_fixed_3600s_20261127/integrated.py',
        model='Integrated geometry with full bound stack; fixed orientations',
        instances=NAMES, expected_optima=EXPECTED, workers=[1, 2, 3, 4], repeats=3,
        seed=0, concurrent_solves=1, solver_seconds_limit=LIMIT,
        initialization='Cold greedy packing; no previous solutions or bounds imported',
        primary_metric='Median solver wall time to proven optimum, excluding model construction',
        checks='Exact integer packing validation, known optimum comparison, identical model hashes and hints',
        caveats=['Worker count changes CP-SAT portfolio as well as thread count',
                 'Fixed seed does not make parallel search deterministic',
                 'Two selected instances are not representative of every packing workload',
                 'Native search logs captured in memory in every run'],
        schedule=schedule,
        sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    try:
        for index, item in enumerate(schedule):
            write(ROOT / 'status.json', dict(state='running', completed_runs=index,
                  total_runs=len(schedule), current=item, updated_utc=now(), pid=os.getpid()))
            print(f'START {index+1}/{len(schedule)} {item}', flush=True)
            subprocess.run([sys.executable, str(ROOT / 'run.py'), '--one', item['name'],
                            '--workers', str(item['workers']), '--repeat', str(item['repeat'])], check=True)
            rows, _ = collect()
            key = f"{item['name']}.w{item['workers']}.r{item['repeat']}"
            r = next(r for r in rows if r['key'] == key)
            print(f"DONE {key} {r['status']} solver={r['stats']['solver_seconds']:.3f}s "
                  f"bounds={r['lower_bound']}..{r['upper_bound']}", flush=True)
        rows, summaries = collect()
        assert len(rows) == len(schedule)
        write(ROOT / 'status.json', dict(state='complete', completed_runs=len(rows),
              total_runs=len(schedule), updated_utc=now()))
        lines = ['CP-SAT worker scaling: 20-box fixed-orientation integrated model',
                 'Three repetitions per setting; seed 0; serial fresh processes.',
                 'Times exclude model construction. Speedup = median(1 worker) / median(N workers).', '']
        for s in summaries:
            speed = f"{s['speedup']:.3f}x" if s['speedup'] is not None else 'not established'
            lines.append(f"{s['name']} workers={s['workers']} optimal={s['optimal']}/{s['repeats']} "
                         f"median={s['median_solver_seconds']:.3f}s "
                         f"range={s['min_solver_seconds']:.3f}..{s['max_solver_seconds']:.3f}s speedup={speed}")
        report = '\n'.join(lines) + '\n'
        (ROOT / 'report.txt').write_text(report)
        print(report, flush=True)
    except BaseException as exc:
        rows, _ = collect()
        write(ROOT / 'status.json', dict(state='failed', error=repr(exc),
              completed_runs=len(rows), total_runs=len(schedule), updated_utc=now()))
        raise


if __name__ == '__main__':
    main()
