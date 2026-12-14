"""Resume frozen Egeblad optimization runs, one sequential pair per process."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

from exact_benders import exact_benders, _validate
from instance_io import load_instance


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def run_instance(out, name, methods, protocol):
    out = Path(out)
    ins = load_instance(out / 'source_snapshot' / (name + '.json'), gamma=0)
    if 'packing_class_direct' in methods:
        from direct_packing_class import library
        library()
    for method in methods:
        history = []
        status_path = out / 'parallel_runs' / (name + '.status.json')
        def progress(s):
            history.append(dict(seconds=s.elapsed_seconds, lower=s.objective,
                                upper=s.objective_upper_bound, status=s.solver_status,
                                cuts=s.benders_cuts, iterations=s.search_steps))
            write_json(status_path, dict(instance=name, method=method,
                       state='running', progress=history[-1]))
        write_json(status_path, dict(instance=name, method=method, state='running'))
        start = time.monotonic()
        solution = exact_benders(ins, time_limit=protocol['exact_seconds'],
            master_seconds=2, packing_seconds=protocol['oracle_seconds'], workers=1,
            seed=protocol['seed'], use_bks=False, allow_rotations=protocol['allow_rotations'],
            packing_backend=method, progress_callback=progress)
        _validate(ins, solution, protocol['allow_rotations'])
        row = dict(instance=name, method=method, seconds=time.monotonic()-start,
                   lower=solution.objective, upper=solution.objective_upper_bound,
                   status=solution.solver_status, cuts=solution.benders_cuts,
                   iterations=solution.search_steps, history=history,
                   scheduling_phase='four_parallel_instances')
        write_json(out / 'parallel_runs' / (name + '.' + method + '.result.json'), row)
    write_json(status_path, dict(instance=name, state='complete'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    protocol = json.loads((out / 'protocol.json').read_text())
    root = Path(__file__).resolve().parent
    # Preserve the frozen algorithm; this script changes scheduling only.
    for name in ('exact_benders.py', 'direct_packing_class.py', 'native_packing_class.cpp',
                 'packing_class_oracle.py', 'instance_io.py', 'routing_bounds.py', 'metaheuristics.py'):
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == protocol['source_sha256'][name], name
    baseline = json.loads((out / 'results.json').read_text())
    archive = out / 'results_before_parallel_resume.json'
    if not archive.exists():
        write_json(archive, baseline)
    (out / 'parallel_runs').mkdir(exist_ok=True)
    names = sorted({q['instance'] for q in protocol['queries']})
    done = {(r['instance'], r['method']) for r in baseline['exact']}
    jobs = []
    for k, name in enumerate(names):
        methods = ['separation', 'packing_class_direct'] if k % 2 == 0 else ['packing_class_direct', 'separation']
        pending = [m for m in methods if (name, m) not in done]
        if pending:
            jobs.append((name, pending))
    write_json(out / 'parallel_resume_protocol.json', dict(
        started_utc=datetime.now(timezone.utc).isoformat(), concurrent_instances=4,
        workers_per_solver=1, preserved_runs=len(done), pending_jobs=jobs,
        note=('Completed calls retained; unfinished calls restart from scratch. Scheduling phases may have different CPU contention.' if done else
              'Fresh optimization benchmark: all instances use four concurrent instance jobs, each solver single-threaded.'),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    (out / 'source_snapshot' / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    def collect(state):
        rows = {(r['instance'], r['method']): r for r in baseline['exact']}
        for path in (out / 'parallel_runs').glob('*.result.json'):
            row = json.loads(path.read_text())
            rows[(row['instance'], row['method'])] = row
        data = dict(oracle=baseline['oracle'], exact=[rows[k] for k in sorted(rows)])
        write_json(out / 'results.json', data)
        running = [json.loads(p.read_text()) for p in (out / 'parallel_runs').glob('*.status.json')]
        write_json(out / 'parallel_status.json', dict(state=state, completed_runs=len(rows),
            total_runs=2*len(names), instances=running, updated_utc=datetime.now(timezone.utc).isoformat()))
        return data
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(run_instance, str(out), name, methods, protocol) for name, methods in jobs}
        while futures:
            finished, futures = wait(futures, timeout=2)
            for future in finished:
                future.result()
            collect('running' if futures else 'complete')
    data = collect('complete')
    summary = {}
    for method in ('separation', 'packing_class_direct'):
        rows = [r for r in data['oracle'] if r['method'] == method]
        summary[method] = dict(counts=dict(Counter(r['status'] for r in rows)),
                               total_seconds=sum(r['seconds'] for r in rows))
    wins = Counter()
    for name in names:
        pair = {r['method']: r for r in data['exact'] if r['instance'] == name}
        c, s = pair['packing_class_direct']['upper'], pair['separation']['upper']
        wins['native' if c < s else 'CP-SAT' if s < c else 'tie'] += 1
    summary['exact_upper_bound_wins'] = dict(wins)
    summary['exact_nonempty_incumbents'] = sum(r['lower'] > 0 for r in data['exact'])
    summary['exact_optimal'] = sum(r['status'] == 'OPTIMAL' for r in data['exact'])
    write_json(out / 'summary.json', summary)
    print(json.dumps(dict(complete=True, summary=summary)), flush=True)


if __name__ == '__main__':
    main()
