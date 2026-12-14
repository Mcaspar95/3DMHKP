"""Four concurrent, single-worker runs; frozen code and paired saved starts."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'experiments/bound_screen_pilot_20261129/pilot'
NAMES = ['ep3-40-U-R-90', 'ep3-60-F-C-50']
VARIANTS = ['v1', 'enhanced']
FILES = ['packing_bounds.py', 'packing_bound_stack.py', 'packing_bound_candidates.py',
         'packing_geometry.py', 'packing_integrated.py']


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    rows = list(csv.reader((HERE / 'inputs' / (name + '.3kp')).open()))
    items = []
    for r in rows[1:]:
        if r:
            items.extend([(tuple(map(int, r[2:5])), int(r[5]))] * int(r[6]))
    return dict(name=name, m=1, vehicles={0: tuple(map(int, rows[0][1:4]))},
                items={i: d for i, (d, p) in enumerate(items)},
                revenues={i: p for i, (d, p) in enumerate(items)}, allow_rotations=True)


def child(name, variant):
    sys.path.insert(0, str(HERE / 'src'))
    import packing_bounds as pb
    from packing_integrated import solve
    # All imports complete before the common release; counted setup begins in solve().
    pb._dependencies()
    from ortools.sat.python import cp_model
    key = name + '_' + variant
    start = json.loads((HERE / (name + '_start.json')).read_text())
    (HERE / (key + '.ready')).touch()
    while not (HERE / 'release.json').exists():
        time.sleep(.05)
    begin_cpu = time.process_time()
    with (HERE / (key + '.events.jsonl')).open('w', buffering=1) as f:
        def progress(e):
            f.write(json.dumps(dict(e, process_cpu_seconds=time.process_time()-begin_cpu)) + '\n')
        result = solve(load(name), seconds=3600, variant=variant,
                       initial=start['packing'], seed=0, progress=progress)
    result.update(process_cpu_seconds=time.process_time()-begin_cpu,
                  host=platform.node(), initialization_seconds=start['seconds'])
    write(HERE / (key + '.json'), result)
    print(key, result['status'], result['lower_bound'], result['upper_bound'], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', choices=NAMES)
    ap.add_argument('--variant', choices=VARIANTS)
    args = ap.parse_args()
    if args.case:
        child(args.case, args.variant)
        return
    if (HERE / 'protocol.json').exists():
        raise RuntimeError('Existing run: inspect it rather than silently restarting')
    (HERE / 'src').mkdir(exist_ok=True)
    (HERE / 'inputs').mkdir(exist_ok=True)
    old_protocol = json.loads((OLD / 'protocol.json').read_text())
    for filename in FILES:
        assert digest(ROOT / filename) == old_protocol['sources'][filename], 'Pilot source changed'
        shutil.copy2(ROOT / filename, HERE / 'src' / filename)
    for name in NAMES:
        shutil.copy2(ROOT / 'instances/Pisinger_Egeblad_09' / (name + '.3kp'), HERE / 'inputs')
        shutil.copy2(OLD / (name + '_1_start.json'), HERE / (name + '_start.json'))
    import ortools, highspy, numpy, scipy
    protocol = dict(started_utc=datetime.now(timezone.utc).isoformat(), names=NAMES,
        rotations=True, variants=VARIANTS, seconds_per_run=3600, workers=1, seed=0,
        concurrent_instances=4, host=platform.node(), machine=platform.machine(),
        logical_cpus=4, memory_bytes=17179869184,
        sources={f: digest(HERE / 'src' / f) for f in FILES},
        runner_sha256=digest(Path(__file__)),
        inputs={n: digest(HERE / 'inputs' / (n + '.3kp')) for n in NAMES},
        starts={n: digest(HERE / (n + '_start.json')) for n in NAMES},
        python=platform.python_version(), ortools=ortools.__version__,
        highs=highspy.Highs().version(), numpy=numpy.__version__, scipy=scipy.__version__,
        timing='3600s end-to-end deadline, including setup and search; shared saved greedy initialization outside budget.',
        pairing='Same code as 60s pilot; identical saved packing, seed, volume cap, geometry, symmetry, worker count. Only bound-stack variant differs; cumulative constraints disabled.',
        interpretation='Concurrent local runs on four logical CPUs. CPU progress recorded; OS contention remains possible. One seed/repeat; no general speedup claim.',
        full_batch_started=False)
    write(HERE / 'protocol.json', protocol)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    jobs = []
    for name in NAMES:
        for variant in VARIANTS:
            key = name + '_' + variant
            log = (HERE / (key + '.log')).open('w')
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--case', name, '--variant', variant], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT)
            jobs.append((key, proc, log))
    start = time.monotonic()
    while not all((HERE / (key + '.ready')).exists() for key, _, _ in jobs):
        if any(p.poll() is not None for _, p, _ in jobs) or time.monotonic()-start > 120:
            for _, p, _ in jobs:
                p.terminate()
            raise RuntimeError('Worker failed before common release; inspect logs')
        time.sleep(.1)
    write(HERE / 'release.json', dict(utc=datetime.now(timezone.utc).isoformat(),
          pids={k: p.pid for k, p, _ in jobs}))
    print('RELEASED', [k for k, _, _ in jobs], flush=True)
    while any(p.poll() is None for _, p, _ in jobs):
        write(HERE / 'status.json', dict(utc=datetime.now(timezone.utc).isoformat(),
              elapsed=time.monotonic()-start, processes={k: p.poll() for k, p, _ in jobs}))
        time.sleep(10)
    for key, p, log in jobs:
        log.close()
        if p.returncode:
            raise RuntimeError(f'{key} failed: {p.returncode}')
    results = [json.loads((HERE / (key + '.json')).read_text()) for key, _, _ in jobs]
    write(HERE / 'results.json', results)
    write(HERE / 'status.json', dict(completed=True, utc=datetime.now(timezone.utc).isoformat()))
    print('COMPLETE', len(results), flush=True)


if __name__ == '__main__':
    main()
