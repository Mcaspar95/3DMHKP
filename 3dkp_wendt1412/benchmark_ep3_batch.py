"""Resumable, frozen-input Persistent Search sweep of journal ep3 or Mohanty instances."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from fractions import Fraction
import csv
import fcntl
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import platform
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
PATTERN = re.compile(r'ep3-(20|40|60)-[CDFLU]-[CR]-(50|90)\.json$')


def discover(folder, suite='ep3'):
    if suite == 'mohanty':
        return sorted(p.resolve() for p in Path(folder).glob('instance*.json')
                      if re.fullmatch(r'instance\d{2}[abc]?\.json', p.name))
    return sorted((p.resolve() for p in Path(folder).glob('ep3-*.json') if PATTERN.fullmatch(p.name)),
                  key=lambda p: (int(p.stem.split('-')[1]), p.name))


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def volume_bound(path):
    raw = json.loads(Path(path).read_text())
    # Relax all containers into one volume pool and ignore nonnegative travel.
    # This bounds revenue and therefore also revenue minus travel cost.
    if raw.get('gamma', 1) < 0:
        raise ValueError('Volume objective bound requires nonnegative routing costs')
    containers = list(raw['containers'].values()) if raw.get('containers') else [raw['container']]*raw.get('m', 1)
    profits = {i: Fraction(str(p)) for i, p in raw['revenues'].items()}
    volumes = {i: math.prod(d) for i, d in raw['items'].items()}
    remaining = sum(math.prod(container) for container in containers)
    bound = Fraction(0)
    for i in sorted(volumes, key=lambda i: profits[i]/volumes[i], reverse=True):
        taken = min(remaining, volumes[i])
        bound += taken*profits[i]/volumes[i]
        remaining -= taken
        if not remaining: break
    return math.floor(bound) if all(p.denominator == 1 for p in profits.values()) else float(bound)


def run_one(path, output, seed, seconds):
    output = Path(output)
    sys.path.insert(0, str(output/'source_snapshot'))
    from benchmark_integrated import run
    from bks_io import load_bks
    from integrated_search import validate_incumbent
    row = run(path, seed, seconds, 'persistent', output)
    instance, solution = load_bks(output/row['solution'])
    validate_incumbent(instance, solution)
    upper = volume_bound(path)
    if solution.objective > upper+1e-7:
        raise ValueError('Validated profit exceeds the volume relaxation upper bound')
    row.update(volume_upper_bound=upper,
               gap_to_volume_bound_percent=100*(upper-solution.objective)/max(1, abs(upper)),
               last_improvement_seconds=row['history'][-1]['seconds'],
               validated=True, finished_utc=datetime.now(timezone.utc).isoformat())
    atomic_text(output/(Path(path).stem+'.result.json'), json.dumps(row, indent=2)+'\n')
    return row


def report(output, manifest, rows, errors, active, status):
    rows = sorted(rows, key=lambda r: Path(r['instance']).name)
    payload = dict(status=status, completed=len(rows), total=len(manifest['instances']),
                   failed=len(errors), active=active, updated_utc=datetime.now(timezone.utc).isoformat(),
                   seconds_per_instance=manifest['seconds'], seed=manifest['seed'], workers=manifest['workers'],
                   results=rows, errors=errors)
    atomic_text(output/'results.json', json.dumps(payload, indent=2)+'\n')
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['instance','objective','revenue','travel_cost','served','volume_upper_bound','gap_to_volume_bound_percent',
                     'wall_seconds','last_improvement_seconds','initial_objective','solution'])
    for r in rows:
        writer.writerow([Path(r['instance']).stem, r['objective'], r['revenue'], r['travel_cost'], r['served'], r['volume_upper_bound'],
                         r['gap_to_volume_bound_percent'], r['wall_seconds'], r['last_improvement_seconds'],
                         r['stats'].get('initial_objective'), r['solution']])
    atomic_text(output/'results.csv', stream.getvalue())
    suite = manifest.get('suite', 'ep3')
    suite_label = 'Mohanty suite' if suite == 'mohanty' else 'journal ep3 suite'
    lines = [f'# Persistent Search: {suite_label}', '',
             f"**{status}: {len(rows)} / {len(manifest['instances'])} completed; {len(errors)} failed.**", '',
             f"Budget: {manifest['seconds']:g} wall-clock seconds per instance. Seed: {manifest['seed']}. Concurrent runs: {manifest['workers']}.", '',
             f"Only the selected {suite_label} instances are included. Solver code and inputs are frozen in this output directory. No BKS or reference solutions seed the runs. Each saved solution is independently reloaded and validated.", '',
             'The process-enforced budget includes solver startup, imports, loading and search validation. Post-run artifact writing and audit are outside timing. The volume bound pools all container volumes in a fractional-knapsack relaxation and ignores travel cost, geometry and payload. It bounds net objective but is not a known optimum. One seed per instance is a descriptive sweep, not a statistical comparison.', '',
             'Progress is saved after every instance. Create a file named `STOP` here to stop scheduling after active instances finish; remove it and use `--resume` to continue. Original BKS files are untouched.', '']
    if active: lines += ['Currently running: '+', '.join(active)+'.', '']
    lines += ['| Instance | Net objective | Revenue | Travel cost | Served | Volume upper bound | Bound gap | Wall seconds | Solution |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {Path(r['instance']).stem} | {r['objective']:,.2f} | {r['revenue']:,.2f} | {r['travel_cost']:,.2f} | {r['served']} | {r['volume_upper_bound']:,.2f} | {r['gap_to_volume_bound_percent']:.2f}% | {r['wall_seconds']:.3f} | [BKS]({r['solution']}) |")
    if errors:
        lines += ['', '## Failed runs', ''] + [f"- {name}: see traceback in results.json." for name in errors]
    lines += ['', '[CSV table](results.csv) · [Full results and histories](results.json) · [Frozen manifest](manifest.json)']
    atomic_text(output/'RESULTS.md', '\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['ep3', 'mohanty'], default='ep3')
    parser.add_argument('--instances', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--size', type=int, choices=[20,40,60], help='Restrict to the selected ep3 item count')
    parser.add_argument('--limit', type=int, help='Optional small smoke-test subset')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.workers < 1:
        parser.error('seconds and workers must be positive and finite')
    if args.size is not None and args.suite != 'ep3':
        parser.error('--size applies only to ep3')
    folder = args.instances or ROOT/('instances/Mohanty-instances' if args.suite == 'mohanty' else 'instances/Pisinger_Egeblad_09')
    output = args.output.resolve()
    if args.resume:
        manifest = json.loads((output/'manifest.json').read_text())
        for relative, digest in manifest['sha256'].items():
            if hashlib.sha256((output/relative).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Frozen file changed: {relative}')
    else:
        instances = discover(folder, args.suite)
        if args.size is not None:
            instances = [p for p in instances if int(p.stem.split('-')[1]) == args.size]
        if args.limit is not None:
            if args.limit < 1: parser.error('--limit must be positive')
            instances = instances[:args.limit]
        if not instances: parser.error('No matching instances found')
        output.mkdir(parents=True, exist_ok=False)
        source = output/'source_snapshot';source.mkdir()
        inputs = output/'input_snapshot';inputs.mkdir()
        for path in [*ROOT.glob('*.py'), ROOT/'native_decoder.c']:
            shutil.copy2(path, source/path.name)
        frozen = []
        for path in instances:
            shutil.copy2(path, inputs/path.name)
            if path.with_suffix('.3kp').exists(): shutil.copy2(path.with_suffix('.3kp'), inputs/path.with_suffix('.3kp').name)
            raw = json.loads(path.read_text())
            if raw.get('source') and Path(raw['source']).name == raw['source']:
                original = path.parent/raw['source']
                if original.is_file(): shutil.copy2(original, inputs/original.name)
            frozen.append(str((inputs/path.name).resolve()))
        manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                        python=sys.version, seconds=args.seconds, item_count_filter=args.size, suite=args.suite,
                        seed=args.seed, workers=args.workers, instances=frozen,
                        original_instances=[str(p) for p in instances],
                        sha256={str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for folder in [source,inputs] for p in folder.iterdir() if p.is_file()})
        atomic_text(output/'manifest.json', json.dumps(manifest,indent=2)+'\n')
    lock = (output/'batch.lock').open('a')
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('A coordinator is already running for this output directory')
    atomic_text(output/'coordinator.pid', str(os.getpid())+'\n')
    sys.path.insert(0, str(output/'source_snapshot'))
    from bks_io import load_bks
    from integrated_search import validate_incumbent
    rows = []
    for path in manifest['instances']:
        saved = output/(Path(path).stem+'.result.json')
        if saved.exists():
            row = json.loads(saved.read_text())
            instance, solution = load_bks(output/row['solution']);validate_incumbent(instance,solution)
            if solution.objective != row['objective']: raise ValueError('Saved result disagrees with packing')
            rows.append(row)
    done = {r['instance'] for r in rows}
    pending = iter(p for p in manifest['instances'] if p not in done)
    errors = {}
    active = {}
    report(output,manifest,rows,errors,[],'RUNNING')
    with ProcessPoolExecutor(max_workers=manifest['workers'],mp_context=mp.get_context('spawn')) as pool:
        exhausted = False
        while active or not exhausted:
            if (output/'STOP').exists(): exhausted = True
            while not exhausted and len(active) < manifest['workers']:
                path = next(pending,None)
                if path is None:
                    exhausted = True
                    break
                active[pool.submit(run_one,path,str(output),manifest['seed'],manifest['seconds'])] = path
                report(output,manifest,rows,errors,[Path(p).stem for p in active.values()],'RUNNING')
            if not active: break
            ready,_ = wait(active,timeout=5,return_when=FIRST_COMPLETED)
            for future in ready:
                path = active.pop(future)
                try: rows.append(future.result())
                except Exception: errors[Path(path).stem] = traceback.format_exc()
                report(output,manifest,rows,errors,[Path(p).stem for p in active.values()],'RUNNING')
    status = 'COMPLETE' if len(rows)==len(manifest['instances']) else ('FAILED' if errors else 'STOPPED')
    report(output,manifest,rows,errors,[],status)
    print(f'{status}: {len(rows)}/{len(manifest["instances"])}; {len(errors)} failures',flush=True)


if __name__ == '__main__': main()
