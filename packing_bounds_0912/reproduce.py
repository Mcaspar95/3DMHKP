"""Verified entry point for the frozen December 8, 2026 benchmark."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FAMILIES = ['fs20', 'fs40', 'lifting', 'covers', 'phi_composed']
ENVIRONMENT = dict(PACKING_BOUNDS_BACKEND='native', PACKING_BOUNDS_LP_SECONDS='5',
                   PACKING_BOUNDS_REUSE_LP='1', PACKING_BOUNDS_COMPACT_LP='1',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')


def read(path):
    return json.loads(path.read_text())


def verify():
    manifest = read(ROOT / 'MANIFEST.json')
    for name, digest in manifest.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Package checksum mismatch: ' + name)
    original = read(ROOT / 'benchmark_reference/protocol.json')['source_hashes']
    for name, digest in original.items():
        if name.startswith(('src/', 'inputs/', 'tests/', 'reference/')) or name in ('worker.py', 'coordinator.py', 'preflight.py', 'smoke.py'):
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Frozen benchmark source/input differs: ' + name)
    if len(list((ROOT / 'inputs').glob('*.3kp'))) != 60:
        raise RuntimeError('Expected exactly 60 EP3 inputs')
    records = list((ROOT / 'benchmark_reference/runs').glob('*.json'))
    if len(records) != 240:
        raise RuntimeError('Expected 240 reference results')
    for path in records:
        x = read(path)
        c = x['result']['stats']['bound_metadata']['candidates']
        if not (c['families'] == FAMILIES and c['backend'] == 'native-cpp-gmp'
                and c['reuse_lp'] and c['compact_lp'] and x['limit'] == 3600):
            raise RuntimeError('Unexpected reference profile: ' + path.name)
    print('Verified package, unchanged benchmark sources, 60 inputs and 240 reference records.', flush=True)
    return manifest


def environment():
    runtime = read(ROOT / 'runtime.json')
    library = Path(runtime['highs_library'])
    if not library.is_file() or hashlib.sha256(library.read_bytes()).hexdigest() != runtime['library_sha256']:
        raise RuntimeError('HiGHS library moved/changed; rerun prepare_runtime.py')
    env = os.environ.copy()
    # Remove all inherited bound knobs, including future or diagnostic ones.
    for name in list(env):
        if name.startswith('PACKING_BOUNDS_') or name in ('NATIVE_BOUNDS_DEBUG', 'PYTHONPATH'):
            del env[name]
    env.update(ENVIRONMENT, PACKING_HIGHS_LIBRARY=str(library))
    return env


def versions(strict):
    expected = dict(line.split('==', 1) for line in (ROOT / 'requirements-benchmark.txt').read_text().splitlines() if line.strip())
    actual = {}
    mismatches = []
    for name, wanted in expected.items():
        try:
            actual[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual[name] = None
        if actual[name] != wanted:
            mismatches.append(f'{name}: expected {wanted}, got {actual[name]}')
    if sys.version_info[:3] != (3, 14, 10):
        mismatches.append(f'Python: expected 3.14.10, got {platform.python_version()}')
    if mismatches:
        print('Environment differences:\n  ' + '\n  '.join(mismatches), flush=True)
        if strict:
            raise RuntimeError('Install the pinned environment. --allow-version-drift is only for diagnostic commands.')
    return actual


def run(script, env, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)],
                   cwd=ROOT, env=env, check=True)


def validate_run(path, seconds):
    x = read(path)
    c = x['result']['stats'].get('bound_metadata', {}).get('candidates')
    if not x['validated'] or x['limit'] != seconds or x['lower_bound'] > x['upper_bound']:
        raise RuntimeError('Invalid run: ' + str(path))
    if c and (c['families'] != FAMILIES or c['backend'] != 'native-cpp-gmp' or not c['reuse_lp'] or not c['compact_lp']):
        raise RuntimeError('Incorrect bound portfolio: ' + str(path))
    if any(v['workers'] != 1 or v['seed'] != 0 for v in x['cp_calls']):
        raise RuntimeError('Incorrect solver settings: ' + str(path))
    if not all(v['checked'] for v in x['certificates']):
        raise RuntimeError('Unchecked root certificate: ' + str(path))
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['verify', 'preflight', 'smoke', 'quick', 'full'])
    ap.add_argument('--parallel', type=int, default=None,
                    help='full defaults to 48; quick defaults to 2')
    ap.add_argument('--seconds', type=int, default=30, help='quick only; full is always 3600')
    ap.add_argument('--names', nargs='+', default=['ep3-20-F-C-50'], help='quick only')
    ap.add_argument('--output-dir', default='quick_runs', help='quick only; must be a new directory')
    ap.add_argument('--allow-version-drift', action='store_true', help='diagnostics only; never full')
    args = ap.parse_args()
    if args.command == 'full' and args.allow_version_drift:
        ap.error('full requires the benchmark environment; version drift is diagnostic only')
    if args.command != 'quick' and (args.seconds != 30 or args.names != ['ep3-20-F-C-50'] or args.output_dir != 'quick_runs'):
        ap.error('--seconds, --names and --output-dir are for quick only')
    if args.seconds <= 0 or (args.parallel is not None and not 1 <= args.parallel <= 48):
        ap.error('seconds must be positive; parallel must be between 1 and 48')
    manifest = verify()
    if args.command == 'verify':
        return
    installed = versions(strict=not args.allow_version_drift)
    env = environment()
    if args.command in ('preflight', 'smoke'):
        run('preflight.py', env)
        if args.command == 'smoke':
            run('smoke.py', env)
        return
    if args.command == 'quick':
        for name in args.names:
            if name != Path(name).name or not (ROOT / 'inputs' / (name + '.3kp')).is_file():
                ap.error('Unknown input: ' + name)
        folder = (ROOT / args.output_dir).resolve()
        if not folder.is_relative_to(ROOT) or folder.exists():
            ap.error('--output-dir must be a new directory inside this bundle')
        folder.mkdir(parents=True)
        jobs = [(name, model, rot) for name in args.names for model in ('integrated', 'decomposed') for rot in (0, 1)]
        def execute(job):
            name, model, rot = job
            tag = f'{name}.rot{rot}.{model}'
            with (folder / (tag + '.log')).open('w') as log:
                subprocess.run([sys.executable, str(ROOT / 'worker.py'), '--name', name,
                                '--model', model, '--rotate', str(rot), '--seconds', str(args.seconds),
                                '--output-dir', str(folder)], env=env, cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=args.seconds + 300)
            x = validate_run(folder / (tag + '.json'), args.seconds)
            print(tag, x['status'], x['lower_bound'], x['upper_bound'], flush=True)
            return x
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel or 2) as pool:
            results = list(pool.map(execute, jobs))
        for name in args.names:
            for rot in (False, True):
                pair = [x for x in results if x['name'] == name and x['rotations'] == rot]
                if len({x['initial_hash'] for x in pair}) != 1:
                    raise RuntimeError('Initial packings differ between paired models')
        (folder / 'quick_validation.json').write_text(json.dumps(dict(passed=True, runs=len(results),
             diagnostic_only=True, seconds=args.seconds, versions=installed,
             python=sys.version, environment=ENVIRONMENT), indent=2) + '\n')
        return
    if platform.system() != 'Linux':
        raise RuntimeError('Full benchmark uses the Linux memory-admission coordinator. Use quick on macOS.')
    mem = dict((line.split(':', 1)[0], int(line.split()[1])) for line in Path('/proc/meminfo').read_text().splitlines())
    if mem['MemAvailable'] <= 24 * 1024**2:
        raise RuntimeError('Full benchmark reserves 24 GiB free memory. Use a larger machine or quick diagnostics.')
    parallel = args.parallel or 48
    profile = dict(seconds=3600, models=['integrated', 'decomposed'], rotations=[0, 1],
                   families=FAMILIES, environment=ENVIRONMENT, parallel=parallel,
                   solver_workers=1, seed=0, versions=installed, python=sys.version,
                   package_manifest_sha256=hashlib.sha256((ROOT / 'MANIFEST.json').read_bytes()).hexdigest(),
                   runtime=read(ROOT / 'runtime.json'))
    stamp = ROOT / 'reproduction_profile.json'
    if stamp.exists() and read(stamp) != profile:
        raise RuntimeError('Existing run uses a different profile. Extract a fresh bundle for a different configuration.')
    if not stamp.exists() and ((ROOT / 'runs').exists() or (ROOT / 'protocol.json').exists()):
        raise RuntimeError('Untracked run outputs exist. Extract a fresh bundle before full reproduction.')
    stamp.write_text(json.dumps(profile, indent=2) + '\n')
    # Always rerun gates locally; the archived pass flags are evidence, not permission to skip.
    run('preflight.py', env)
    run('smoke.py', env)
    run('coordinator.py', env, '--models', 'integrated', 'decomposed', '--rotations', 0, 1,
        '--seconds', 3600, '--parallel', parallel)
    state = read(ROOT / 'status.json')
    if state['failed'] or state['completed'] != 240:
        raise RuntimeError('Benchmark incomplete; inspect status.json and logs/')
    for job in read(ROOT / 'jobs.json'):
        validate_run(ROOT / 'runs' / (job['tag'] + '.json'), 3600)
    if read(ROOT / 'report_status.json')['returncode'] != 0:
        raise RuntimeError('Search finished, but report generation failed; inspect report.log')
    run('compare_reference.py', env)
    print('All 240 runs validated; CSV/JSON summaries and PDF generated.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
