"""Reproducible fixed-orientation comparison; writes results and full packings."""
import argparse
import hashlib
import json
import platform
import statistics
from pathlib import Path

from continuous_3dkp import solve
from instance_io import load_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instances', type=Path, nargs='+')
    parser.add_argument('--seconds', type=float, default=5.)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--population', type=int, default=20)
    parser.add_argument('--methods', nargs='+', choices=['continuous', 'continuous_explore', 'continuous_sa', 'adam_sa', 'binary_sa', 'binary_force'],
                        default=['continuous', 'binary_sa', 'binary_force'])
    parser.add_argument('--output', type=Path, default=Path('experiments/continuous_3dkp_pilot/results.json'))
    args = parser.parse_args()
    methods = args.methods
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_names = ['continuous_3dkp.py', 'benchmark_continuous_3dkp.py', 'mlx_relaxation.py',
                    'mlx_force_sa.py', 'mlx_feasible_archive.py', 'metaheuristics.py', 'instance_io.py', 'test_continuous_3dkp.py']
    sources = {}
    snapshot = args.output.parent / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for name in source_names:
        data = Path(__file__).with_name(name).read_bytes()
        (snapshot/name).write_bytes(data)
        sources[name] = hashlib.sha256(data).hexdigest()
    report = {'configuration': {'seconds': args.seconds, 'seeds': args.seeds,
              'population': args.population, 'methods': methods,
              'adam_warm_start_seconds': 15,
              'continuous_sa': {'position_sigma': .03, 'inclusion_sigma': .15, 'uniform_reinsertion_probability': .08},
              'exploration': {'restart_after_seconds': 30, 'reinsert_every_seconds': 2,
                              'excluded_threshold': .01, 'reinsert_probability': .25, 'reinsert_strength': .1},
              'block_size': 10, 'rotations': False,
              'routing': False, 'truck_count': 1, 'timing': 'end-to-end after shape-specific warmup',
              'python': platform.python_version(), 'platform': platform.platform(), 'source_sha256': sources},
              'runs': []}
    for path in args.instances:
        instance = load_instance(path, gamma=0)
        for method in methods:
            solve(instance, method=method, seconds=30, max_steps=10, population=args.population, seed=0)
        for seed in args.seeds:
            offset = seed % len(methods)
            for method in methods[offset:]+methods[:offset]:
                solution, stats = solve(instance, method=method, seconds=args.seconds, population=args.population, seed=seed)
                row = {'instance': path.stem, 'input_path': str(path.resolve()),
                       'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'method': method, 'seed': seed, 'profit': solution.objective,
                       'items': len(solution.served), **stats, 'packing': solution.packing_as_dicts()}
                report['runs'].append(row)
                args.output.write_text(json.dumps(report, indent=2)+'\n')
                print({k: v for k, v in row.items() if k not in ('packing', 'history', 'exploration_events', 'input_sha256', 'input_path')}, flush=True)
    for path in args.instances:
        print(path.stem, {method: statistics.mean(r['profit'] for r in report['runs']
              if r['instance']==path.stem and r['method']==method) for method in methods}, flush=True)


if __name__ == '__main__':
    main()
