"""Compare Anchor SA, unbiased MLX SA and biased MLX SA on equal search budgets."""
import argparse
import csv
import math
import statistics
import time
from pathlib import Path
from anchor_sa import anchor_repair_simulated_annealing
from instance_io import load_instance
from metaheuristics import simulated_annealing, validate_solution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instances', nargs='+', type=Path)
    parser.add_argument('--seconds', type=float, default=5)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--bias', type=float, default=3.0)
    parser.add_argument('--output', type=Path, default=Path('compaction_results.csv'))
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    methods = ['anchor', 'mlx', 'mlx_biased']
    rows = []
    # Warm up native/Metal compilation before timed trials.
    first = load_instance(args.instances[0])
    for method in methods:
        solver = anchor_repair_simulated_annealing if method == 'anchor' else simulated_annealing
        extra = {} if method == 'anchor' else dict(absolute_backend='mlx', absolute_relaxation_steps=1,
                                                  mlx_compaction_bias=args.bias if method == 'mlx_biased' else 0)
        solver(first, iterations=1, population_size=50, seed=0, **extra)
    for path in args.instances:
        instance = load_instance(path)
        assert instance['m'] == 1 and instance['gamma'] == 0
        for seed in args.seeds:
            # Rotate order to reduce systematic thermal/order effects.
            order = methods[seed % 3:] + methods[:seed % 3]
            for method in order:
                state = {}
                def progress(solution):
                    if 'start' not in state:
                        state['start'] = time.perf_counter()
                        state['initial'] = solution.objective
                def temperature():
                    fraction = min(1, (time.perf_counter() - state['start']) / args.seconds)
                    initial = max(1, sum(instance['revenues'].values()) * .05)
                    return initial * math.exp(math.log(1e-6 / initial) * fraction)
                solver = anchor_repair_simulated_annealing if method == 'anchor' else simulated_annealing
                extra = {} if method == 'anchor' else dict(absolute_backend='mlx', absolute_relaxation_steps=1,
                                                          mlx_compaction_bias=args.bias if method == 'mlx_biased' else 0)
                initial = solver(instance, iterations=0, seed=seed, population_size=50, **extra)
                start = time.perf_counter()
                solution = solver(instance, iterations=10**9, time_limit=args.seconds, seed=seed,
                                  population_size=50, cooperative_interval=10, cotrans_probability=.1,
                                  cooling_rate=1, temperature_control=temperature,
                                  progress_callback=progress, progress_interval=10, **extra)
                total = time.perf_counter() - start
                search = time.perf_counter() - state['start']
                validate_solution(instance, solution)
                row = dict(instance=path.stem, method=method, seed=seed, profit=solution.objective,
                           initial_population_best=state['initial'], initial_incumbent=initial.objective,
                           search_gain=solution.objective-initial.objective, items=len(solution.served), search_seconds=search,
                           total_seconds=total, steps=solution.search_steps, bias=args.bias if method=='mlx_biased' else 0)
                rows.append(row)
                with args.output.open('w', newline='') as f:
                    writer=csv.DictWriter(f, fieldnames=list(row));writer.writeheader();writer.writerows(rows)
                print(row, flush=True)
    print('\nMean feasible profit:')
    for path in args.instances:
        print(path.stem, {method: round(statistics.mean(r['profit'] for r in rows if r['instance']==path.stem and r['method']==method), 1) for method in methods})

if __name__ == '__main__':
    main()
