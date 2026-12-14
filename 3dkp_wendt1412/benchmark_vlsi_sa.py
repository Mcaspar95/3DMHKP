"""Short reproducible CPU pilot; reports feasible objectives and actual runtime."""
import argparse
import json
import time
from pathlib import Path
from instance_io import load_instance
from metaheuristics import simulated_annealing, validate_solution
from vlsi_sa import vlsi_blend_simulated_annealing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instances', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for name in ['ep3-20-C-C-50.json', 'ep3-40-D-R-50.json', 'ep3-60-L-R-90.json']:
        data = load_instance(args.instances / name, m=1, gamma=0)
        for seed in [1, 2]:
            for label, solver, extras in [
                    ('existing_native_sa', simulated_annealing,
                     dict(parallel_workers=1, absolute_backend='native', cooperative_interval=10)),
                    ('vlsi_blend_sa', vlsi_blend_simulated_annealing, {})]:
                start = time.monotonic()
                result = solver(data, iterations=1_000_000, time_limit=args.seconds,
                                population_size=4, seed=seed, **extras)
                elapsed = time.monotonic() - start
                validate_solution(data, result)
                row = dict(instance=name, seed=seed, solver=label, seconds=round(elapsed, 3),
                           objective=result.objective, served=len(result.served), steps=result.search_steps)
                if label == 'vlsi_blend_sa':
                    row['initial_objective'] = result.initial_feasible_revenue  # gamma=0 in this pilot
                rows.append(row)
                print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(dict(budget_seconds=args.seconds, population=4,
                                          note='CPU pilot, two seeds; different initialization and cooling policies. '
                                               'Not a tuned comparison or GPU comparison.', results=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
