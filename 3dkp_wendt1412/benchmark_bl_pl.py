"""Benchmark classic BL/PL heuristics against the cooperative population SA."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from compare_knapsack_heuristics import compare
from convert_bl_pl_instances import INSTANCE_DIR, SOURCE_NAMES
from instance_io import load_instance
from metaheuristics import simulated_annealing, validate_solution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5_000,
                        help="decentralized transitions per SA chain (default: 5000)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=0,
                        help="SA worker processes; 0 selects available CPU cores")
    args = parser.parse_args()
    print("instance method       best       mean   pieces    seconds")
    for name in SOURCE_NAMES:
        path = INSTANCE_DIR / f"{name}.json"
        instance = load_instance(path)
        for result in compare(path):
            print(f"{name:<8} {result.heuristic:<8} {result.revenue:>9.0f} "
                  f"{result.revenue:>10.1f} {result.pieces:>8} {result.seconds:>10.4f}")
        revenues, counts, durations = [], [], []
        for seed in args.seeds:
            started = time.perf_counter()
            solution = simulated_annealing(
                instance, iterations=args.iterations, seed=seed,
                population_size=50, cotrans_probability=0.1,
                cooperative_interval=100, parallel_workers=args.workers,
                absolute_relaxation_steps=0,
            )
            durations.append(time.perf_counter() - started)
            validate_solution(instance, solution)
            revenues.append(solution.revenue)
            counts.append(len(solution.served))
        print(f"{name:<8} {'SA(50)':<8} {max(revenues):>9.0f} "
              f"{statistics.mean(revenues):>10.1f} {max(counts):>8} "
              f"{statistics.mean(durations):>10.4f}")


if __name__ == "__main__":
    main()
