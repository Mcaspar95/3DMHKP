"""Compare identical insertion workloads, independent of search trajectories."""
import argparse
import json
from pathlib import Path
import statistics
import time

from constructive_heuristics import run_heuristic
from instance_io import load_instance
from persistent_search import PersistentSearch


def measure(path, repeats=3):
    data = load_instance(path)
    seed = run_heuristic(data, 'Constructive knapsack', 42)
    cpu = PersistentSearch(data)
    gpu = PersistentSearch(data, repair_backend='mlx')
    workloads = []
    for vehicle, boxes in seed.packing.items():
        retained = boxes[:-3] if len(boxes) > 3 else boxes[:1]
        kept = {p.customer for p in retained}
        for customer in data['items']:
            if customer not in kept:
                workloads.append((customer, vehicle, retained))
    expected = [cpu._insert(*args, time.monotonic()+60) for args in workloads]
    actual = [gpu._insert(*args, time.monotonic()+60) for args in workloads]
    if actual != expected:
        raise AssertionError('GPU insertion differs from exact CPU insertion')
    timings = {'native': [], 'mlx': []}
    # Alternate order; compilation is excluded, but conversion and sync are included.
    for iteration in range(repeats):
        methods = [('native', cpu), ('mlx', gpu)]
        if iteration % 2:
            methods.reverse()
        for name, session in methods:
            started = time.perf_counter()
            for args in workloads:
                session._insert(*args, time.monotonic()+60)
            timings[name].append(time.perf_counter()-started)
    medians = {name: statistics.median(values) for name, values in timings.items()}
    refills = []
    for vehicle, boxes in seed.packing.items():
        retained = boxes[:-3] if len(boxes) > 3 else boxes[:1]
        kept = {p.customer for p in retained}
        incoming = [i for i in data['items'] if i not in kept][:6]
        pending = list(dict.fromkeys(incoming + [p.customer for p in boxes[-3:]
                                                 if p.customer not in kept]))
        refills.append((vehicle, retained, pending))
    for vehicle, retained, pending in refills:
        expected, actual = list(retained), list(retained)
        cpu._refill(pending, vehicle, expected, time.monotonic()+60)
        gpu._refill(pending, vehicle, actual, time.monotonic()+60)
        if actual != expected:
            raise AssertionError('GPU refill differs from ordered CPU refill')
    refill_timings = {'native': [], 'mlx': []}
    for iteration in range(repeats):
        methods = [('native', cpu), ('mlx', gpu)]
        if iteration % 2:
            methods.reverse()
        for name, session in methods:
            started = time.perf_counter()
            for _ in range(10):
                for vehicle, retained, pending in refills:
                    session._refill(pending, vehicle, list(retained), time.monotonic()+60)
            refill_timings[name].append(time.perf_counter()-started)
    refill_medians = {name: statistics.median(values) for name, values in refill_timings.items()}
    return dict(instance=path, insertions=len(workloads), exact_parity=True,
                timings=timings, median_seconds=medians,
                speedup=medians['native']/medians['mlx'], gpu=gpu.mlx_insertion.stats,
                refill_timings=refill_timings, refill_median_seconds=refill_medians,
                refill_speedup=refill_medians['native']/refill_medians['mlx'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances', nargs='+', default=[
        'instances/TRP/E-n51-29.json', 'instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [measure(path) for path in args.instances]
    args.output.write_text(json.dumps(rows, indent=2)+'\n')
    print(json.dumps(rows, indent=2))
