# Integrated search pilot

The first implementation is a fixed-mixture, feasible large-neighborhood search.
Select **Integrated Search** in the GUI and the default **Time limit (s)** is now 300.
No saved BKS or reference routes are loaded automatically.

It starts from greedy revenue, constructive knapsack, and VLSI profit/density
seeds. Search maintains ordered vehicle pools, actual packings, and routes.
Moves change priorities, relocate customers, exchange customers, ruin/rebuild a
customer group, or change the packing coordinate frame. Identically shaped boxes
can exchange customer labels between vehicles without rebuilding their geometry,
provided the resulting payloads remain feasible. Only affected vehicles are
recomputed. Route insertion costs guide allocation; 2-opt polishes routes and
visits with negative marginal contribution are removed.

Fast native greedy packing is supplemented with the existing bounded knapsack
search on inter-vehicle moves, capped at 20 ms per affected vehicle. The knapsack
routine now accepts an optional monotonic deadline; default behavior is unchanged.
Deadline-limited results are not cached as settled results. Search also injects
fresh constructive seeds, retains a small diverse elite pool, and accepts modest
deterioration using a cooling temperature. Best validated feasible output is
retained separately from the current search state.

This is deliberately the first integration stage: operator weights are fixed;
GA, MLX, exact Benders, and whole-load recombination are not yet scheduled.

## Python interface

```python
from instance_io import load_instance
from integrated_search import integrated_search, IntegratedSearch

instance = load_instance('instances/TRP/E-n51-29.json')
solution = integrated_search(instance, time_limit=300, seed=42)

# Continue the same session, retaining its caches, RNG, and elite pool.
session = IntegratedSearch(instance, seed=42, warm_start=solution)
solution = session.advance(300)
solution = session.advance(300)
```

`integrated_search` charges session setup to its budget. `advance` spends an
additional slice and reports cumulative session search time. Python/GUI deadlines
are cooperative at operation boundaries, so an in-flight constructor or decoder
can overrun; rendering callbacks also consume wall time. Use the benchmark process
guard for the process-enforced experiment. Warm starts are independently validated.
Runtime-limited runs need not follow identical trajectories on repeated execution.

## Benchmark protocol

The requested instances are `instances/TRP/E-n51-29.json` and
`instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json` (the journal single-truck case).
Its fractional volume upper bound is about 604,880. The similarly named
`Pisinger_ep3D/ep3d-60-U-R-90.json` is a different dataset, with a much larger
profit scale; results must not be compared between them.

```sh
.venv/bin/python benchmark_integrated.py --seconds 300 --seeds 42 43 44 \
    --output experiments/integrated_new_run
```

Each method gets its own fresh process and the requested parent wall-clock budget (300 seconds by default),
including process startup, imports, instance loading, initialization, and validation
before incumbent publication. The process is terminated if necessary. Only
validated incumbents published within the deadline count. Parent timing can exceed
the requested budget slightly due to OS scheduling. Post-run audit and writing BKS/JSON
artifacts happen after timing. Existing output directories are rejected.

The baseline repeatedly runs every applicable standalone constructor, increasing
the seed after each portfolio pass. It includes historical HEUR1–4 for the
unweighted instance; these are inapplicable to the weighted fleet instance.
Compilation/setup costs are included, and unsupported methods are recorded.
The report also retains individual constructor outcomes, making comparison against
both a single portfolio pass and 30 seconds of restarts possible.

Solutions are saved beside the results as portable BKS files; the original instance
BKS files are not overwritten. The experiment does not use known routes, saved
incumbents, or optimal costs for initialization or scoring.

## Recorded pilot

The [journal-instance rerun](experiments/integrated_30s_journal/RESULTS.md)
uses the intended ep3-60-U-R-90 data and unchanged search implementation.
All three runs beat the equal-time constructor portfolio: mean 552,911
versus 517,712 (+6.80%), best 555,725;
the fractional-volume integer upper bound is 604,879.

The [earlier pilot](experiments/integrated_30s/RESULTS.md) remains available for
its fleet results (mean gain 1.04%) and audit history. Its 17.14% single-truck gain
belongs to the different ep3d dataset and does not describe the journal instance.

## 300-second diagnostic

The next diagnostic runs the unchanged search for 300 seconds on each instance,
seed 42, with no BKS warm start. It uses the existing 30-second constructor
results as historical references, not as an equal-time 300-second baseline.
The cooling schedule depends on the requested horizon, so a 300-second run is
not an exact continuation of its earlier 30-second trajectory.

```sh
.venv/bin/python benchmark_integrated.py --seconds 300 --seeds 42 \
    --methods integrated --output experiments/integrated_300s_new_run
```

The API, benchmark CLI, and GUI time-limit defaults are now 300 seconds.
The GUI common time-limit field applies to whichever solver is selected.
Historical 30-second results remain unchanged.

The separately selectable [Persistent Search](PERSISTENT_SEARCH.md) implements
elite replacement, stagnation-based restarts, and bounded geometry-preserving
local repair. Integrated Search remains the control for comparisons.

The [completed 300-second comparison](experiments/persistent_300s/RESULTS.md)
records both the original control and the experimental Persistent Search, with
saved solutions and operator evidence. It uses one seed per instance.
