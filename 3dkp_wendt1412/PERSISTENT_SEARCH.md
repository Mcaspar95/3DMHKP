# Persistent Search (experimental)

Select **Persistent Search** in the GUI for the new variant. **Integrated Search**
remains available as the control. Both use the current default wall-clock budget
of 300 seconds, support warm starts, and return validated feasible incumbents.

The changes are deliberately limited to the first improvement stage:

- Elite entries with the same customer partition are replaced by a better state.
  A separate reference preserves the best search state for later restarts.
- Search restarts after three seconds without a best-incumbent improvement rather
  than restarting the fleet every second. Restarts cycle between the best state,
  another elite state, and a fresh constructor. Progress and restart counters
  survive calls to `advance`.
- Local repair removes one to four spatially related boxes, tries up to six
  rejected boxes in the exposed space, then attempts to refill the removed boxes.
  Every retained box keeps its position and orientation. All legal orientations
  and face-corner candidates are considered for inserted boxes. Weight limits,
  container boundaries, and non-overlap are enforced during insertion.
- A local repair receives at most an 80 ms cooperative slice and is scheduled
  against a target of 25% of the search slice. The remaining effort uses the
  original priorities, assignments, shape swaps, and bounded knapsack repair.
- Operator statistics now include elapsed proposal/evaluation seconds, accepted
  proposals, incumbent gain, and unchanged-solution counts. These timings exclude
  common archive/reporting overhead. This is instrumentation for future adaptive
  scheduling; operator weights are not yet learned online.

The original solver is not silently replaced. Neither variant loads saved BKS or
reference routes automatically. Exact repair, GPU islands, and full-load
recombination remain later experiments.

## Cooperative population pilot

The separate **Cooperative Persistent Search** GUI option runs four persistent
members under one total wall-clock budget. The original **Persistent Search**
remains the control. Members retain independent random generators, current and
personal-best states, elite archives, and active-search stagnation clocks.
Different constructor choices initialize the members.

After a round of local proposals, each member may perform peer-guided cavity
repair. A uniformly selected peer contributes customers it serves that the
recipient does not. The recipient opens a small cavity, attempts these customers,
and refills displaced boxes, preserving all retained geometry. Existing route
evaluation and SA acceptance apply. Donors are frozen for the entire cooperative
round. This first version does not transplant geometric blocks or whole loads.

The default cooperation probability is 1, with a 25% target share of combined
local/cooperative operation time. A selected attempt waits for at least 1 ms of
accumulated allowance and receives at most a 20 ms insertion slice. Common archive
and reporting overhead are additional. Route evaluation and native operations
may overrun a cooperative slice. `diagnostics()` reports selected opportunities,
budget skips, missing-donor disagreements, executed/accepted transitions, gains,
and elapsed operator time, so nominal probability is not mistaken for actual
participation. Use probability 0 for the independent-population control.

Cooperative `repair_diagnostics` also reports raw proposal losses, loss relative
to the acceptance temperature, expected downhill acceptance probability, refill
deadline hits, inserted boxes, and missing victims. `deadline_reached` means the
clock was at or beyond the insertion deadline immediately after refill; it does
not prove that a longer repair would find a better packing.

The experimental API flag `repair_timeout_fallback=True` restores the exact
previous state when refill reaches its deadline and the raw proposal loses
fitness. It preserves improving partial repairs and leaves completed downhill
proposals subject to normal SA acceptance. Rollbacks count as attempts and as
`fallbacks`, but never as accepted transitions or no-ops. It is disabled by
default pending evaluation. The benchmark mode `population_p1_fallback` enables
it at probability one; `population_p1` is the instrumented unchanged-policy control.

Two further opt-in controls support a temperature/slice ablation:
`cooperation_temperature='loss'` collects the first 128 negative raw cooperative
proposal losses across members and freezes `T0=median(loss)/(-log(0.2))`.
Subsequent cooperative proposals use `max(1,T0*(1-progress))`; before calibration
they use the existing fitness-scaled temperature. Sampling consumes the normal
search budget, includes timed-out proposals, and affects only subsequent
proposals. Local-search temperatures are unchanged. The 20% target refers to
the sampled median loss at progress zero, not overall or constant acceptance.
`cooperation_min_slice=.02` accumulates 20 ms of cooperation credit before an
attempt, retaining the 20 ms maximum slice and the 25% total-time target.
Defaults remain `'fitness'` and `.001`. Benchmark modes are
`population_p1_calibrated`, `population_p1_long`, and
`population_p1_long_calibrated`; none enables rollback.
The benchmark accepts `--population-size N` (default 4, minimum 2). Its time
limit remains a total budget shared by all members, not a per-member allowance.

Members execute sequentially in rotating order. A member's three-second
stagnation threshold uses its own charged search time. Its ordinary local-repair
accounting persists between rounds and calls. Cooling uses overall elapsed time,
with the first `advance` budget defining the horizon; resuming does not reheat the
population. Initialization and shared work count toward the overall deadline.
The process-guarded benchmark also includes imports and process startup.

```python
from population_persistent import PopulationPersistentSearch, population_persistent_search

solution = population_persistent_search(instance, time_limit=300, seed=42,
    population_size=4, cotrans_probability=1, cooperation_share=.25)

session = PopulationPersistentSearch(instance, seed=42, capture_population=True)
solution = session.advance(30)
print(session.diagnostics())
solution = session.advance(30)  # preserves member state and clocks
```

```sh
.venv/bin/python benchmark_integrated.py --seconds 30 --seeds 3 4 5 \
    --instances instances/BL40.json \
    --methods persistent population_p0 population_p01 population_p1 \
    --output experiments/population_persistent_new
```

The [design proposal](PERSISTENT_POPULATION_PROPOSAL.md) describes the later block
and load operators and the broader evaluation plan. The initial implementation
is a pilot, not an assumed improvement over the stronger single-member solver.

## MLX vectorized local repair

Set **Repair backend (native/mlx)** to `mlx` in the Persistent Search GUI, or
pass `repair_backend='mlx'` to `PersistentSearch` / `persistent_search`.
The default remains `native`, the original CPU search. MLX is imported only
when explicitly selected, and requires an accessible Metal GPU.

The MLX path batches pending replacement customers, their legal orientations,
face-corner positions, and retained-box collision tests. It selects the first
insertable customer in the original queue, commits that insertion, and batches
the remaining queue against the new geometry. Thus a batch can skip several
infeasible replacements in one GPU evaluation. GPU arrays use padded shape
buckets and compiled kernels, with bounded broadcast sizes. The CPU still uses
exact volume and lexicographic placement ranking; it does not rank rounded
float32 volumes. Geometry tests use exact int32 comparisons for supported
integer coordinates. Fractional or excessively large geometry falls back to
the original CPU insertion path.

This accelerates local repair, not the whole search. Ordinary greedy decoding,
bounded knapsack search, route improvement, archive handling, and constructors
retain their existing CPU/native implementation. Small loads may be slower on
MLX because launch, conversion, and synchronization costs exceed collision work.
Local repair still uses its existing 80 ms cooperative deadline and 25% target
time share. Time-based scheduling means equally seeded CPU and GPU searches can
follow different trajectories even though untimed insertion choices agree.

```python
session = PersistentSearch(instance, seed=42, repair_backend='mlx')
solution = session.advance(300)
print(session.mlx_insertion.stats)  # GPU calls, batches, tests, time, fallbacks
```

Run a matched comparison (fresh output directory required):

```sh
.venv/bin/python benchmark_integrated.py --seconds 300 --seeds 42 \
    --methods persistent persistent_mlx --output experiments/persistent_mlx_new
.venv/bin/python -m unittest test_mlx_persistent test_persistent_search \
    test_integrated_search test_gui_progress
```

`benchmark_persistent_insertion.py --output timings.json` additionally compares
identical insertion and ordered-refill workloads, checks exact parity, and
reports warm median times including host conversion and GPU synchronization.
The search benchmark includes startup and MLX initialization in each 300-second
budget. MLX tests and benchmarks must run in a session that can access Metal;
some sandboxed macOS sessions cannot access it.

The [first 300-second MLX pilot](experiments/persistent_mlx_300s_20260925/RESULTS.md)
compares fresh native/MLX runs on the fleet and journal packing instance. The
packing run performs more local repairs, but final quality is mixed, so native
remains the default. The accompanying
[inter-truck diagnostic](experiments/persistent_mlx_300s_20260925/intertruck_full/RESULTS.md)
tests placement checks and child-point pruning on real branch-and-bound nodes.
Small node batches are slower on MLX; that prototype is not enabled in the search.

```python
from instance_io import load_instance
from persistent_search import PersistentSearch, persistent_search

instance = load_instance('instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json')
solution = persistent_search(instance, time_limit=300, seed=42)

session = PersistentSearch(instance, seed=42, warm_start=solution)
solution = session.advance(300)
solution = session.advance(300)
```

For controlled runs with the process-enforced deadline:

```sh
.venv/bin/python benchmark_integrated.py --seconds 300 --seeds 42 \
    --methods persistent --output experiments/persistent_new_run
```

`--methods persistent_no_repair` disables local geometric repair while retaining
elite replacement and the new restart policy, for an ablation. It is not exposed
as a separate GUI solver. Python and GUI deadlines remain cooperative at operation
boundaries; the benchmark enforces the budget with a separate process.

## GUI population and annealing controls

Select **Cooperative Persistent Search** to set **Population** (at least 2),
cooperation probability and time share. **Persistent Search** remains the
single-member solver.

Both entries expose **Cooling duration (s)**: leave it blank to cool over the
run's search budget, or enter a longer duration for slower linear cooling.
The temperature has a floor of 1. An explicit duration uses cumulative elapsed
search time when a Python session is resumed. Population sessions also retain
their automatically chosen duration across resumes; single-member sessions
with a blank duration retain their original per-advance schedule.

The population solver additionally exposes **Cooperative temperature**:
`fitness` retains the original scale; `loss` calibrates from the first 128
negative repair losses, targeting 20% acceptance of the median loss at the
initial calibrated temperature. Local moves keep the fitness-scaled schedule.
**Min. repair slice (s)** ranges from 0.001 to 0.02.

To reproduce the recent experimental settings, choose `loss`, a minimum repair
slice of `0.02`, cooperation probability `1`, and time share `0.25`. Set population
and runtime as desired (for example 20 and 4500 s); leave cooling duration blank
to match the run's budget. Existing defaults are unchanged.

Both Persistent Search entries show the live temperature and enable the manual
temperature slider while running. Moving it rescales the automatic temperature;
cooling continues at the selected scale. In a population, the displayed value is
the most recently evaluated move temperature (local or cooperative); the manual
scale applies to all members and both move types, preserving their relative
temperature scales. Zero disables downhill acceptance. Search reports an initial
packing and periodic snapshots about once per second, even without improvement;
the GUI redraws these using elapsed time instead of exact step-count multiples.

## First 300-second comparison

[The seed-42 comparison](experiments/persistent_300s/RESULTS.md) reached 13,908 on
E-n51-29 versus 13,807 for the control, and 560,767 on the journal ep3-60-U-R-90
versus 555,217. Both methods received 300 seconds per instance. These are one-seed
diagnostics; the report includes validation, operator timings, and saved solutions.
