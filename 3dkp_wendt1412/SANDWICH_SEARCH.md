# Sandwich search

Select **Sandwich Search** in the GUI. The default budget is 300 seconds. This
experimental solver maximizes packed customer revenue minus travel cost. It
partitions *candidate pools* among trucks; each truck may omit customers.

For each pool S and truck specification, the session caches L <= F(S) <= U:

- L is the best feasible net profit, with the selected boxes, coordinates,
  orientations and matching depot tour. Empty service supplies L = 0.
- U is an upper bound from a relaxation. It has no promised feasible packing.
- The entry retains its witness, refinement/relaxation stages, visits, time and
  version. Promising entries also retain a live Cooperative Persistent Search
  population. Its identity is independent of priority or tour order.

The instance is copied on session creation. Equal truck dimensions share cache
entries because the current model uses common weight capacity and route costs.
Different dimensions have different entries. Changing the instance requires a new
session. Truck-specific costs or constraints would require extending the key.

## Evaluation and refinement

For multiple trucks, a new entry filters individually impossible items and takes
the minimum of total positive revenue and fractional volume/weight knapsack bounds.
Its first visit runs one density-ordered constructor and builds/polishes the tour.
Relocations and swaps also seed the new entries with retained coordinates from the
previous allocations. Departing customers are removed, and tours are rebuilt.
The best inherited or constructed witness is kept.

Revisits cheaply vary packing order/orientation and tighten the relaxed bound.
Deep refinement is scheduled separately: only current allocations with at least
three visits and an open bound gap are eligible. The scheduler favors large gaps
relative to accumulated inner effort and resumes a `PopulationPersistentSearch`
engine scoped to that truck and its entire allocated customer pool. Constructors, repairs and restarts can only
see this pool. The existing engine supplies geometry-preserving cavity repair,
SA acceptance of temporary deterioration, diverse members, peer-guided insertion,
and stagnation restarts. Current member states, coordinates, random generators,
cooperation credit and cooling age survive pauses. The engine's feasible objective
governs inner acceptance; only the best feasible witness can raise the allocation's
lower bound. A separate resumable `AllocationSearch` frontier now also tightens
upper bounds and can prove an allocation's optimum. See
[the allocation-search design](ALLOCATION_SEARCH.md) for its bounds and complete
geometry/tour search. The master still uses midpoints for allocation changes.

Defaults are four members, at most 0.1 seconds per refinement slice, cooperation
probability 1 and cooperation share 0.25. The master reserves `inner_time_share=0.25`
of active elapsed time for deep allocation work, including setup and publication.
`bound_share=0.5` targets half of that effort for frontier search and half for the
cooperative feasible engine; whole slices alternate according to actual cumulative
effort. Set `bound_share=0` to disable frontier search, or 1 for frontier-only deep
refinement. The GUI exposes both shares. Credit is
earned by master work; overruns create debt that survives resume. Credit below
5 ms is accumulated before starting another inner call. Set the share to zero
for cheap-only multi-truck refinement. This cap does not apply to the single-truck path. Multi-truck inner cooling defaults to 30 seconds of
active inner search time, not time spent waiting in the cache. Configure
`inner_cooling_horizon` explicitly for a different horizon. Deadlines are
cooperative: one indivisible constructor/repair operation can still overrun a
slice. Constructive knapsack initialization and restarts now pass their deadline
to packing branch-and-bound. Completed initialization results and progress are
retained even when a slice expires, and timed-out decoder results are not cached
as final answers. Greedy kernels and solution validation are still indivisible.

For **one truck**, no partition decisions are needed: the original cooperative
engine receives the whole remaining time budget, original instance and original
seed. There is no greedy pre-seed injected by the wrapper. Its default cooling
horizon is fixed by the first non-cancelled advance() budget and persists on
resume; set an explicit horizon when dividing a planned run into slices. The
single-truck path leaves the initial valid upper bound unchanged, spending its
budget on feasible search. This avoids sacrificing packing quality to master
bookkeeping. Engine options match standalone Cooperative Persistent Search.

Multi-truck revisits also advance through 17 fractional surrogate relaxations. For positive
weight capacity W and volume V, each selected item consumes

    alpha * volume_i / V + (1-alpha) * weight_i / W

against capacity 1, with alpha = 0, 1/16, ..., 1. Every feasible packing satisfies
each such constraint. With no weight limit or zero capacity, the volume relaxation
is used; positive-weight items are already excluded for zero capacity.

When routing is enabled, deduct half the cheapest incoming plus outgoing edge
from each item's revenue before solving the relaxation. Minima range over the
eligible pool and depot. Any actual selected tour uses edges at least this costly
at its selected nodes. Omitting depot contributions gives a valid travel lower
bound, including for directed nonmetric costs and optional customers. Nonpositive
relaxed profits may then be omitted. This never subtracts a full-pool TSP bound
from a subset revenue bound. Costs in instances are already scaled; gamma is not
applied again. Enabled routing requires nonnegative finite costs.

L only increases and U only decreases, apart from a numerical guard within a
small floating-point tolerance. Floating-point upper bounds include a conservative
arithmetic allowance. These are mathematical relaxations evaluated numerically,
not formal exact-arithmetic certificates. After all 17 cheap relaxations, both feasible search and resumable frontier search
can continue for open entries. The frontier's remaining-node bounds can tighten
U further and eventually meet L for a fixed allocation.
Revisiting does not guarantee improvement or eventual exact solution.

## Master search

Relocations and swaps modify two pools. The master uses the sum of entry midpoints
(L+U)/2, accepting a change delta with probability min(1, exp(delta/T)). Temperature
cools geometrically with cumulative active search time and persists across
advance() calls. The default initial temperature is max(1, 1% of total positive
revenue), the floor is 0.01, and `master_cooling_horizon=30` seconds reaches that
floor. Set a longer horizon for slower cooling. An explicit `cooling` factor
selects legacy per-move cooling instead; its default is now `None`. All are
configurable in the GUI.

Each affected allocation receives one cheap refinement attempt. If the old/new interval
widths exceed T, one additional attempt goes to the widest relevant entry. Shared
entries that cancel in the comparison are excluded. Both scores are recomputed
after refinement, preventing stale-score comparisons.

The best validated feasible fleet is archived separately, including improvements
from rejected proposals. Returned solutions and GUI progress show this archive,
not optimistic midpoints. diagnostics() reports current-partition bounds. Those
bounds are **not global optimality bounds**, and Solution.objective_upper_bound
and relative_gap remain unset.

The default 10,000-entry LRU cache protects current entries. Evicted allocations
lose refinement history and are treated as new if revisited. The limit can be
exceeded temporarily during a proposal. Set cache_limit in the Python API to
change it.

A separate LRU limit, `active_inner_limit=16`, bounds live populations. Evicting a
population preserves its allocation bounds, best packing/tour and cooling age.
A later revisit creates a new population warm-started from that witness; its old
RNG/member trajectories and cooperation credit are lost. Whole-entry eviction
also removes any live population. Thus memory is bounded by both limits, rather
than allocating four persistent members to every cached pool.

## Python API

```python
from instance_io import load_instance
from sandwich_search import SandwichSearch, sandwich_search

instance = load_instance('instances/TRP/E-n51-29.json')
solution = sandwich_search(instance, time_limit=300, seed=42)

session = SandwichSearch(instance, seed=42, warm_start=solution,
                         inner_population_size=4, inner_cooling_horizon=300)
first = session.advance(30)
second = session.advance(30)
print(session.diagnostics())
```

advance() supports progress_callback, stop_callback and an optional max_steps to
bound master-loop work in tests. Time-sliced inner search makes fixed master-step
runs timing-dependent. The unbounded single-truck path delegates directly to its
cooperative engine; a supplied max_steps exercises the master test path instead. Calls use cooperative deadlines checked between constructor,
routing and relaxation operations. An individual operation or callback may overrun
the budget. The existing benchmark provides a separate-process hard cutoff:

```sh
.venv/bin/python benchmark_integrated.py --seconds 300 --seeds 42 43 44 \
  --methods sandwich integrated --output experiments/sandwich_comparison
```

## Validation

Run `.venv/bin/python -m unittest test_sandwich_search test_integrated_search test_gui_progress test_population_persistent test_persistent_search`.
Tests compare allocation bounds against independently enumerated optional subsets
and all tour orders on small directed nonmetric instances, including negative
revenues and zero-weight items. They also cover monotonicity, cache identity and
eviction, heterogeneous trucks, warm starts, cancellation, resume behavior,
pool isolation through inner constructors/restarts, live-session and cooling-clock
persistence, population eviction, inherited coordinates, original single-truck
seed/options/budget forwarding, GUI arguments and independent feasible validation. These checks establish correctness on the covered cases;
performance needs longer multi-seed comparisons.

## Matching standalone Cooperative Persistent Search

```sh
.venv/bin/python benchmark_integrated.py --seconds 300 --seeds 42 \
  --population-size 4 --methods sandwich population_p1 \
  --instances instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json \
  --output experiments/sandwich_persistent_300s_seed42
```

The benchmark applies `--population-size` to the Sandwich inner engine as well
as standalone cooperative search. Runs are sequential with independent equal
budgets; no prior best-known solution is loaded. The wrapper introduces minor
bookkeeping overhead, and wall-clock repair deadlines mean equal seeds need not
yield identical trajectories or final objectives.

The [300-second persistent-refinement comparison](experiments/sandwich_persistent_300s_seed42/RESULTS.md)
scored 558,016 on the single-truck instance versus 559,157 for standalone
cooperative search (seed 42, population four). The previous Sandwich version
scored 523,052. The [fleet follow-up](experiments/sandwich_persistent_fleet_300s_seed42/RESULTS.md)
scored 13,247 versus the previous 13,407, so allocation-refinement scheduling
still needs tuning. These are one-seed comparisons, not evidence of superiority.

The [five-seed fleet investigation](experiments/sandwich_fleet_multiseed_300s_43_47/RESULTS.md)
used seeds 43–47 with paired 300-second budgets. Persistent refinement lost all
five pairs: mean 13,120.2 versus 13,446.0 for the original Sandwich version
(about -2.42%). These are concurrent shared-machine pairs on one instance.
Diagnostics show roughly 99% of runtime spent inside inner refinement, very few
master moves, and a materially different cooling schedule under the unchanged
per-move cooling factor. A synthetic-clock probe also confirms that constructors
which overrun a short slice can be discarded and repeated without advancing
population initialization. The investigation left solver behavior unchanged.
The subsequent fix adds constructor deadline/progress handling, a 25% inner-time
budget, current-allocation promotion, time-based master cooling, and constant-time
LRU eviction (apart from skipping protected current entries). See the
[fixed five-seed comparison](experiments/sandwich_fixed_multiseed_300s_43_47/RESULTS.md)
for validation of the revised defaults.

The fixed version's five paired 300-second runs averaged **13,546.0**, versus
**13,475.4** for the freshly rerun original baseline: four wins and one loss,
mean paired improvement 0.53%. Persistent refinement used about 25% of elapsed
time, and the master completed 594,280–725,453 moves per run. All ten saved
solutions validated and 61 targeted tests passed. This is a regression check on
one instance with reused seeds, not evidence of general superiority (two-sided
sign-test p=0.375). The standalone single-truck 300-second benchmark was not rerun.

## Two-sided allocation refinement

The newer implementation adds resumable selection, complete packing feasibility,
and tour frontiers alongside cooperative feasible search. Upper-bound progress is
reported separately as `bound_upper_improvements`; `bound_frontier_improvements`
counts published decreases that also involved a decrease of the frontier bound
during that slice, rather than only a stronger root relaxation.
`bound_completions` counts completed bound-search sessions, not unique allocations.
See [the algorithm and arithmetic details](ALLOCATION_SEARCH.md) and the
[five-seed 60-second integration check](experiments/sandwich_two_sided_60s_48_52/RESULTS.md).
The earlier 300-second results above describe the preceding implementation.

`bound_focus='decision'` is available as an experimental alternative to the default
`'current'` focus. It directs earned bound-search time to uncertain old/new allocation
comparisons before acceptance, retaining the same sampled SA threshold. The
[decision-refinement experiment](experiments/sandwich_decision_ablation/RESULTS.md)
compares both focus and budget allocation, then confirms the selected candidate on
separate seeds. See [the scheduling details](ALLOCATION_SEARCH.md).

The completed experiment screened four policies on seeds 53–57 at 60 seconds,
then confirmed the selected current-focused 20% bound share on seeds 58–62 at
300 seconds. Its screening advantage (+35.6 mean objective) did not reproduce:
confirmation averaged 13,478.4 versus 13,522.6 with no frontier search (−44.2,
−0.33%; one win and four losses). This is limited evidence from one five-truck
instance, not a general ranking. No defaults were changed. Decision-focused
refinement changed 146 committed SA decisions in screening, but nearly all its
frontier calls started new sessions. All 30 saved solutions and 79 targeted
regression tests passed; see the linked experiment report for diagnostics.

The follow-up [frontier reuse test](experiments/sandwich_reuse_300s_63_67/RESULTS.md)
used fresh seeds 63–67, three concurrent variants, and 300 seconds per run.
Ten-visit admission with resume priority increased frontier reuse from 7.6% to
84.8% of calls, but also reduced actual bound effort from 20.0% to 10.9% of
deep-search time. Mean feasible objective was 13,444.6, versus 13,413.4 for the
existing 20% policy and 13,441.2 without frontiers. The +3.4-point baseline
advantage is negligible and only two of five seeds improved. Defaults remain
unchanged; all 15 saved solutions validated and 85 targeted tests passed.

An experimental alternative now makes unserved customers explicit in truck 0
and requires complete real-truck loads. Its [design](TRUCK_ZERO_SEARCH.md) and
[five-seed comparison](experiments/truck_zero_300s_68_72/RESULTS.md) document
bounds, packing statuses, validation and limits. It is a separate class and
does not alter existing defaults.
