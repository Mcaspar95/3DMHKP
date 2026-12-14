# Improving the integrated search at 300 seconds

The first step is an unchanged-algorithm, seed-42 diagnostic on both instances.
Only the budget defaults change to 300 seconds. The cooling schedule spans the
requested budget, so these runs do not extend the exact 30-second trajectories.
The earlier constructor runs remain 30-second historical references.

## What the existing evidence says

The final 30-second fleet runs made 21–33 best-incumbent improvements through
shape-preserving swaps per run. Priority and axis moves contributed little direct
best-incumbent improvement. These counts do not measure CPU efficiency or indirect
benefits; the next instrumentation should do both.

For the journal single-truck instance, 46,797 ruin proposals produced only five
accepted proposals across three seeds, of which two improved the incumbent.
Most improvements came from priority changes. The final improvements arrived at
about 15.9, 7.9, and 21.1 seconds. This suggests a repair/escape limitation, not
simply too few proposals. It is a hypothesis, not a statistical conclusion.

The code also imposes two restrictions on longer runs:

- Fleet search switches to a fresh constructor roughly every second, regardless
  of whether the current search is progressing. A longer budget mainly adds more
  short excursions unless this policy changes.
- The elite pool rejects a state with an already represented customer partition,
  even if its route cost is better. The best-ever solution is still safe, but that
  improved state is not necessarily available for later elite restarts.

## Recommended implementation order

1. **Improve persistence and measure cost.** Replace an elite entry when the same
   partition has a better objective; retain a bounded selection of genuinely
   different geometries where useful. Restart after measured stagnation rather
   than every second. Track proposal/decoder time, no-ops, cache hits, acceptance,
   improvement magnitude, and source of improvements. Retain the validated
   best-ever solution throughout. Keep the existing behavior as a control.

2. **Add local repair that preserves packing geometry.** Current ordinary moves
   reconstruct the whole affected vehicle from an empty bin. For a spatially
   related group, remove a few low-contribution boxes, retain the other placements,
   and test rejected boxes in the exposed space with alternative orientations.
   Compact/refill only where needed. Use VLSI's existing fill/compaction machinery
   as an adapter, with strict time limits and independent validation. Include
   one-for-many and many-for-one exchanges; permit a larger reconstruction only
   when local repair stalls. This is the highest-value new neighborhood to test
   for the single-truck instance.

3. **Strengthen fleet neighborhoods around successful packing.** Keep the
   shape-preserving swaps, and investigate short relocation/ejection chains
   between two vehicles. Preserve the other loads and value changes by actual
   revenue minus travel. Separately track the value of serving another customer
   and of reducing route cost. Prioritize promising rejected customers using
   insertion cost and packing opportunity rather than revenue alone.

4. **Allocate effort by observed gain per second.** Compare repair depths and
   operators using both improvement size and measured cost, with a nonzero
   exploration floor. Increase repair effort and ruin size only when progress
   stalls. Cache a timed-out subproblem's feasible incumbent and effort level so
   it can be improved later; never treat a timeout as proven infeasibility.
   Do not eliminate moves solely because they have few direct incumbent wins.

5. **Add bounded exact repair selectively.** Spend short, capped slices on small
   promising item groups, fixing unaffected placements and vehicles. This needs
   a restricted selection/packing model: the current `packing_oracle` only checks
   feasibility for a prescribed full load and does not itself optimize which
   boxes to retain or fix obstacles. Use heuristic incumbents as hints and retain
   FEASIBLE / INFEASIBLE / UNKNOWN semantics. Full Benders remains useful for
   bounds, but should not consume the entire improvement budget by default.

Whole-load recombination and GPU islands are later candidates, after the above
changes demonstrate a benefit. More engines alone do not address the current
loss of useful geometry or overly frequent restarts.

## How to decide whether a change is better

Compare, at equal total end-to-end budget:

- One continuous 300-second run of the current implementation.
- Ten independent 30-second runs, charging all startup costs to 300 seconds.
- A 300-second persistent elite search with stagnation-triggered restarts.
- The same search with local geometric repair, then optional bounded exact repair.

Use matched seeds, the same source instances, and validated feasible objectives.
Record best-so-far values at 30, 60, 120, and 300 seconds, time to beat the previous
best, and runtime spent in each operator. A single long run is diagnostic; use
at least the existing three seeds before promoting a new default algorithm.
For any claim of beating constructors at 300 seconds, rerun the constructor
baseline for 300 seconds too. Preserve the raw traces and source hashes.

The journal volume relaxation gives an integer upper bound of 604,879. The saved
fleet BKS of 13,952 is a feasible comparison point, not an upper bound. Neither is
used as a seed in the diagnostic runs.

## Implemented first stage

The experimental `PersistentSearch` class and **Persistent Search** GUI entry now
implement elite replacement, a three-second stagnation trigger, and bounded
geometry-preserving local repair. They also record operator time, incumbent gain,
and unchanged-result counts. The original Integrated Search remains the control.
See [implementation notes](PERSISTENT_SEARCH.md).

In the first paired 300-second fleet run (seed 42), the control reached 13,807 and
the persistent variant reached 13,908. Both served all 50 customers; travel cost
fell from 693 to 592. The existing BKS is still better at 13,952 and was not used
as a seed. This is a one-seed diagnostic, not a general superiority claim.

The persistent fleet run attributed 524 points of direct incumbent gain to shape
swaps in 2.26 seconds of operator time, compared with 7 points from ruin in 125.05
seconds. Local repair contributed 78 points in 2.93 seconds. These measurements
make cost-aware scheduling the next experiment: cap expensive ruin effort while
preserving exploration and measuring its indirect benefits. Do not infer that
all of ruin's runtime was useless from direct gain counts alone.

The completed journal comparison reached 560,767 with Persistent Search versus
555,217 with the control. Local repair contributed 18 direct incumbent
improvements worth 14,071 points in about 75 seconds. The full paired one-seed
results and saved solutions are in the [300-second report](experiments/persistent_300s/RESULTS.md).
