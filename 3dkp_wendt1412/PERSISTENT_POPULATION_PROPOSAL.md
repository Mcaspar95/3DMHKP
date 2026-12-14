# Proposal: Cooperative Persistent Search

Status: first-stage implementation available in `population_persistent.py` and
the **Cooperative Persistent Search** GUI option. It includes independent member
state/clocks, frozen-peer cavity repair, time-share accounting, and diagnostics.
Geometric block and whole-load transplants, archive-based donor selection, and
ancestry tracking remain proposals. See [usage details](PERSISTENT_SEARCH.md) and
the [initial quality pilot](experiments/population_persistent_pilot/RESULTS.md).

The BL40 Anchor-Repair SA experiment supports testing frequent cooperation, but
does not establish the same benefit for Persistent Search. The latter already
uses constructive initialization, an elite archive, geometry-preserving repair,
and stagnation restarts. Its population extension should retain those strengths.

## Population and state

Introduce a separate `PopulationPersistentSearch` coordinator. Start with four
active members; benchmark eight as well. Each member retains its current
`SearchState` (pools, axes, actual packing, routes), personal best state, RNG,
local elite archive, proposal statistics, and stagnation/restart counters.
The coordinator retains a validated global best and a small diverse donor archive.

Use different constructive seeds and randomized priorities/assignments, followed
by short independent improvement, to initialize members. Deterministic constructor
results can be reused as immutable seeds; do not repeatedly pay for identical
constructor runs. Do not initialize every member from the same winning solution.
Initialization, cooperation, validation, and restart costs all count toward the
single overall budget.

For the first implementation, run members sequentially in rotating order. This
separates the algorithmic benefit of cooperation from extra CPU resources.
Parallel execution can be a later extension with explicit resource accounting.

## Search scheduling

A round gives each member one ordinary Persistent Search proposal, then offers
each member one cooperative proposal with probability `p`. Use `p=1` as the first
candidate, with `p=0` and `p=0.1` as controls. Freeze the donor states at the start
of the cooperative round so its outcomes do not depend on recipient order.

Extract a bounded proposal step from `advance`; do not implement this by calling
the existing `advance(0.05)` in a loop. Currently each call restarts the temperature
schedule, repair-time share accounting, and deadline reserve. A coordinator needs:

- One global deadline and a temperature schedule based on total budget progress.
- Persistent per-member local-repair accounting, retaining the current 25% target.
- Member stagnation measured in its own charged search time, not time spent on
  other members. Initially retain the three-second restart threshold in that clock.
- Separate records of improvement from local search, imported improvement, and
  global-best improvement. Another member's success must not reset this member.
- Explicit bounds on expensive cooperative proposals, with a starting target of
  at most 25% of aggregate search time spent on cooperation.

When the cooperation time allowance is exhausted, skip expensive proposals and
report the skip. Report effective participation and elapsed cost, not just nominal
`p`. Ensure expensive operators cannot starve other members. Native work can still
overrun a cooperative deadline; use the existing process guard for hard-budget
experiments and measure overshoot.

## Cooperative operators

### 1. Peer-guided cavity repair — implement first

Select a donor-served customer missing from the recipient, or a small donor group
whose assignment differs. Prefer useful disagreement over copying a common item.
Use the existing repair machinery to remove one to four nearby recipient boxes,
try up to six donor suggestions first, and then refill the removed boxes and other
rejected candidates. Preserve all retained positions and orientations.

Initially select donors uniformly from distinct peers, matching the successful
Anchor-Repair experiment. A later ablation can mix better-fitness donors with
complementary donors. A donor with lower total fitness may still supply a useful
group. In routing instances, rank suggestions by estimated net insertion profit;
acceptance uses the exact resulting fleet objective, not this ranking estimate.

This is a small change to `_repair`: donor information replaces the random incoming
queue, while the existing insertion, capacity, route evaluation, and refill code
does most of the work. It works for both one container and multiple vehicles.

### 2. Geometry-preserving block transplant

Select a compact donor group of approximately two to six boxes. Preserve their
relative positions and orientations, and search a bounded set of translations
at recipient face corners. Restrict initial transforms to translation; additional
rigid rotations require rotating every position, dimension, and bounding box.

Remove duplicate customer occurrences from other recipient vehicles. In the
target vehicle, tentatively remove the old occurrence of each imported customer
and a bounded set of boxes colliding with the proposed block. Reject the attempt
if the eviction bound is exceeded. Check boundaries and weight, insert the entire
block, then try to refill displaced customers. Recompute every affected route.
Commit or reject the completed candidate transactionally; never leave a partial
transplant in the member state.

This transfers an actual feasible geometric arrangement. Donor pool order alone
does not preserve a locally repaired packing when `_pack` decodes it again.

### 3. Whole-load transplant — multi-vehicle instances only

Import one donor vehicle's actual load into a compatible recipient vehicle,
replacing its load and removing those customers from other recipient vehicles.
Retain the displaced recipient customers as repair candidates. Repair the affected
vehicles, rebuild their routes, and evaluate total fleet profit, including losses
where imported customers were removed. Validate compatibility with the target
container and capacity; do not assume equal vehicle labels imply compatibility.

For a one-container instance this would largely clone the donor. Disable it there;
use cavity repair and block transplant instead. Whole-state copying belongs in
stagnation recovery, followed by perturbation, rather than routine cooperation.

## Acceptance and diversity

Use the recipient's normal SA acceptance rule on the fully evaluated feasible
candidate. Accept improvements, allow temperature-dependent deterioration, and
keep each personal best and the global best separately. This avoids changing
acceptance policy at the same time as introducing cooperation. Record acceptance,
neutral moves, immediate gain, and later gains following imported material.

Reject exact duplicates as donor/archive additions. The current partition-only
elite signature is insufficient for a geometry-aware donor archive: retain a few
distinct geometries or route arrangements for the same served-customer partition.
Use served sets and assignments as a cheap diversity filter, then actual geometry
and route differences. Account for interchangeable vehicle labels when practical.
Preserve quality and useful diversity; do not overwrite all members with the
global best after each improvement.

A stagnant member restarts from its own best, a distinct archived state with
perturbation, or a fresh constructor. Preserve some independent exploration.

## Implementation and experiment sequence

1. Refactor bounded local stepping and clocks, preserving the single-member
   control behavior. Add population coordination with cooperation disabled.
2. Add only peer-guided cavity repair. This isolates the benefit of population
   interaction from sophisticated new crossover operators.
3. Add block transplant as a separate ablation; then whole-load transplant for
   fleet instances. Tune operator shares only after measuring cost and usefulness.

At both 30 and 300 seconds compare: original Persistent Search; four independent
members; four members with cavity cooperation at `p=0.1` and `p=1`; then the block
and load additions. Compare eight members if four is promising. Every configuration
gets the same total end-to-end time and CPU resources, including initialization.

Use BL40 plus other single-container instances and at least one routed multi-truck
instance, with at least five matched seeds. Report best-ever fitness, current
population mean/best/gap, fitness over time, variation across seeds, population
diversity, and local/cooperative/restart time. Per operator report attempts,
effective executions, no-ops, accepted moves, improvements, and gain per second.
Log imported ancestry so immediate and subsequent gains can be distinguished,
without treating ancestry alone as proof of causal credit.

Regression checks must cover no duplicate customers, complete/non-duplicated pools,
valid packing and route totals, immutable donor snapshots, rejected-proposal
rollback, warm-start/resume behavior, clock fairness, and deadline handling.

Recommendation: implement the four-member coordinator plus peer-guided cavity
repair first, with a cooperative opportunity after every local round. Treat the
geometry and whole-load operators as explicit subsequent experiments.
