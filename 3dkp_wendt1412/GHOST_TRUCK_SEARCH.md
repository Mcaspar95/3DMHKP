# Full-route / partial-packing experimental search

`GhostTruckSearch` is a separate experimental subclass of `TruckZeroSearch`.
Real-truck pools A may contain unpacked customers. Every assigned customer is
included in the surrogate tour, but only packed customers earn revenue. The
complement of real-truck pools is truck 0, with zero revenue and cost.

The surrogate optimum is maximum packable revenue in A minus the minimum tour
cost through all of A. Its lower bound is witnessed packing revenue minus a
full-allocation tour cost. Its upper bound is a packing revenue relaxation minus
a full-allocation tour lower bound. These are not mandatory-full-load bounds and
are not bounds on the cleaned delivery solution associated with the pool.

The initial packing upper bound combines fractional volume and weight knapsacks;
cheap revisits also tighten mixed-resource relaxations. The route bound initially
uses full-node minimum incoming/outgoing sums, including the depot. Earned deep
work can strengthen that bound using the existing integer 1-tree routine. The
integer input restrictions of the truck-0 pilot remain in effect.

A subset packing always gives a finite surrogate witness, including the empty
packing. Overcapacity pools are allowed, but the packed subset must satisfy
geometry and weight. Full shape-pattern witnesses are reusable after checking
the selected customers' weight. Partial witnesses are inherited across moves.
There are no mandatory-packing proof calls or infeasibility cuts.

The same 25% deep wall-time credit is retained. When both gaps remain open, half
of cumulative deep effort goes to cooperative persistent packing-only search
and half to route bounds; if only one gap is open, it receives available credit.
The packing-only inner instance has zero travel costs and optimizes revenue.
Setup, publication and overruns count against the shared credit.

The delivery archive is separate. Every offered subset can improve its own
validated delivery witness, even if its revenue is lower than the best surrogate
packing revenue. Delivery routes are recomputed after removing ghosts; no metric
shortcut assumption is made. Reported BKS files contain only packed customers
and their delivery tours. Surrogate bounds and current ghost counts appear only
in diagnostics.

The original random pools, greedy feasible initialization, random relocate / 50%
swap including truck 0, and 30-second cooling schedule are unchanged. There is
no automatic ghost removal from the master state; normal moves can transfer them
to truck 0. Validated archived solutions always remove ghost visits.

See the [frozen paired experiment](experiments/ghost_truck_300s_73_77/protocol.json)
for five fresh seeds at 300 seconds each versus strict truck 0. This tests the
formulation and supporting effort policy together, not an isolated causal test
of landscape smoothness. No BKS warm start or reference patterns are supplied.
Defaults and GUI behavior remain unchanged.

## Pilot outcome

The [five-seed comparison](experiments/ghost_truck_300s_73_77/RESULTS.md)
averaged 13,735.2 in validated delivery profit versus 13,625.6 for fresh strict
truck-0 controls (+109.6, +0.81%; four wins in five). Full coverage occurred in
three runs versus one. Mean revenue improved by 160, while travel increased by
50.4. The best ghost result (13,779) was below the strict best (13,809). Current
states contained ghosts in 81.3% of five-second snapshots, with mean 1.70 ghosts.
All ten delivery solutions validated and all 105 targeted tests passed. Defaults
remain unchanged; the remaining mean BKS gap is predominantly routing cost.

## GUI usage

Select **Ghost Sandwich** in the GUI algorithm selector. A blank runtime uses
300 seconds; the route cache defaults to 10,000 customer sets. The settings
expose packing refinement, master cooling and cache capacity. Packing and route
bound refinement retain the tested effort policy. Stop requests and progress
updates use the standard GUI worker; displayed and saved solutions are feasible
delivery incumbents with ghost visits removed. Restart an already running GUI
to load this option.

## Route memoization

The ghost solver now retains an instance-local LRU of deterministic tours and
costs, keyed by the sorted customer set. Full-allocation scoring and delivery
cleanup share this cache, whose default limit is 10,000 entries. A zero limit
disables storage. Route results are not shared across instances; packing shape,
truck identity and coordinates do not change the routing problem for a fixed
customer set. Current allocation records also retain their immutable full-tour
cost to avoid repeated summation.

Repeated subset offers still update packing-pattern geometry and delivery
archives; only the duplicate route evaluation is omitted. Nonmetric cleanup
continues to evaluate the precise served subset, not shortcut an unrelated tour.
The [cache experiment](experiments/ghost_route_cache_300s_78_82/protocol.json)
compares a frozen pre-cache solver against the optimized implementation. Fixed-
step tests preserve current states, RNG states and validated delivery incumbents;
wall-time search can diverge because it now performs more work before cooling
and budget deadlines.

The [completed five-seed cache comparison](experiments/ghost_route_cache_300s_78_82/RESULTS.md)
increased mean master moves from 1,089,223 to 1,229,788 (+12.9%) at 300 seconds.
Mean delivery objective changed from 13,744.8 to 13,748.0 (+3.2), with four wins
and one loss; all-50 coverage fell from three runs to two. This is a throughput
improvement, without convincing evidence of improved solution quality. Route
cache hit rate was 56.6%. Three fixed-work checks preserved all compared search
and RNG states and averaged 4.1% higher throughput. All 111 regression tests and
all ten saved-solution validations passed. The optimization does not recover the
earlier threefold throughput gap versus strict truck 0; packing attempts and the
different set of admissible allocations remain relevant costs.
