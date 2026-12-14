# Explicit unserved truck and mandatory real-truck loads

`TruckZeroSearch` in `truck_zero_search.py` is an experimental alternative to
`SandwichSearch`. It does not change GUI or solver defaults. This pilot accepts
integral dimensions, revenues, weights, capacities and scaled travel costs;
inputs are checked rather than rounded.

The real-truck allocations are disjoint mandatory customer sets. Their
complement, exposed as `truck_zero`, is explicitly unserved and contributes no
revenue or travel cost. A real truck must pack all assigned customers. A partial
packing is not a lower-bound witness for that mandatory allocation.

Each allocation has FEASIBLE, INFEASIBLE or UNKNOWN packing status. Volume,
weight and individual fit can prove infeasibility immediately. Greedy full-load
witnesses and cached shape templates establish feasibility. Promising unresolved
proposals receive bounded CP-SAT packing attempts using the exact Benders oracle;
UNKNOWN never creates a cut and cannot enter the accepted master state. Proven
geometric infeasibility is cached by shape multiset and also excludes supersets
in identical containers. Up to 256 such patterns and 10,000 witness patterns are
retained independently of the allocation cache. Eviction loses information only.

For a real load S, revenue R(S) is fixed. The objective upper bound is revenue
minus a mandatory-tour lower bound including the depot. The initial bound is the
maximum of the minimum-incoming and minimum-outgoing sums. A retained feasible
packing plus a nearest-neighbor/2-opt tour gives a feasible profit lower bound.
Earned deep-search time can strengthen routing bounds using the existing integer
1-tree routine. Accepted states use midpoint scores. New proposals without a
packing witness have no finite feasible lower bound; they are never midpoint
scored for acceptance. Their optimistic upper bound may screen them out before
an expensive packing attempt.

Initialization uses the same parent random pools, a single greedy packing per
truck, and transfers omitted customers to zero. No BKS, reference routes or
preloaded packing patterns are used. Random one-customer relocate / 50% swap
moves include truck 0. Cooling still reaches 0.01 after 30 seconds. Feasible
proposal incumbents are retained independently of SA acceptance. This pilot
intentionally does not add geographic moves, multi-customer exchanges or reheat.

The common 25% deep-search wall-time credit pays for exact packing attempts and
route-bound refinement. Solver setup, publication and overruns are charged.
Packing attempts begin at 0.01 seconds and double on allocation revisits up to
the available credit / 0.1-second slice. UNKNOWN attempts are restarted, not
resumable CP-SAT states. Cheap heuristic attempts and cache lookups count as
master work. This supporting policy differs from optional-load primal refinement,
so benchmark results are a formulation pilot rather than a pure isolated ablation.

See [the frozen three-arm experiment](experiments/truck_zero_300s_68_72/protocol.json)
for the comparison on five fresh seeds at 300 seconds each. All three arms share
the same machine load; historical cohorts are not the controls.

## Pilot outcome

The [five-seed 300-second pilot](experiments/truck_zero_300s_68_72/RESULTS.md)
averaged 13,773.4, versus 13,489.4 for no frontier and 13,546.6 for the
existing reuse policy, with five wins against each. Two runs packed all 50
customers. The best objective was 13,886 with travel 614 (BKS: 13,952 / 548).
All 15 saved solutions validated and all 96 targeted tests passed. Defaults
remain unchanged. All 12,781 exact packing attempts returned UNKNOWN: this
experiment demonstrates the combined formulation/evaluation policy, not a
benefit from exact packing proofs or infeasibility cuts.

A separate [full-route / partial-packing variant](GHOST_TRUCK_SEARCH.md) permits
unpacked allocated customers as charged ghost visits and keeps a separate
validated delivery archive. It leaves this strict solver unchanged.
