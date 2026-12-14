# Resumable allocation bounds

`allocation_search.AllocationSearch` solves the optional packing-and-tour problem
for a fixed customer pool and truck. It retains a feasible incumbent and a search
frontier across `advance(seconds)` calls. This is a complete search for the current
orthogonal-box, rotation, weight-capacity and optional-customer tour model; its
worst-case running time is exponential. A short slice need not improve either bound.

## Frontier and bounds

A node is a customer-selection decision, an unfinished packing-feasibility check,
or a partial tour. Every node has an upper bound on all solutions it represents.
The allocation upper bound is

    max(best feasible value, upper bounds of all unfinished nodes).

Depth-first traversal explores higher-bound siblings first. It preserves unvisited
siblings, rather than discarding them at a deadline. This limits frontier memory
without requiring an exponentially large best-first queue. Each expansion is an
indivisible step; cooperative deadlines and cancellation are checked between steps.
A packing step that has not established feasibility or infeasibility remains in
the frontier with its bound. Only a completed infeasibility proof removes it.

Selection nodes fix an included set Q and leave a set R undecided. For every node
in `{depot} ∪ Q ∪ R`, half its cheapest incoming plus cheapest outgoing arc supplies
a valid travel-cost charge. These minima include optional nodes, even when they
have negative revenue. Deduct the depot charge and charges for mandatory customers;
relax the remaining selection using fractional volume and weight knapsacks with
the remaining capacities. Their minimum is an upper bound. Preserve the zero-profit
empty-service alternative when Q is empty. Removing optional nodes can strengthen
these charges on descendants. Child bounds also inherit their parent's cap.

Once selection is fixed, geometry is checked completely:

1. Enumerate the distinct feasible orientations of each selected box.
2. Maintain directed separation constraints on each of the three axes.
3. Compute minimal coordinates by longest paths. A positive-length cycle or a box
   extending beyond the container proves that branch infeasible.
4. If boxes overlap, branch over all six ways to separate one overlapping pair.
   Every feasible completion must satisfy at least one of those disjunctions.
5. If nothing overlaps, retain that packing. One feasible packing suffices because
   travel costs depend on customers, not coordinates inside the truck.

This search covers continuous orthogonal packings: a feasible placement induces
separation constraints, and their compacted longest-path coordinates fit in no
larger container. Exhausting the old extreme-point heuristic would not establish
this property, so that heuristic is not used as an infeasibility certificate.

For a feasible selected set, a separate tour tree enumerates remaining visits.
A partial tour's fixed cost plus the maximum of minimum outgoing-edge sums and
minimum incoming-edge sums bounds its completion cost from below. Pruning respects
directed, nonmetric costs. The search does not discard negative-revenue customers:
they can still reduce travel cost on nonmetric instances.

## Arithmetic and witnesses

The bound solver uses integer or rational arithmetic for the supplied decimal
values (`Fraction(str(value))` for nonintegral floats). It does not round dimensions,
weights or costs to integers. Incoming heuristic witnesses are checked in this
model before being used for pruning; an unsuitable witness is ignored. Internally,
packing coordinates are rational. Exported placements use ordinary numeric values
for compatibility with repository solution files.

`upper` rounds outward when converting a rational bound to float. `lower` retains
the exact incumbent value; `complete` indicates an exhausted/pruned frontier.
The surrounding Sandwich cache still uses floating-point scores and its existing
numerically guarded cheap relaxations. An allocation result is not a global bound
on alternative partitions.

## Sandwich integration

New allocations still get cheap bounds and packing attempts. Current allocations
with at least three visits and an open gap may receive deeper search. The default
25% allocation-search budget is now divided between cooperative feasible search
and frontier search; `bound_share=0.5` targets half for each. The scheduler assigns
whole slices based on actual cumulative time, including setup and overruns.
`bound_share=0` disables frontier search; `bound_share=1` gives it all deep-search
effort. These options are exposed in the GUI.

Each active bound solver retains its incumbent, unfinished selection/packing/tour
nodes and their bounds. On its next slice, it imports the cache's latest feasible
witness, prunes, resumes, and publishes both a packing/tour and an upper bound.
Cheap surrogate tightening remains useful as an initial bound; its 17-stage limit
no longer prevents later tightening by the frontier solver.

`active_inner_limit` separately caps the number of live cooperative populations
and live bound solvers (16 of each by default). Evicting a live bound solver drops
its frontier but retains the allocation's best bounds and witness. Recreating it
starts a new frontier; cached bounds never loosen. Full allocation-cache eviction
retains the previous behavior of dropping that allocation's history.

The existing single-truck full-budget cooperative delegation is unchanged. The
new frontier scheduler applies to the multi-truck master; `AllocationSearch` itself
can also be used directly on any one-truck allocation.

## Validation

`test_allocation_search.py` compares every intermediate bound and final optimum
against independent integer-grid packing enumeration and all tour permutations.
Separate tests cover decimal dimensions, negative-profit customers on nonmetric
routes, cancellation, retained geometry continuations, warm witnesses, budget
sharing and cache eviction.

Two explicit upper-only examples are covered:

- Three 2×2×1 boxes in a 4×3×1 container: volume permits revenue 30, but complete
  geometry search proves 20. The incumbent remains 20 while the upper bound falls.
- A four-customer routing case with cheap disconnected subtours: the upper bound
  falls from 400 to 380 while the feasible incumbent remains 380.

See the [five-seed 60-second integration comparison](experiments/sandwich_two_sided_60s_48_52/RESULTS.md)
for measured allocation-bound progress and fleet objectives.

## Decision-focused scheduling experiment

`bound_focus='decision'` moves frontier refinement before the accept/reject step.
The default remains `'current'`. With decision focus, compute coefficients of
cached entries in `score(proposal) - score(current)`, cancelling identities even
when identical allocations swap between equivalent trucks. From those terms,
construct an interval for the unknown difference.

Each proposal samples one threshold `T * log(u)`. If the entire difference interval
is above the threshold, acceptance is already settled; if it is strictly below,
rejection is settled. Otherwise, and only when both the total effort budget and
bound-search share permit it, refine the largest uncancelled interval contribution.
Ties favor the proposed allocation. Fresh proposed allocations are eligible here;
feasible cooperative search still uses the current-allocation policy.

The same temperature and random draw are retained after refinement. The master
then compares the updated midpoint difference with that threshold. All configurations
now use one uniform draw per proposal, including uphill moves, so the experiment
does not compare different draw policies. This changes seeded trajectories relative
to earlier versions while retaining the usual SA acceptance rule.

Diagnostics count refinements on current/proposed entries, interval resolution,
committed decision changes, and changes obtained using only new upper bounds or
only new lower bounds while holding the other side fixed. Those two counterfactual
counts are not additive, and a changed decision does not by itself establish a
better final objective. Interrupted moves are counted separately.

See [the frozen screening and confirmation experiment](experiments/sandwich_decision_ablation/RESULTS.md).
It compares no frontier, current-allocation shares of 50% and 20%, and decision-focused
20%, all inside the same 25% deep-search time budget. Screening uses seeds 53–57;
confirmation uses distinct seeds 58–62. Parameter defaults are not changed by the
experiment automatically.

For current-focused refinement, `bound_min_visits` (default 3) controls admission
of new frontier sessions. `bound_resume_first=True` (default false) prioritizes
retained unfinished frontiers among current allocations, ahead of eligible new
sessions. Within either class, the existing gap divided by accumulated effort
priority remains unchanged. Retained sessions are not subject to the new-session
visit threshold. If no frontier qualifies, the original primal target receives
the slice; unused bound credit is not spent merely to meet a quota. These options
do not change decision-focused refinement or the single-truck path.

The fixed fresh-seed experiment in
[the reuse study](experiments/sandwich_reuse_300s_63_67/protocol.json) compares
no frontier, the existing current-focused 20% policy, and ten-visit admission
with resume priority. Three workers run together on each of five seeds for
300 seconds each; previous two-worker results are not controls for this study.
