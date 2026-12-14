# Exactness of the decomposed-oracle revision

This experiment changes only `packing_cp_oracle.py` and the decomposed solver's
`exact.py`. Bound generation, the native C++ extension, rational LP certificate
verification, the integrated solver and the classical oracle are unchanged.
The frozen baseline is the previously installed version from
`search_optimization/decomposed_v2/snapshots/after`, not that experiment's older
baseline. There is no Git metadata in the application checkout; `protocol.json`
records SHA-256 source identities.

## Container contraction and normal coordinates

Fix a feasible packing and its orientations. For each pair choose one valid
axis/direction of separation. On each axis the chosen precedence edges form a
DAG, since positions strictly increase along an edge. Assign each coordinate
the longest-path length into that item. All chosen separations remain true;
coordinates never increase, so all items still fit. A coordinate is the sum of
extents of distinct predecessor items. An item's far endpoint additionally
includes its own extent, hence is a grouped subset sum of item extents at most
the original container capacity.

The contracted capacity is the largest such grouped subset sum no greater than
the original capacity. The implementation includes all permissible orientations
and at most one extent per item. Thus every compacted endpoint is at most the
contracted capacity. Contraction preserves existence; it does not assert that
every original placement fits the smaller container. Capacities above 20,000
retain the original interval to bound preprocessing work. Arithmetic is Python
integer bitset arithmetic, with no numerical tolerance.

## Rotation and reflection symmetry

For identical physical shapes, assign labels in nondecreasing orientation index
and, within an equal orientation, nondecreasing x-coordinate. They have identical
orientation sets and coordinate domains. Their profits do not matter in a
mandatory-selection feasibility oracle. A reverse x-separation can be removed
for fixed-orientation identical copies, where it contradicts that order.

Select one physical type as an anchor group. In any feasible packing, reflect
independently along each container axis so an arbitrary member of this group
satisfies `2*p[k] + d[k] <= C[k]`. Compact again by longest paths; coordinates
only decrease, so these inequalities remain true and normal-coordinate domains
are restored. Finally relabel interchangeable copies into orientation/x order.
At least one member of the group still obeys all three half-container
inequalities. The model therefore uses an **existential anchor over the group**,
not a fixed label that could conflict with orientation ordering. All original
3D separation constraints remain present.

## Master dominance, caching and cores

Physical types are ordered dimension tuples for fixed orientation and sorted
dimension tuples when rotations are allowed. Within a type, rank copies by
decreasing profit and then ID. Any feasible selection can be replaced by a
prefix of the same size, with unchanged geometry and no smaller profit. Thus
`x[j] <= x[i]` for consecutive ranked copies preserves an optimal solution.
The selected copies can permute their orientations; a nondecreasing orientation
rank is likewise valid. Native and legacy builders enumerate a physical type's
orientations in the same dimension order for each of its copies. All bound
rows are necessary geometric conditions, so a canonical actual packing still
satisfies them.

A validated known packing can serve a new selection if it contains enough
copies of every requested physical type. Discard excess boxes, relabel the
remaining placements, and validate the result with exact integer geometry and
the new profits. Only actual validated layouts enter this cache. UNKNOWN is not
cached as either feasibility or infeasibility.

For a proved infeasible core, replace its labels by the most profitable prefix
of the same size within each type. The multiset of physical boxes is unchanged,
so the replacement is still infeasible. A canonical master selection contains
these prefixes. The resulting cut excludes that physical count pattern and its
supersets, including equivalent label choices. The raw oracle core is retained
in the result for auditing.

## Proof and timeout semantics

UNKNOWN yields no geometric no-good and no upper-bound reduction. Partial
packings may raise the lower bound only after independent validation. An oracle
FEASIBLE result requires a complete validated packing of the selected IDs.
Infeasibility comes from exact volume/fit checks or an integer CP-SAT proof.
Optimality requires equality of a valid incumbent and the certified global upper
bound, or master infeasibility above the incumbent. Finite tests are supporting
evidence; the preservation arguments above justify the new reductions.

## Checks

The existing 23 regression methods include 126 independent exhaustive geometric
cases. Four new methods add 80 exhaustive reflection/contraction cases, 20
unequal-profit/rotated-type optimality comparisons with independent grid search,
shape-count cache checks, and grouped-subset-sum edge cases. The benchmark
preflight checks 32 model/version/rotation combinations against independently
enumerated optima. Every timed search result is checked by two packing validators;
its root LP certificate is replayed with exact `Fraction` arithmetic after timing.

## Tested extensions not enabled

Sources and logs under `probes/` retain rotation-only symmetry, DFF slice
cumulatives, grouped selection-specific bound rows, and sampled exact 2D slices.
They did not resolve the four captured hard selections within their probe limits.
The larger formulations are not in the installed candidate. Native packing-class
search and subset LP certificates also failed to resolve those selections;
53 short subset probes found no infeasible core. These are exploratory runs with
varying limits, not the paired end-to-end benchmark, and support no speedup claim.
