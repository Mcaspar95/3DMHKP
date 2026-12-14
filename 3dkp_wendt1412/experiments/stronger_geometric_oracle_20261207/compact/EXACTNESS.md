# Exact geometric oracle: formulation and validation

The native bound engine and decomposed master are unchanged. The new fallback
has two representations of the same selected-box packing feasibility problem.
Both use integer dimensions and coordinates. CP-SAT is the trusted integer solver,
as in the baseline; this experiment does not export an independently checkable
UNSAT proof trace.

## Complete coordinate domains

The construction follows the [meet-in-the-middle principle of Côté and Iori](https://www.cirrelt.ca/documentstravail/cirrelt-2016-28.pdf).
For each axis choose a common threshold. Boxes starting before it are compacted
toward zero; the others are compacted toward the opposite container wall.
Within each part, longest precedence paths give subset sums of other box lengths;
separations between the parts are preserved as they move apart. Thus the union
of left subset sums below the threshold and mirrored right subset sums at or
above it preserves a representative of every feasible packing. Apply this
axis by axis. Our rotation extension includes every permitted extent, at most
one per other physical item, so it contains the patterns for any fixed orientation
assignment. Thresholds minimize the summed one-dimensional domain sizes.

Existing exact grouped-subset-sum container contraction is retained. The new
coordinate fallback **replaces**, rather than intersects, the old normal-coordinate
domains. It does not impose the old reflection anchor, whose compatibility with
arbitrarily optimized thresholds is not assumed. Each orientation has its own
allowed coordinate sets, enforced conditionally by its orientation literal.
All original pairwise 3D separations and area cumulative constraints remain.

## Type-aggregated placements

For each physical type enumerate all combinations of its permitted orientation
and the three complete coordinate domains. One Boolean variable represents one
placement. Exactly the selected number of copies of each type must be chosen.
Profits are irrelevant inside this mandatory-selection oracle. Rotated dimension
permutations belong to one physical type only when rotations are permitted.

A geometric point can be occupied by at most one chosen placement. Coverage is
computed with integer half-open intervals: `lo <= point < hi`. This allows touching
faces and excludes positive-volume overlap. For any overlapping pair, the
componentwise maximum of their two starting points lies in both boxes. Therefore
occupancy constraints over the Cartesian product of all candidate start coordinates
are sufficient to enforce all pairwise nonoverlap constraints.

The default placement guard is 30,000 variables. Exceeding it returns UNKNOWN;
it never truncates the domain and declares infeasibility. If the full start-point
grid has at most 50,000 points it is enforced before solving. Otherwise a valid
sample is seeded and overlapping candidate solutions generate additional occupancy
constraints. Any infeasibility of this relaxation proves the full problem infeasible.
A feasible relaxation assignment is accepted only after checking every overlap
and independently validating the reconstructed labeled packing. A time limit
while constraints remain missing returns UNKNOWN.

The complete grid enables strong clique/LP propagation (`linearization_level=2`)
in CP-SAT. All modeled coefficients remain integer. Numerical LP propagation is
part of CP-SAT's solver contract; it is not represented as a new GMP certificate.
The original bound-stack certificates are still replayed independently with exact
rational arithmetic in the end-to-end harness.

## Exact occupancy-row dominance

After collecting occupancy cliques, process them in nonincreasing cardinality.
A constraint for clique S is removed only if an already retained clique T
contains S exactly. Then `sum(y[S]) <= 1` is implied by `sum(y[T]) <= 1` and
nonnegative variables. Python integer bitsets perform the inclusion test without
tolerance or fixed-width overflow. The retained set therefore has exactly the
same feasible assignments. If the pruning budget expires, every unprocessed row
is retained. Lazy cuts remain valid even if their original seed row was removed,
because a retained superset implies it.

## Tests

Both new formulations are compared with independent exhaustive integer-grid
packing on 146 varied cases and 480 complete small-shape multiset cases each.
Tests cover fixed/rotated geometry, repeated/permuted types, feasible witnesses,
infeasible cores, empty selections, time limits and domain-size guards. All eight
new test methods passed. Exact clique pruning is also checked on all 256 binary
assignments for each of 25 random row families, with both full and expired
pruning budgets. The 23 existing regression methods and 32 independent
model/version/rotation preflight checks also passed.

Finite tests support the completeness arguments above. No heuristic failure,
placement limit, missing occupancy inequality or UNKNOWN outcome supplies a cut.
