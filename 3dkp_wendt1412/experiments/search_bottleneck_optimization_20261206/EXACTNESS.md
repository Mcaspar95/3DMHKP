# Exactness of the search optimizations

The native bound-generation and certificate routines are unchanged. The new
native `cp_rows` entry point prepares already generated integer rows for a
CP-SAT model. Before/after sources and SHA-256 identities are recorded in
`protocol.json`; no Git metadata was available in the application checkout.

## Integrated model

For an integer row `a·y <= b`, let `g` be the gcd of its nonzero coefficients.
Dividing coefficients by `g` and replacing the capacity by `floor(b/g)` is
exact for integer `y`. Native preprocessing checks integral representable
inputs and bounded integer activity; it uses integer division and comparisons.
No floating tolerance decides redundancy or validity.

The orientation linkage implies at most one selected orientation per item.
Therefore the sum, over items, of their largest row coefficient is an upper
bound on every possible row activity. Rows below that capacity are implied by
the linkage. Equal normalized coefficient vectors require only their smallest
capacity. Hash collisions are checked by full vector equality before removal.

The enhanced integrated runner computes the entire bound stack and transfers
its certified scalar upper bound. Its geometric CP model retains basic rows,
sparse rows with at most two nonzeros, and rows with nonzero multipliers in the
exact root certificate. All omitted rows are necessary conditions for a valid
packing and therefore consequences of the complete geometric model. Removing
these redundant inequalities preserves the geometric feasible set and exact
optimum. It does **not** preserve the strength of the intermediate CP relaxation
or the search order; performance may improve or regress on individual cases.
The retained rows then undergo the exact integer preprocessing above.

Bulk integer linear-expression construction changes only representation.
The diagnostic fingerprint now hashes all deterministic construction inputs
instead of converting the complete model protobuf to text. The result marks
this explicitly as `canonical construction inputs v2`; it is not the previous
serialized-model hash and should not be compared with that hash format.

## Decomposed geometric oracle

The final oracle first attempts a validated constructive packing and a classical
CP-SAT probe of at most one second. The classical formulation retains its
assumptions and can return a proved assumption core. If unresolved, all items
in the proposed selection are mandatory in the stronger fallback. A
CP-SAT infeasibility result therefore proves the entire selection infeasible.
The whole selection is returned as a valid no-good core. This may be larger
than a previous assumption core; it never relies on an unsupported smaller
core. UNKNOWN and heuristic hint failure never generate cuts.

For completeness of normal-pattern coordinates, fix any feasible packing and
its orientations. For each item pair choose one separating axis and direction.
For each axis these precedence edges form an acyclic graph: an edge strictly
increases the position by a positive item extent in the original packing.
Assign positions equal to longest-path lengths in that graph. Every chosen
separation remains satisfied and every new position is at most its original
position, so container inclusion is preserved. Each path uses a subset of
other items at most once. Thus its coordinate is a subset sum of their extents.
The implementation includes every permissible extent for each other item,
using the pre-item bitset to prevent selecting two extents from one item.
These domains contain the coordinates of the constructed packing. For large
capacities the complete integer interval is used instead. Reflection constraints
from the old oracle are omitted to avoid assuming their compatibility with
these restricted coordinate representatives.

Identical physical shapes can exchange labels; ordering their x-coordinates
preserves existence. Their possible coordinate domains are equal because
excluding either identical item leaves the same multiset of possible extents.
A separation direction on an axis is removed only when even the two minimum
extents exceed that container dimension, or when it contradicts the valid
identical-item order.

At any slice perpendicular to an axis, cross-sections of packed items are
nonoverlapping rectangles in the remaining container face. Their total area
cannot exceed that face's area. Optional intervals for each orientation with
its exact cross-sectional area implement this necessary cumulative condition.
This does not impose pairwise nonoverlap on a projection, which would be invalid.

The constructive attempt assigns unit profits internally to seek a complete
packing of the selected items; every returned layout is revalidated and valued
with the original profits. A valid partial layout may improve the global lower
bound even when the complete selection remains UNKNOWN or is proved infeasible.
The caller checks the packing with exact integer geometry before accepting it.
This only raises a feasible incumbent; it does not exclude the unresolved
selection or lower its certified upper bound. Equality of that incumbent and
the certified upper bound is sufficient to prove optimality.

The oracle charges construction and solving to its caller's remaining budget. After the bounded fast paths, it uses one continuous
fallback solve instead of repeatedly restarting the unresolved selection at
3, 6, 12, ... seconds. This changes scheduling and retained search work, not
logical validity. CP-SAT still controls its own internal restart policy.

## Verification

`test_exact_changes.py` exhaustively compares row transformations over all
81 at-most-one assignments of four two-orientation groups for each of 20
random matrices. It checks native/Python preprocessing parity, invalid input
rejection, and grouped subset-sum behavior. It also compares 126 oracle cases, using both the final oracle and its strong fallback,
with independent exhaustive grid packing, including infeasible returned cores.

The integrated and archived decomposed regression suites cover independent
optimal solutions, fixed/rotating geometry, cumulative variants, scalar-bound
handoff, invalid incumbents, empty instances, time limits, and UNKNOWN handling.
There are 23 final regression test methods, many containing multiple cases. The
benchmark preflight independently checks 32 model/version/rotation combinations.
Every timed result is additionally checked by two packing validators and every
root certificate is reconstructed using exact rational arithmetic after timing.

## Experimental revision

The first candidate used only the stronger mandatory formulation. It improved
integrated search but made a previously easy feasible oracle call slower.
Those results and frozen sources remain under the original experiment paths.
The final decomposition adds the bounded fast paths and partial-incumbent
retention, then reruns both baseline and optimized decomposition across all six
cases in `decomposed_v2/`. Integrated code was unchanged and its original paired
runs remain the final integrated evidence. The final pair manifest identifies
which frozen experiment supplies every result; no failed attempt was discarded.
