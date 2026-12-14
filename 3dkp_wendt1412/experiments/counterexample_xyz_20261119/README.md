# Explicit XYZ representation of the saved counterexample

`representation.json` contains all nine boxes, one valid directed separation
for each of the 36 unordered pairs, and a topological ordering for each axis.
The existing XYZ longest-path decoder reproduces every saved coordinate exactly.
All six axis-aligned dimension permutations were checked: only the original
orientation fits the container for each box, because of the axis scaling.

The pairs (1,4), (4,9), (9,1) each have exactly one available separation:
1 -> 4 on Y, 4 -> 9 on Z, and 9 -> 1 on X. These constraints are forced by
positive overlap on the other two axes. Their union contains a cycle, though
each axis graph is acyclic. Our triple decoder directs every separating edge
forward in B, so it cannot reproduce this layout: it would require
B(1) < B(4) < B(9) < B(1).

This certificate concerns the displayed configuration. It does not by itself
prove that no different arrangement of these boxes is triple-representable,
nor characterize arbitrary physical robot motions. The three illustrated edges
are the obstruction; the full nine-box representation is in the JSON file.

## Explicit neighborhood reachability witness

`legal_transfer_path.json` records a deterministic path from a sequence-triple
initial graph to this exact nine-box layout: 29 allowed single-pair moves,
comprising 7 reversals and 22 axis transfers. Every intermediate state was
checked with both the Python and native XYZ decoders; no axis contains a cycle.
Profit starts at 2, temporarily falls to 1, and finishes at 9. Boxes outside the
container are excluded from profit, exactly as in the transfer SA search.
The witness uses knowledge of the target; it is not an observed random SA run.

The instance-wide exclusion of *all robot-packable rearrangements* is a separate
published computational result: den Boef et al., Operations Research 53(4),
2005, page 735, https://doi.org/10.1287/opre.1050.0210 . Positive axis scaling
preserves that result, and the scaled instance forces the original orientation
for every box even when six rotations are allowed. This does not imply a unique
orthogonal packing. With unit profits, XYZ reaches 9; our common-B-order triple
representation can reach at most 8.
