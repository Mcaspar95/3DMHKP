# Scaling exact placement for the remaining UNKNOWN cases

The candidate is a complete two-stage geometric formulation. It retains all meet-in-the-middle (MIM) positions on two axes and defers the third coordinate to an exact scheduling subproblem. This changes the representation of the geometry; a smaller representation does not by itself guarantee faster proofs.

## Formulation and exactness

For each physical type, orientation and two-axis position, an integer variable counts copies assigned to that column. Type totals equal the selected multiplicities. A column's upper bound is the smaller of its type multiplicity and the number of copies that can fit along the deferred axis. The deferred axis minimizes the complete two-dimensional column count, computed before constructing variables. The inherited domain generator includes all orientations and complete MIM coordinate domains; its container contraction and domain logic are unchanged.

Every point in the two-dimensional base has a necessary bar-capacity constraint: the sum of vertical heights of boxes covering it cannot exceed the container height. Native, integer conservative height scales strengthen these rows. For each scale with weights w and capacity b, any collection fitting on the vertical axis satisfies sum(w) ≤ b. Integrating a pointwise row over the base also gives the valid global inequality sum(base area × w × column multiplicity) ≤ base container area × b; the implementation adds these global rows explicitly.

The default candidate starts from a small grid of capacity rows. After an integer master solution, it checks all Cartesian combinations of selected lower coordinates using integer arithmetic, and adds up to 32 violated rows. This detects every pointwise violation: any set of rectangles covering a point also covers the coordinate-wise maximum of their lower coordinates. Ranking uses exact fractions. A sparse initial grid relaxes the model; it does not license a packing witness.

If all bar constraints pass, a separate CP-SAT model assigns full integer coordinates along the deferred axis. Boxes whose base rectangles intersect receive non-overlap constraints. Rectangle cliques, an area cumulative constraint and ordering of identical copies strengthen this exact scheduling model. Presence assumptions make its infeasible core meaningful. A core yields a column-multiplicity cut: at least one implicated column must contain fewer copies. It never directly rules out the physical item set. Another two-dimensional arrangement of the same boxes can still be feasible.

A full-selection INFEASIBLE result requires an infeasible complete column master after only valid capacity and scheduling cuts, or an elementary exact fit/volume proof. FEASIBLE requires an independently checked full three-dimensional packing containing every selected item. Time or construction limits return UNKNOWN and an empty core. The finite formulation is complete absent resource limits. Solver infeasibility is trusted CP-SAT integer reasoning, as in the installed baseline; this work does not introduce an externally replayable proof trace for CP-SAT.

The optional eager formulation uses integer bitsets to represent pointwise coverage. Duplicate and strict-subset rows are redundant because all coefficients are nonnegative; strict-superset chains terminate at retained rows. Neighbor comparisons discover some of these relations without expensive all-pairs comparisons. Resource guards bound column count and eager-row memory. Only the lazy formulation is used in the final candidate benchmark.

For equal projected container dimensions and matching MIM thresholds, the rotated model can exchange its two projected axes. The aggregate position-difference inequality chooses one of these symmetric solutions. This transformation is not a reflection anchor and imposes no projected non-overlap rule.

## Scope and arithmetic

The bound stack's native C++/GMP implementation is unchanged. Conservative height scales come from its native axis generator. Geometry model construction, row separation and validation are Python; CP-SAT search runs in the native solver. All adopted geometric constraints use integer coordinates and coefficients. Floating LP screening was investigated but removed from the adopted module after the probes showed no infeasibility certificate and additional setup cost.

The compact full-three-dimensional oracle remains first in the cascade, after the existing greedy and classical probes. The new large-placement strategy is explicitly selectable as `large_placement_strategy="bar"`; the installed `"mim"` choice remains the default unless comparative evidence warrants changing it. The new wrapper falls back to MIM coordinates if bar construction hits a resource guard and time remains. An ordinary bar-search timeout does not launch an unfunded extra solve.

## Investigated alternatives

`probes/` contains exploratory snapshots and 20-second traces, not additional production implementations:

- Eager complete base occupancy rows: memory and model-construction costs were too high for the 40-item cases.
- Integer bitset row construction and exact superset pruning: reduced representation cost, but the resulting eager CP model remained expensive.
- Conservative height-scale rows: retained, with a limited number of maps and lazy separation.
- Coarse floor-scaled geometric relaxations: explored for the rotated 40-item selection; they did not produce a proof in the short probes and are not enabled.
- Native rational LP screening over bounded column-count variables: explored as an infeasibility screen and floating-primal cut selector. None of the tested screens certified these selections infeasible. It is not in the adopted module or the final benchmark.

## References and relationship to prior work

The approach combines standard lower-dimensional/bar relaxations with an exact final-axis placement test. See the dissertation [Exact Approaches for Higher-Dimensional Orthogonal Packing and Related Problems](https://tud.qucosa.de/api/qucosa%3A27750/attachment/ATT-0/), [One-dimensional relaxations and LP bounds for orthogonal packing](https://onlinelibrary.wiley.com/doi/10.1111/j.1475-3995.2009.00713.x), and the [Grandcolas–Pinto two-step packing formulation](https://www.dil.univ-mrs.fr/~gcolas/packing/jmma-20022015.pdf). The inherited MIM domains follow the completeness argument in the [MIM packing paper](https://www.cirrelt.ca/documentstravail/cirrelt-2016-28.pdf). These are methodological references, not claims that this implementation reproduces their reported performance.
