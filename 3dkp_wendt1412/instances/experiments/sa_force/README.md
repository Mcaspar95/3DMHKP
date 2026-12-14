# Parallel force SA comparison

The GUI retains **Simulated Annealing** and adds:

- **MLX Force SA — Box acceptance**: propose every box simultaneously, then accept each box's displacement and inclusion toggle against the unchanged old neighbors. Apply all accepted proposals together and recompute the actual total energy. This is an approximate optimization heuristic: accepted local improvements can worsen the combined packing, even at zero temperature.
- **MLX Force SA — Packing acceptance**: use the same proposal distribution, compute the complete proposed packing's energy, and accept or reject the entire proposal per population individual.

Both new modes require MLX, one container, gamma=0, and no weight-capacity constraint. They use the existing random initialization, overlap/boundary penalty, cooperation, cooling, population playback, and best archive. Orientations can change through explicit GPU rotation proposals and cooperation.

Each overlapping pair contributes opposite separating vectors along its least-penetrating axis. Sum these per box and divide by max(1, vector norm); multiply by **Maximum force step** (default 3). Add independent Gaussian noise with standard deviation 3 per axis per box, then clip coordinates into allowable container ranges. Equal-center ties use opposite index-based directions. This is a geometric separating force, not the exact gradient of overlap-volume energy.

Every box independently proposes toggling inclusion with probability 0.08. Box acceptance includes that box's complete overlap contribution, boundary penalty, and revenue change against old neighbors. Packing acceptance includes all proposed inclusion changes in its single decision. True combined energy is always recomputed and used for subsequent steps, reporting, and archives.

Acceptance rate is the fraction of accepted box proposals for Box acceptance, and the fraction of accepted population-wide proposals for Packing acceptance. These rates have different denominators. Both force-biased algorithms are optimization heuristics, not exact equilibrium samplers.

For comparison use the same instance, population, seed, initial temperature, cooperation settings, and wall-clock limit. One force transition proposes N box movements per individual; the original MLX SA proposes one. Equal iteration budgets are therefore not equal move or computation budgets. Gaussian noise is currently independent of temperature; temperature controls acceptance.

## Penalty and boundary options

All three SA variants now expose **Penalty (volume/profit)** and **Clip at container bounds**. Defaults remain `volume` with clipping enabled. To try freely moving boxes with full-profit penalties, select `profit` and uncheck clipping.

With `profit`, each selected box participating in any positive-volume overlap or protruding beyond a wall loses its full revenue once. Both endpoints of an overlap are penalized. Multiple simultaneous violations never multiply that box's penalty. Touching faces do not count as overlap. On the native Standard SA path, every selected box in an overweight truck is marked violating as well. Routing costs are still subtracted separately.

Individual-box acceptance includes changes to neighbors' violation status under each isolated proposal, computed using pairwise collision counts. This preserves the benefit of freeing neighbors when a box is moved or deselected. Simultaneous acceptance can still invalidate those fixed-neighbor estimates; the final combined energy is recomputed as before.

With clipping off, Gaussian proposals and saved coordinates may leave the container. Force SA adds an inward boundary correction to its overlap forces before applying the existing force-step bound. Initialization still samples inside the container when an orientation fits. Profit penalties are binary: partial geometric improvements do not change the penalty until all of a box's violations disappear. Boundary/overlap volumes shown in the GUI remain geometric diagnostics even when scoring uses profit penalties.

## Unbounded distance penalty for unclipped moves

With clipping disabled, all three SA methods now add:

`boundary_strength * sum_selected_boxes,sum_axes(max(0,-position)^2 + max(0,position+size-container_size)^2)`

**Boundary distance strength** defaults to 1 (objective units per squared coordinate unit); 0 reproduces the previous penalty. It must be finite and nonnegative. This is added to both `volume` and `profit` scoring and keeps growing after a box is entirely outside. It applies only when clipping is off and only to selected boxes. Removing a protruding box removes this extra cost as well. CPU scoring, GPU single-box acceptance, force-box acceptance, and force-packing acceptance all use the same term. Initial positions and the existing inward force are unchanged. The boundary violation diagnostic still reports outside volume, not this squared-distance cost.

## Excluded boxes and reinsertion

Excluded boxes no longer undergo coordinate random walks (including at MLX block-start clipping). A proposed activation samples fresh independent uniform coordinates in `[0, max(container_size - oriented_box_size, 0)]` per axis. This applies to Standard SA on CPU/MLX, both force modes, and CPU cooperation that activates an excluded box. Selected-to-selected cooperation still imports peer coordinates. Oversized orientations remain subject to the normal boundary penalty.

Reinsertions undergo the same acceptance rule as other proposals. A rejected activation preserves both the excluded state and its stored coordinates. Noise and force do not add an extra displacement to a newly sampled insertion point. The GPU random stream for insertion positions is independent of the existing proposal streams. This is an optimization proposal, not a detailed-balance correction.


## Explicit GPU rotations

All three SA methods now expose **MLX rotation probability**, default 0.10. This controls an additional rotation stage after each ordinary transition, rather than replacing translation/inclusion proposals. Original MLX SA chooses one box uniformly and attempts a rotation with that probability. Force methods independently attempt one for each box. Only currently selected, non-cubic boxes rotate. Choose uniformly among distinct orientations other than the current one; repeated dimensions do not bias distinct choices.

Rotation preserves the lower corner unless clipping is enabled, in which case coordinates are restricted to the new orientation's allowed bounds. Unclipped rotations pay normal overlap and boundary penalties. Original and force-packing SA use total-energy acceptance; force-box SA evaluates each rotation against the old positions and orientations of neighbors, including neighbor validity changes for profit penalties, and recomputes actual combined energy after acceptance.

Current and best-state dimensions are carried on the GPU and translated back into the candidate orientation genome at each block boundary. Both the pre-rotation and post-rotation states are considered for the archive. Excluded boxes do not rotate. Setting the probability to 0 disables the stage. The existing acceptance-rate display continues to measure the ordinary movement/inclusion stage, not the additional rotation stage. CPU Standard SA retains its existing discrete rotation move mixture; this control applies to GPU blocks.
