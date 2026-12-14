# VLSI Blend SA (experimental)

Select **VLSI Blend SA** in the desktop solver menu after restarting the GUI.
For pure 3DKP, use one truck and travel multiplier 0. Defaults: four independent
chains, group-exchange probability 0.35, maximum group size 3. Temperature,
stop, time limit, progress and population display are supported. The new version
uses CPU Python; it does not use MLX. Larger populations cost more per iteration.

The existing solver implementations, defaults, and native kernels are unchanged.
The only existing file changed is `gui.py`, which registers an additional choice.

## Initialization checkboxes

The VLSI Blend SA parameter panel has two independent checkboxes, both checked
by default:

- **Greedy init: profit/volume** adds one seed with boxes ordered by decreasing
  profit divided by box volume.
- **Greedy init: total profit** adds one seed ordered by decreasing profit.

Enabled greedy seeds occupy the first population slots, density before profit.
All remaining slots have shuffled priorities and random allowed orientations.
Greedy seeds start with the original input orientations. Vehicle assignments
and axis preferences are random for both types. With population 1 and both
checked, only the density seed fits; select only total profit to use that seed.
With both unchecked, all seeds use randomized priorities and orientations.
These checkboxes change initialization only; moves are unchanged.

Every seed still uses the same constructive packing and compaction decoder.
Thus “random initialization” means random packing instructions, not random
coordinates or overlapping boxes. Some random seeds can also pack well.
API options: `greedy_density_init=True`, `greedy_profit_init=True`.

## State and moves

This is a floorplanning-inspired priority representation, not a B*-tree or a
sequence-triple implementation. A state contains a vehicle assignment for each
box (0 means excluded), a permutation specifying packing priority, one of the
unique dimension permutations for each box, and an axis preference per vehicle.
Each chain proposes one change per iteration, using its own current packing.

For at least two boxes and the default group-exchange probability of 0.35:

| Proposal | Probability | Change to the state |
|---|---:|---|
| Group exchange | 35% | Promote rejected boxes and postpone a nearby group of packed boxes. |
| Rotation | 13% | Pick a box uniformly and sample one of its unique dimension permutations. |
| Priority swap | 13% | Swap two uniformly sampled positions in the priority permutation. |
| Group relocation | 13% | Take a consecutive priority segment and insert it at another position. |
| Axis preference | 13% | Pick a vehicle and sample one of the six axis orders. |
| Assignment | 13% | Pick a box and assign it to a random vehicle or 0 (exclusion). |

The five ordinary moves divide `1 - exchange_probability` equally. Sampled
orientations, axis orders, assignments, or insertion positions can equal the
current value, giving a no-op. A group exchange with no unserved boxes is also
a no-op. With one box, the priority-swap branch falls back to assignment.

### Rotation

Swap the roles of width, height and depth by selecting an allowed permutation
(up to six, fewer for repeated dimensions). Reconstruct the packing with this
orientation fixed. This can reposition many boxes; it is not rotation in place.

### Priority swap

For example, `A B C D` becomes `A D C B`. D is now packed before C and B, so it
may take a different cavity or displace them. This swaps packing priorities,
not physical coordinates, and the resulting geometry is rebuilt.

### Group relocation

Choose a starting position uniformly, then a segment length from 1 to the
smaller of `max_group` and the remaining list length. Remove that segment and
insert it uniformly among the remaining list's insertion positions, preserving
its internal order. For example, `A [B C] D E` can become `A D E [B C]`.
The segment is consecutive in priority, not necessarily adjacent in space.

### Axis preference

Choose a vehicle and one of the six orders of x/y/z. This changes coordinate
comparisons used to break equal bounding-volume placement scores and the order
of compaction sweeps. It does not rotate the container or all its contents.

### Assignment

Choose a box and sample uniformly from 0 through the number of vehicles.
For one container this activates or excludes a box; for several vehicles it
can transfer it. Assigned boxes can still be rejected if they do not fit.
The GUI's truck-0 option for other solvers does not govern this version.

### Compound group exchange

1. Collect boxes not served in the current solution and choose a target vehicle
   uniformly. If no outsiders exist, leave the state unchanged.
2. Sample up to three boxes packed in that vehicle and choose the one with lowest
   profit/volume as the pivot. Sort the vehicle's packed boxes by distance from
   their lower corners to the pivot. Choose 1 through `max_group` of these
   nearest boxes, bounded by the number present, as the victims.
3. Sample up to `3 * max_group` outsiders. Sort this sample by profit/volume and
   choose a random group size of 1 through `max_group`, bounded by the sample.
   The highest-ranked boxes in the sample form the incoming group. Assign them
   to the target vehicle and sample their orientations.
4. Remove both groups from the priority permutation. Put the incoming group
   either at the front (50%) or at the earliest original victim index, clamped
   to the shortened list (50%). Put victims at the end, keeping their vehicle
   assignments. They can refill any remaining room.
5. Decode the entire proposal, compact, and refill before making a single SA
   acceptance decision. Incoming boxes are not guaranteed to fit or improve
   profit. One-for-many, many-for-one and many-for-many changes are possible.

For example, one packed box worth 5 may occupy the space needed by two rejected
boxes worth 4 each. Promoting both and postponing the original box can produce
profit 8 in one proposal, without separately accepting the intermediate removal.

## Reconstruction and acceptance

Every proposal is reconstructed for all vehicles, even when only one changes:

1. Process assigned boxes in priority order. For each fixed orientation, try
   feasible face-corner candidates and their projections onto container planes.
   Choose the position with smallest resulting bounding-box volume; break ties
   by the vehicle's axis preference. Skip boxes that cannot fit or exceed weight.
2. Compact along the preferred axes. Each box slides toward coordinate zero as
   far as possible without crossing another box. Repeat sweeps until stable.
3. Retry rejected assigned boxes in the newly opened space, then compact again.

Evaluate actual profit minus route cost, optimizing route order with the existing
2-opt routine when routing is enabled. Accept improvements and ties. Accept a
loss of `L` with probability `exp(-L / temperature)`; at temperature 0 reject
losses. The best feasible result is retained separately from current chains.
Temperature is multiplied by `cooling_rate` after each population iteration.

Compaction is therefore part of every evaluation, not a separately sampled move.
There is no direct Gaussian coordinate move and no overlap penalty in this
version. The candidate positions are a limited family, not every possible
placement, so there is no completeness or optimality guarantee. The CPU decoder
can become expensive on large instances. Stop and time limits are checked
between proposals; an in-progress decode completes first.

## Validation and pilot

The tests cover compound exchanges, compaction, rotations, arbitrary item
IDs, weight and route feasibility, heterogeneous trucks, deterministic seeds,
input preservation, stopping, invalid parameters, all initialization checkbox
combinations, GUI parameter forwarding, and real rendering/progress acknowledgement. Five
existing SA / Anchor-Repair / population-playback checks also passed.

`vlsi_pilot.json` records a short CPU comparison on Egeblad–Pisinger instances.
Both algorithms used four chains, two seeds, and a requested three-second budget.
The original SA ran with its native backend and one worker. Its cooperative
interval was 10 to keep time-limit overruns small. Other search policies differ.

| Instance | Existing CPU SA mean profit | Blend mean profit | Blend mean starting profit |
|---|---:|---:|---:|
| ep3-20-C-C-50 | 52,706.5 | 65,308 | 65,308 |
| ep3-40-D-R-50 | 13,164 | 26,711 | 23,445.5 |
| ep3-60-L-R-90 | 39,006 | 98,401 | 97,645.5 |

All final layouts passed the existing feasibility validator. Blend search
improved its initialization in three of six runs; initialization accounts for
part of its advantage. This is a smoke pilot, not a tuned comparison, an ablation
of individual moves, or a comparison against MLX/GPU SA. Runtime-limited reruns
can differ even with the same seed.

Run from the project folder:

```sh
.venv/bin/python -m unittest test_vlsi_sa -v
.venv/bin/python benchmark_vlsi_sa.py --instances instances/Pisinger_Egeblad_09 --seconds 3 --output vlsi_pilot_new.json
```

Python entry point:

```python
from vlsi_sa import vlsi_blend_simulated_annealing
solution = vlsi_blend_simulated_annealing(instance, time_limit=60, seed=42)
```
