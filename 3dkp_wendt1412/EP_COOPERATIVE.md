# EP-60 cooperative populations and rotations

This experiment extends the validated shaded sequence-triple search with
cooperative transitions adapted from `metaheuristics._cooperative_neighbor`.
The earlier single-chain implementations and saved experiments are retained.

## Fixed experimental design

- EP `ep3-60-U-R-90` journal input, checked against the original `.3kp`.
- Population sizes 5 and 10.
- Cooperation enabled versus independent populations of the same size.
- Fixed orientations versus all distinct axis-aligned permutations allowed.
- Ten paired experiment seeds per configuration: 8 configurations, 80 runs.
- **600 seconds per whole population**, on one CPU worker. Chains are interleaved
  in blocks of 100 local proposals; population 10 does not receive twice the
  total budget of population 5. Four independent experiment workers run at once.
- Identical shared elapsed-time cooling: relative temperature 0.02 to 0.0001,
  geometric over the whole run. Ordinary Metropolis on relative profit loss.
- 80% critical-path guidance among swap proposals, with bindings captured from
  the actual shaded placement process. Random swaps use seven uniform masks.
- With rotations enabled, 10% of local proposals attempt a random item's
  orientation change, uniformly among its other distinct orientations. If none
  exists, a normal swap is proposed. Rotation proposals are not guided swaps.
- All populations start with the original item orientations, including rotation
  runs. For a given experiment seed, each chain has an independently seeded
  PRNG; the first five initial chains are identical in populations 5 and 10.
  Cooperation/control/rotation variants share those initial states.

The schedule and transition settings were fixed before the smoke test. This is
an initial comparison at these settings, not a tuning search or a claim that
10% cooperation is optimal.

## Cooperative transition

After every complete block of 100 local proposals **per chain**, snapshot the
whole population. Each recipient independently attempts cooperation with
probability 0.1, matching the existing solver's function default. It chooses a
uniformly random distinct peer and a uniformly random box.

For each of the three sequences, remove the chosen box from the recipient and
insert it immediately after its predecessor in the peer; if first in the peer,
insert at the beginning. Copy the peer's orientation for that box when rotations
are enabled. All donor information comes from the snapshot, so within-round
updates do not change what later recipients see. The recipient decodes the
proposal and applies its own SA acceptance test at the shared current
temperature. No unconditional copying, elite replacement or extra local repair
is applied. The global best archive survives accepted deteriorations.

Single-container assignment import reduces to a no-op, so the useful information
transferred is the box's three predecessor relationships and orientation.
Cooperation can be accepted even when the chosen box itself is outside the bin,
as in the existing sequence-context operator.

## Recorded evidence

Each completed run saves global best improvements with times; best full genome,
oriented dimensions and coordinates; all final chain layouts; local/guided/
rotation proposal counts; cooperation attempts, no-ops, acceptances, strict
improvements, worsening acceptances and global best updates. Approximately once
per second, save each chain's **current** profit, global best, temperature and
number of distinct genotypes. These samples show SA fluctuations but do not
capture every intermediate transition.

Independent Python decoding checks oriented coordinates. The geometry validator
checks legality of each orientation against the original item, nonoverlap,
container boundaries and profit consistency for every best and final-chain
packing. Tests cover predecessor transfer, orientation transfer, zero-cooperation
equivalence, reproducibility with fixed rounds, nested initialization, actual
cooperative acceptance and a box that fits only after rotation.

Results report cooperation effects within each population size and rotation
setting, using paired seeds. Rotation-enabled results solve a less restrictive
problem and must not be compared with the paper's fixed-orientation profit as
if the conditions were identical. The prior single-chain guided mean 549650.4
is only a historical reference, not a fresh population-1 control.

```sh
.venv/bin/python -m unittest test_ep_cooperative_sa test_ep_guided_sa test_ep_paper_sa
.venv/bin/python benchmark_ep_cooperative.py --seconds 600 --seeds 10 --workers 4 --run-dir experiments/ep_cooperative_600s
```

The runner refuses existing result files, saves results atomically after each
completion, and automatically writes a summary and paired cooperation effects
when all 80 runs complete. Frozen source and input copies accompany the launched
full-budget experiment.
