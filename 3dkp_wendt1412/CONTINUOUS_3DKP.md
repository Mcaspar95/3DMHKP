# Continuous versus binary fixed-orientation 3DKP

`continuous_3dkp.solve` is an experimental single-container geometric packing
solver. It optimizes positions and inclusion strengths jointly using MLX
automatic differentiation and projected Adam. It also exposes `binary_sa` and
`binary_force`, wrappers around the existing `anneal_population` and
`anneal_force_population` kernels. Existing solver and GUI defaults are unchanged.

Scope: one truck, gamma zero, fixed input dimensions, no weight capacity.
Impossible and nonpositive-profit boxes are removed equally for all methods.
This is a new restricted benchmark problem: existing BKS values that permit
rotations are not comparison targets.

## Continuous objective

Coordinates are divided by the container dimensions; revenues are divided by
maximum positive revenue. Each box has three position variables and a directly
optimized inclusion strength a in [0,1]. Projection enforces wall bounds and
allocation bounds after every Adam update. Direct strengths avoid sigmoid
saturation, but can still get stuck at zero with little positional gradient.

For each pair, compute the six directed axis separation depths. Their smooth
minimum is `-tau * logsumexp(-depths / tau)`. Softplus gives a smooth contact
penalty, divided by the smaller minimum side length of the two normalized boxes.
It is weighted by `sqrt(profit_i * profit_j) * a_i * a_j`.

Minimized loss is negative soft revenue + 10 times pair penalties +
`beta * sum(profit_i * a_i * (1-a_i))`. The spatial penalty avoids exact
intersection volume's flat containment plateau, but can still have symmetric
stationary points. The smooth minimum can underestimate penetration; it is not
an exact feasibility test or an objective bound.

Over the wall-clock budget, tau decreases geometrically from 0.03 to 0.0001;
beta increases quadratically from 0 to 0.5. Adam uses learning rates 0.01 for
normalized coordinates and 0.03 for strengths, with standard 0.9/0.999 moments.
All chains are independent; there is no learned model, restart, constructive
placement, or discrete move in continuous search.

## Comparison protocol

All methods receive identical seeded uniform positions. Continuous strengths
start uniformly between 0.25 and 0.75; binary inclusion thresholds the same
strengths at 0.5. Dimensions are passed directly to the low-level binary kernels,
with rotation probability zero. This avoids random rotations in higher-level
SA initialization.

Binary SA uses the existing overlap-volume energy and 1.1 times maximum profit
density as its overlap coefficient. The force alternative uses collective
packing acceptance. Its temperature and penalty are passed as array scalars to
avoid recompilation at every cooling update. Temperature falls geometrically
from 5% of total positive revenue (at least 1) to 1e-6. The methods have different
objectives and moves: this compares complete solver designs, not an isolated
causal effect of fractional inclusion. Iteration counts are not comparable units
of effort.

Every ten iterations, identical CPU extraction thresholds inclusion at 0.5 and
tries two deletion-only greedy orders: profit and profit per volume. It retains
the best nonoverlapping subset without moving or rotating boxes. The best
unrepaired feasible candidate is also recorded separately. The binary methods
additionally expose their existing within-block feasible and energy archives;
continuous candidates are observed at block boundaries only. This archival
asymmetry is explicit, and could matter for transient feasible states.

Independent host geometry validation checks every returned candidate. Additional
checks preserve original dimensions because the general validator does not
itself check the rotation choice. Repair never feeds back into either search.
The initial feasible incumbent and its subsequent history are recorded.

The driver warms each method for each instance shape before timing. Each timed
call includes initialization, GPU search, data transfer, and host extraction;
limits are checked between blocks, so a block can overrun. Seeds rotate method
order. Wall-clock schedules mean identical seeds do not guarantee bit-for-bit
identical timed runs. Results include actual elapsed time, source hashes and
snapshots, input hashes, full packings, raw feasible profit, and fractionality.
Run benchmark jobs alone to avoid GPU contention.

## Run

```sh
.venv/bin/python -m unittest test_continuous_3dkp -v
.venv/bin/python benchmark_continuous_3dkp.py \
  instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json \
  instances/Pisinger_Egeblad_09/ep3-40-D-R-50.json \
  instances/Pisinger_Egeblad_09/ep3-60-L-R-90.json \
  --seconds 5 --seeds 1 2 3 --population 20 \
  --output experiments/continuous_3dkp_verified/results.json
```

MLX requires Metal access. Tests cover finite-difference gradients for all
position and inclusion components, touching versus overlapping geometry,
thresholding, scope rejection, impossible fixed orientations, shared initial
incumbents, unmodified input, and independently validated output from all methods.

## Exploration experiment

`method="continuous_explore"` adds two operators to the same objective, Adam
learning rates, projection, and global wall-time sharpening schedule:

- Restart a chain after 30 seconds without improvement in its best deletion-only
  feasible subset. Randomize all positions and strengths (uniform 0.25–0.75),
  reset that chain's stagnation score, and reset its Adam moments and ages.
- Every two seconds, independently reposition 25% of boxes with inclusion at
  most 0.01. Set their strength to 0.1, and reset their moments and ages. The
  positive strength restores a positional gradient; repositioning alone would
  leave a zero-strength box spatially frozen.

Resets happen between blocks. Unaffected boxes retain their Adam state. Each
box has its own bias-correction age in exploration mode, so resetting moments
also resets the effective Adam step count. The separately retained feasible
incumbent never resets or feeds back into the chains. The global smoothing and
integrality schedule does not restart. Randomness uses a separate seeded stream
and preserves the original initial population.

The 300-second, four-seed concurrent test uses plain Adam as a fresh control,
with method order alternating between seeds. `--methods continuous
continuous_explore` selects this comparison in the benchmark driver. This tests
the two exploration mechanisms together; it does not identify their individual
contributions. Previous binary results are historical references because the
mix of concurrent GPU workloads differs. The result folder is
`experiments/continuous_exploration_UR90_300s_parallel4/`.

## Adam warm start and continuous SA comparison

`method="adam_sa"` spends the first 15 seconds of the total budget on plain Adam,
with its complete sharpening schedule compressed into those 15 seconds. For each
chain, it retains the sampled layout with the highest deletion-only feasible
profit. At handoff, it extracts that feasible subset and thresholds the inclusion
into binary decisions. It then runs the unchanged binary SA kernel for the
remaining time, cooling over that remaining budget. The incumbent spans both
phases. There is no uncharged initialization or extra population. This tests
warm initialization together with a shortened SA cooling horizon.

`method="continuous_sa"` uses the same relaxed objective as Adam, without any
gradients. It proposes changes to one box per chain per step: Gaussian changes
with standard deviations 0.03 in normalized positions and 0.15 in inclusion.
Reflection handles variable bounds. With probability 0.08 it instead proposes a
fresh uniform position and inclusion for that box. Both proposal components are
symmetric on the bounded domain. Metropolis acceptance uses the loss difference
at the current smoothing/integrality parameters, recomputing both energies to
avoid comparing values from different objectives. Temperature cools from 5% of
total positive revenue (at least 1), divided by the maximum positive revenue
(at least 1), to 1e-6 in normalized objective units. The objective sharpens over
the entire budget as in plain Adam. Binary SA retains its existing physical
coordinate proposals and overlap-volume objective; thus this compares complete
solver designs, not inclusion type in isolation.

The comparison includes a fresh binary-SA control. It runs four parallel seed
workers, with 20 chains and 300 seconds per method, in
`experiments/adam_sa_comparison_UR90_300s_parallel4/`. GPU sharing and rotated
method order remain part of the protocol. No PSO variant is included.


## Published fixed-orientation reference (correction)

Egeblad–Pisinger Table 8 reports **550,375** for `ep3-60-U-R-90.3kp`
without rotations. The paper is reproduced in Egeblad's thesis, PDF page 155
(printed page 153): https://hjemmesider.diku.dk/~jegeblad/phd.pdf#page=155 .
The row reports a 600-second per-seed limit and best time 531.6 seconds.
This is distinct from the locally saved 567,978 incumbent that uses rotations.
The latter cannot justify dismissing the gap to the published non-rotating
reference. The proposed diagnostic that fixes orientations from the rotated
incumbent is unnecessary for establishing that substantial better values are
attainable under the original fixed-orientation problem.

Our latest best binary-SA value 478,619 is 13.0% below 550,375; its mean
464,654.25 is 15.6% below. These are deficits to a known feasible reference,
not certified optimality gaps. Time limits, hardware and shared-GPU execution
differ, but the result demonstrates substantial remaining solution-quality
headroom. Occasional late improvements do not establish that our search is
adequate, nor does the deficit alone identify premature convergence as the cause.

## Raw Adam penalty diagnostic

`adam_penalty_diagnostic.py` observes the optimizer without any feasible-subset
extraction or box-deletion repair. It compares overlap coefficients 10 (current),
30, 100, and a geometric ramp 10→100, using identical seed-1 populations of 20
chains, four concurrent workers, and 300 seconds per schedule. The full state
contains every box throughout; only Adam changes inclusion strengths.

The optimizer's overlap coefficient is now an optional argument; its default
remains 10. Diagnostics record the soft revenue, both weighted penalty terms,
net objective, exact inclusion-weighted pairwise overlap volume, inclusion
counts, and thresholded geometry for every chain. Thresholding is only measured,
not applied to the search. No greedy deletion is called. The wall constraints
remain projected bounds, not penalties. Float32 wall excursions are audited
separately without coordinate clamping. Smoothing and integrality coefficients
still change over time, so objective values belong to a changing objective.

Reproduce with `.venv/bin/python adam_penalty_diagnostic.py`, then
`MPLCONFIGDIR=/private/tmp/3dkp-matplotlib .venv/bin/python plot_adam_penalties.py
experiments/adam_raw_penalties_UR90_300s`. Results preserve all raw initial/final
states, all sampled per-chain terms, exact CPU geometry audits, and source hashes.
`test_adam_penalty_diagnostic.py` checks equality to the optimized objective,
penalty pressure on inclusion, and audits that leave overlaps intact.

## Slower inclusion diagnostic

`adam_timescale_diagnostic.py` repeats the raw-state diagnostic with four update
schedules at overlap coefficient 10: original Adam; inclusion learning rate
0.003 instead of 0.03; and the slower inclusion rate updated every 10 or 50
position steps after 100 initial position-only steps. Position learning rate
remains 0.01. Alternatives cap each inclusion change at 0.01. Frozen inclusion
has frozen first/second moments and its own bias-correction clock. No inclusion
floor, repair, restarts, or external box deletion are used. This is a paired
single-seed diagnostic with 20 chains per variant, not four independent seeds.

`test_adam_timescales.py` verifies baseline equivalence and frozen state/moments,
including the first independent-clock inclusion update. Reproduce with
`.venv/bin/python adam_timescale_diagnostic.py`, then
`MPLCONFIGDIR=/private/tmp/3dkp-matplotlib .venv/bin/python plot_adam_timescales.py
experiments/adam_timescales_UR90_300s`. The launcher refuses to overwrite results;
use `--output` for a new run. The report separates soft revenue from thresholded
CPU overlap and wall feasibility.

The paired 300-second run produced final mean soft revenues 251,461 (original),
287,940 (slower inclusion), 309,717 (every 10 steps), and 360,908 (every 50).
The first three ended overlap-free in all 20 chains; every-50 did in 15/20,
with best overlap-free thresholded revenue 422,436. Unmodified float32 positions
still violate strict wall bounds by up to 1.63e-5. These are raw diagnostics,
not certified feasible solution scores. See the experiment REPORT.md for the
remaining penalties, fractional states, and paired-test limitations.

## Rigid-box dynamics ablation

`spring_3dkp_experiment.py` compares collision relaxation, damped inertia,
compaction toward a corner, and compression–release cycles with a velocity
perturbation. All use the same insertion/replacement proposal rules and start
from the 20 final packings of the Adam every-10-inclusion-step diagnostic.
Only initial wall roundoff is clamped; strict CPU validation follows before
search. The resulting mean starting revenue is 309,716.85, best 341,655.

Selection is fixed during each 0.75-second relaxation attempt. Explicit
replacement proposals may remove one included box and insert one excluded box;
failed attempts roll back rather than being repaired by deletion. A Metropolis
rule permits feasible worse replacements, with a separate best-feasible archive.
Collision forces use minimum separating translation distances, including full
containment, and deterministic opposite directions for coincident centers.
Physical coordinates and a conservative GPU separation margin reduce rounding
ambiguity; the CPU must validate every candidate admitted to the archive.

Reproduce with `.venv/bin/python spring_3dkp_experiment.py --output NEW_DIRECTORY`,
then `MPLCONFIGDIR=/private/tmp/3dkp-matplotlib .venv/bin/python plot_spring_3dkp.py
NEW_DIRECTORY`. Defaults use 300 seconds, seed 1, and four shared-GPU workers.
This is a paired warm-start diagnostic rather than an equal-total-budget
comparison to prior from-scratch solvers. The report lists the force, damping,
compaction, and selection parameters. `test_spring_3dkp.py` checks containment,
coincident centers, bounds, inactive boxes, and strict initial feasibility.

The verified 300-second run ended with mean/best feasible revenues:
collision relaxation 404,858/468,662; inertia 422,224/466,137;
compaction 397,904/424,091; cycles/shaking 428,403/456,902.
Inertia improved the mean by 4.3% over relaxation; adding fixed-corner pressure
reduced it by 5.8% relative to inertia. Cycles/shaking increased it by 1.5%
relative to inertia. All 80 final archives passed strict CPU geometry checks,
with zero candidate CPU rejections after the conservative GPU filter. Results
remain below the published 550,375 reference, and require replication across
seeds. The gains from initial Adam packings include the shared discrete outer
search, not just the change in continuous motion.

## Extended compression–release run

`spring_3dkp_long.py` extends the cycles variant from its saved 20 incumbents.
The previous experiment did not save full working states, so the first extension
uses those incumbents and a fresh seed-2 proposal stream, retaining temperature
100 (the previous cooling endpoint). It runs one GPU worker. Dynamics and
0.75-second attempt durations are unchanged, but GPU iterations per attempt can
increase compared with four concurrent workers.

The default plateau rule requires at least 900 additional seconds, then less
than 0.1% improvement in population-mean best revenue over a rolling 600-second
window at two consecutive 60-second checks. A 3600-second per-invocation time
limit is a checkpoint boundary, not evidence of convergence. If needed, resume
with `--source OLD_DIRECTORY/checkpoint.json --output NEW_DIRECTORY`; exact
working states, archive, counters, histories, and random states are restored at
an episode boundary, while wall-clock scheduling remains hardware-dependent.

Checkpoints are written atomically each minute. Generate a current plot/report
with `MPLCONFIGDIR=/private/tmp/3dkp-matplotlib .venv/bin/python
plot_spring_long.py experiments/spring_cycles_UR90_long`.
`test_spring_plateau.py` tests the minimum duration and rolling mean threshold;
a short save/resume integration check verified archive preservation, restored
history/counters, and strict feasibility. Plateau means stagnation of this
configuration, not a certificate of optimality.

The long cycle run met the stated plateau rule after **129.47 additional
minutes**, ending at mean best revenue **499,596.15** and best **522,608**
(44 boxes). This improves the 300-second cycle incumbents by 16.62% in mean and
14.38% in best revenue. The last rolling 10-minute gain was 492.10 (0.0986%),
below 0.1% at two consecutive checks. The best remains 5.05% below 550,375.
All 20 archives and working states passed strict CPU geometry/revenue checks.
Results, plot, checkpoint, and best packing are in
`experiments/spring_cycles_UR90_long_continued/`.

The first extension encountered a current/archive selection-reference aliasing
bug at 11.1 minutes. One mask was uniquely reconstructed to match its unchanged
best coordinates and revenue, with strict validation; the recovery record is
preserved in `experiments/spring_cycles_UR90_long/RECOVERY.md`. The corrected
runner deep-copies current/archive state and audits each checkpoint. An exact
working-state resume at the 71.1-minute process boundary retained the search
history. Reported continuation time excludes setup/recovery interruptions.

## Certified TRP20 convergence (300 seconds, four seeds)

The generated instance `experiments/trp20_certified_seed1/instance.json` has a
verified optimum of 2,900. Original orientations are fixed to those in the
certificate; ten added boxes have volume at least 216 and revenue below 100.
All searches start fresh without certificate coordinates. Twenty candidates per
run, four seeds in parallel on the shared GPU, 300 seconds per method/seed:

| Method | Seed revenues | Mean run incumbent | Optimum hits |
|---|---|---:|---:|
| Adam | 2100, 2000, 1896, 2176 | 2043 | 0/4 |
| Binary SA | 2500, 2500, 2500, 2500 | 2500 | 0/4 |
| Compression–release | 2700, 2900, 2900, 2900 | 2850 | 3/4 |

Dynamics reached the certified optimum at 144.91s (seed 2), 122.76s (seed 3),
and 219.72s (seed 4). All eight Adam/SA winners and all 80 dynamics archives
passed independent strict CPU geometry and revenue checks. Dynamics population
means still gained 8.4–29.2 revenue in the last minute; finding an optimum did
not mean all chains had converged. Adam stopped improving its incumbent within
40 seconds; SA within 67 seconds.

This exact-volume tiling requires zero clearance. The dynamics experiment uses
zero force clearance and zero feasibility margin, while preserving the earlier
UR90 defaults. All methods share extraction-time snapping within 1e-4 of an
integer, followed by strict feasibility checks. Adam/SA keep their existing
box-deletion extraction; dynamics requires the full proposed selection to be
feasible, and accepts snapped coordinates into its state. Selection temperature
for dynamics is scaled to total revenue. This is a pipeline comparison, not an
isolated optimizer comparison.

A separate surrogate diagnostic at the certified tiling found that Adam's
initial smoothing (tau=0.03, beta=0) gives positive inclusion gradients for all
ten boxes: even from the optimum, gradient descent initially favors reducing
inclusion because the smooth penalty charges for contact. At the final settings
(tau=0.0001, beta=0.5), all ten gradients favor inclusion. This motivates fixing
the contact surrogate/schedule; it does not establish the sole cause of the
observed random-start failures.

Reproduce with `trp_convergence.py --seconds 300 --output <new-directory>`.
Plot/audit using `plot_trp_convergence.py <directory>`; separate objective
check: `trp_certificate_gradient.py`. Results, full packings, plot, source
snapshots and detailed protocol: `experiments/trp20_convergence_300s/REPORT.md`.

## Exact Benders on EP-60 without rotations

A 300-second, four-worker exact run on `ep3-60-U-R-90` started from the
strictly verified 522,608 dynamics incumbent (44 boxes). The master reduced
the upper bound from the trivial revenue sum 633,223 to 604,852, narrowing
the solver gap `(UB-LB)/LB` from 21.1660% to 15.7372%. Four packing-oracle
attempts exhausted approximately 30, 60, 120, and 89 seconds without resolving
feasibility. No geometry cuts or incumbent improvements resulted. Final
status: TIME_LIMIT, not OPTIMAL.

The reduction is from the volume-constrained master, which is unchanged by
the rotation flag; it is not evidence that disabling rotations tightened the
bound. The independently calculated fractional volume upper bound is
604,879.967742 (604,879 after integer rounding down). No matched
rotation-enabled run was performed. Unlike BL40, this instance did not yield
an immediate exact certificate.

Reproduce with `benchmark_ep60_benders_fixed.py --seconds 300 --output
<new-directory>`. Saved source hashes, full feasible result, bound history,
independent geometry audit, and report are in
`experiments/ep60_benders_no_rotations_300s/`. The rotation-enabled instance
BKS was not changed.

## BL40 comparison against the certified optimum (300 seconds, four seeds)

The same three pipelines as TRP20 were run on BL40 with fixed input
orientations, four seeds, 20 candidates per seed, and 300 seconds per run.
Four processes share the Metal GPU. All start from fresh random candidates;
no BKS or certificate positions initialize search. Zero force clearance and
near-integer extraction snapping remain as in TRP20.

| Method | Seed revenues | Mean run-best | Best | Best gap to 45,331 |
|---|---|---:|---:|---:|
| Adam | 28300, 26672, 27669, 27041 | 27420.50 | 28300 | 37.57% |
| Binary SA | 36504, 37705, 38958, 37526 | 37673.25 | 38958 | 14.06% |
| Compression–release | 33265, 37361, 37032, 35384 | 35760.50 | 37361 | 17.58% |

None of the 12 runs reached the known optimum. This reverses the heuristic
ranking on TRP20: binary SA is better than dynamics on BL40 within this budget.
The final-minute increase in mean run-best revenue was 4.25 for Adam, 5.75 for
SA, and 297.25 for dynamics. Dynamics population means increased by 154–429
in the last minute, so its slower tail had not stopped.

Adam's raw feasible archives equal its reported scores. All SA scores require
the existing deletion extraction; no sampled raw whole selection was feasible.
Dynamics requires whole-selection feasibility. All 88 saved winners/archives
passed independent strict geometry, fixed-orientation, and revenue checks.
One GPU/CPU feasibility disagreement was rejected during dynamics seed 2.

For context, the separate fixed-orientation Benders run solved and proved
45,331 in 0.614 seconds with four workers. That is one exact run, not a
four-seed timing average. Its certificate was never fed into the heuristics.

A separate gradient diagnostic at that certified layout reproduced the
contact-surrogate problem: all 40 initial inclusion derivatives favor reducing
inclusion; two still do at the final settings. Independent scalar derivatives
were cross-checked against actual MLX gradients (absolute difference below
1e-5). This finding concerns that layout and is not a complete causal account
of random-start search failure.

Reproduce: `trp_convergence.py --seconds 300 --instance instances/BL40.json
--optimum 45331 --label BL40 --output <new-directory>`. Audit and plot with
`plot_certified_convergence.py <directory>`. Full plot, protocol, histories,
winning coordinates, snapshots and checks: `experiments/BL40_convergence_300s/`.

## BL40 longer-budget comparison (1,800 seconds, four seeds)

The completed twelve-run comparison retained four seeds, 20 candidates, fixed
orientations and four shared-GPU workers. These were fresh starts with each
method's schedule stretched to 1,800 seconds, not continuations of the 300s
incumbents. Thus individual long-run outcomes may be worse.

| Method | 300s mean run-best | 1800s mean run-best | 300s best | 1800s best | 1800s best gap to 45,331 |
|---|---:|---:|---:|---:|---:|
| Adam | 27420.50 | 27090.50 | 28300 | 27905 | 38.44% |
| Binary SA | 37673.25 | 38884.00 | 38958 | 39049 | 13.86% |
| Compression–release | 35760.50 | 36481.75 | 37361 | 37265 | 17.79% |

No run reached the certified optimum. Mean changes versus the shorter runs
were -330 for Adam, +1210.75 for SA and +721.25 for dynamics. SA's four
incumbents stopped improving after 350–410 seconds. During the final five
minutes, mean run-best gains were zero for Adam and SA and 45.25 for dynamics.
Dynamics population means gained 11.55–141.10 in that window, indicating
a small remaining tail rather than complete convergence. Extra time alone
did not substantially close the optimality gap under these configurations.

All 88 saved winners/archives passed independent strict geometry, fixed
orientation, revenue and source-hash checks. SA still relies on deletion
extraction; its raw feasible archive scores were zero in all seeds. The
optimal BL40 BKS was not changed.

Reports and plots: `experiments/BL40_convergence_1800s/REPORT.md`,
`BUDGET_COMPARISON.md`, `convergence.png`, and `budget_comparison.png`.

## BL40 forced-all-40 overlap diagnostic (2026-10-13)

All 40 boxes remained active with input orientations fixed; no inclusion
variables, selection changes, deletion, or rollback of live geometry. Four
seeds each contained five candidates at Gaussian coordinate noise sigma 0.1,
1, and 5 around the verified tiling, plus five uniform random candidates.
Noise was clipped to wall bounds; no attraction to the known positions was
used during motion. Each seed ran for 300 seconds on the shared GPU.

The schedule was 60s pure settling, 180s repeated compression/reversal/kick/
release, and 60s final pure settling. Unlike insertion experiments, state and
velocity persist across episodes. The force uses squared minimum-translation
penetration energy; actual pairwise intersection volume is independently
measured and used for the output archive. Successful candidates freeze.

| Start | Strictly feasible / 20 | Initial median overlap | Median best overlap |
|---|---:|---:|---:|
| Known tiling + sigma 0.1 | 20/20 | 605.70 | 0 |
| Known tiling + sigma 1 | 1/20 | 5563.39 | 1028.50 |
| Known tiling + sigma 5 | 0/20 | 15262.27 | 4260.56 |
| Uniform random | 0/20 | 27150.95 | 8428.16 |

Overlap is a sum of pairwise intersection volumes, not a union volume. All
80 archived geometries were independently audited; all 21 feasible packings
contain every box and achieve 45,331. As in earlier tests, coordinates within
1e-4 of an integer may snap during extraction, followed by exact separation
and wall checks. Snapped geometry is not fed back into motion; raw residual
roundoff can therefore remain in frozen successful simulation states.

All successes occurred in the first settling phase. Compression/shaking
improved distant starts but did not yield further feasibility; for sigma 1,
it worsened the current median overlap while the better pre-shaking archive
was preserved. The final settling phase retained positive overlaps for the
failed groups. This supports a limited local recovery region around the known
tiling and a geometry/force-search bottleneck beyond the selection policy;
it does not prove that longer or differently configured dynamics cannot work.

Results, full archives, feasible coordinates, independent audit and plots:
`experiments/BL40_all_boxes_300s/REPORT.md`. Reproduce with
`bl40_all_boxes.py --seconds 300 --output <new-directory>`; audit/plot with
`plot_bl40_all_boxes.py <directory>`.

### BL40 separation-relation SA (2026-10-14)

Tested all 40 fixed-orientation boxes using one directed axis separation per
pair and three DAG longest-path coordinate reconstructions. Four parallel CPU
workers, seeds 1–4, 20 random-start candidates each, 300 seconds per seed.
85% of single-relation proposals target an overfull critical path; cyclic
proposals are rejected. Objective: squared relative extent excess, with a tiny
extent tie-break. No packing oracle, deletion or certificate warm start; the
known tiling is used only in reconstruction validation.

No candidate succeeded (0/80). Best required extents by seed were [60,38,30],
[55,33,37], [61,33,37], [54,37,35], against [50,30,30]. Best excess scores were
0.111111, 0.074444, 0.112844, 0.088622. Roughly 547k–605k proposals per seed;
about 4% rejected for cycles. Neither median nor best archive score improved
in the last minute. Independent audit confirmed all 80 layouts have pairwise
separation and satisfy their saved relations, but violate container bounds.
They do not earn the nominal 45,331 revenue.

Previous force random starts also had no success (0/20), but candidate count,
objective and CPU/GPU resources differ, so this is not a matched speed or score
comparison. Single-pair relation changes also plateau: coordinated changes are
a next hypothesis, not an established improvement. Optimal BL40 BKS unchanged.
Code: `bl40_relations.py`; audit/plot: `plot_bl40_relations.py`.
Results: `experiments/BL40_relations_300s/REPORT.md` and `convergence.png`.

### BL40 coordinated relation moves (2026-10-14)

Follow-up used the same initial populations, objective, temperature schedule,
four parallel CPU workers, 20 candidates/seed and 300 seconds/seed. Move mixture:
50% original single relation, 35% relocate one box and reassign all incident
relations, 15% relocate 2–4 boxes selected from overfull critical paths and jointly
reassign their incident relations. No certificate initialization or packing oracle.

| Seed | Single-pair best excess | Coordinated best excess | Required extents |
|---|---:|---:|---|
| 1 | 0.111111 | 0.020489 | [52,34,31] |
| 2 | 0.074444 | 0.033822 | [52,32,35] |
| 3 | 0.112844 | 0.025156 | [57,32,31] |
| 4 | 0.088622 | 0.013600 | [53,33,30] |

All 80 candidates remain infeasible against [50,30,30]. The best squared relative
extent-excess score fell by 81.7% versus the best single-pair run; this is not a
revenue-gap reduction. All seeds improved both best and median archive scores
relative to their baseline. Seeds 1 and 3 still improved their best score in the
last minute; median scores improved in seeds 1 and 4. Around 241k–245k proposals
per seed, fewer than baseline due to more expensive proposals.

One-box moves changed 19.72 relations on average, accepted 8.96%, and generated
2,601 strict archive improvements across runs. Group moves changed 58.66 relations
on average, accepted 0.57%, and generated 313 archive improvements. Acceptance
includes neutral proposals. Counts support useful coordinated movement but do
not isolate the causal contribution of each move type without an ablation.
Independent audit passed all saved relations, pairwise separation, extents and
wall checks; no archive fits. The known optimal BKS remains unchanged.

Code: `bl40_relations_block.py`; analysis: `plot_bl40_relations_block.py`.
Results: `experiments/BL40_relations_block_300s/REPORT.md`, `comparison.png`.

### BL40 best-of-eight reinsertion, 600 seconds (2026-10-14)

Tested four parallel seeds, 20 candidates each, with the same random initial
populations and objective. Fresh runs with cooling stretched to 600 seconds;
not resumed from the previous 300-second runs. Move mixture: 25% single-pair,
75% one-box reinsertion. Reinsertion compacts the other 39 boxes using their
unchanged relations, tries eight wall/face/random targets and selects the best
before Metropolis acceptance. No group moves, exact oracle, rotations or
certificate initialization. Source: `bl40_relations_reinsert.py`.

| Seed | Previous block best (300s) | Reinsertion ~300s | Reinsertion 600s | Required extents |
|---|---:|---:|---:|---|
| 1 | 0.020489 | 0.042178 | 0.026711 | [58,30,31] |
| 2 | 0.033822 | 0.036844 | 0.029378 | [52,30,35] |
| 3 | 0.025156 | 0.019600 | 0.019600 | [57,30,30] |
| 4 | 0.013600 | 0.030489 | 0.030489 | [52,31,35] |

No feasible packing (0/80); target [50,30,30]. All archives independently audited
for pair separation, saved relations, extents and wall bounds. Best overall
score 0.0196 is worse than previous 0.0136 despite twice the time. Two seed-best
scores improve and two worsen versus baseline; final population medians also
improve in two seeds and worsen in two. No seed improved its best in the last
minute; only seed 2 improved its median (0.00222222).

61,719–65,959 outer proposals per seed. Across all seeds: 192,082 reinsertion
proposals, 1,728,738 associated graph evaluations, 49.87% acceptance, 4,556 strict
archive improvements. Chosen reinsertion proposals changed 7.51 relations on
average versus 19.72 for previous random one-box moves. Acceptance includes
neutral/unchanged proposals. Higher acceptance does not establish better search;
best-of-eight may favor conservative changes, but this is a hypothesis rather
than an isolated causal result. Move mixture, cost and cooling schedule changed,
so this is not a clean single-factor ablation. No evidence here to favor longer
runs of this implementation over the previous cheaper block-move search.

Report and plots: `experiments/BL40_relations_reinsert_600s/REPORT.md`,
`comparison.png`. Analysis: `plot_bl40_relations_reinsert.py`. Optimal BKS unchanged.

### BL40 cheaper block moves, 1800 seconds (2026-10-14)

Completed four parallel CPU runs, seeds 1–4, 20 candidates each, 1800 seconds
per seed. Same initial populations and move mixture as the 300-second block
experiment (50% single-pair, 35% one-box, 15% groups of 2–4). Fresh runs with
cooling stretched over 1800 seconds, not continuations of saved archives.

| Seed | Best 300s → 1800s | Median 300s → 1800s | Best required extents |
|---|---|---|---|
| 1 | 0.020489 → 0.006044 | 0.096756 → 0.029000 | [52,32,30] |
| 2 | 0.033822 → 0.004711 | 0.091889 → 0.042800 | [53,31,30] |
| 3 | 0.025156 → 0.017778 | 0.073778 → 0.034111 | [50,30,34] |
| 4 | 0.013600 → 0.006044 | 0.080200 → 0.030644 | [52,32,30] |

All seeds improve both best and median squared relative extent-excess scores.
Best overall excess falls 65.36%, but 0/80 packings are feasible in [50,30,30].
These positive scores are not revenue gaps; nominal all-box revenue 45,331 is
not earned. Independent audit passed all 80 archives' separation, saved
relations, extents and feasibility classifications. BKS SHA-256 unchanged.

During the final five minutes, seeds 2 and 4 improve their best scores by
0.00133333 and 0.0084; seeds 1 and 3 do not. All four median archive scores
remain flat. Thus more time allowed substantial improvements and occasional
late escapes, but broad population progress had flattened; no evidence that
feasibility is imminent or that unlimited runtime will solve the problem.
Approximately 5.52–5.62 million proposals per seed. No further experiment started.

Artifacts: `experiments/BL40_relations_block_1800s/REPORT.md`, `summary.json`,
`comparison.png`, `completion.json`. Launcher: `run_bl40_relations_long.py`;
analysis: `plot_bl40_relations_long.py`.

### BL40 population size and cooperation (2026-10-14)

Completed 12 fresh runs: independent20, independent80, cooperative80, each with
four seeds and 300 wall seconds/run, four CPU workers at a time. Mode order
rotates across seeds. Actual aggregate CPU seconds were 944.17, 955.43, 951.31,
respectively (within 1.2%). Same local block moves, objective and cooling; shared
initial populations (first 20 match, both 80-candidate arms identical). Search RNG
is separately seeded, so the fresh 20-candidate baseline supersedes historical
runs for this comparison.

| Arm | Mean seed-best excess | Best overall | Mean seed-median excess | Feasible |
|---|---:|---:|---:|---:|
| independent20 | 0.030378 | 0.019378 | 0.082133 | 0/80 |
| independent80 | 0.038911 | 0.031156 | 0.123906 | 0/320 |
| cooperative80 | 0.036667 | 0.017511 | 0.126744 | 0/320 |

Cooperation protects 16 independent explorers; other candidates attempt donor
transfers on 10% of proposals. Six diverse elites are chosen from the best 16
archives; compact spatial groups of 3–8 boxes transfer internal relations and
rebuild group-to-rest relations. No separate repair optimization. Transfer
statistics: 158,258 proposals, 4,850 accepted (3.06%), 438 strict archive
improvements (0.277% of attempts), no cycles. Neutral moves count as accepted.
Final mean sampled relation diversity: 0.7096, 0.7115, 0.7016: little evidence
of population collapse under this metric.

At this fixed budget, increasing population alone worsened both mean seed-best
and mean seed-median. Cooperation modestly improved mean seed-best relative to
independent80 but slightly worsened its mean median; it did not beat independent20
on either aggregate. It produced the best individual layout of this comparison,
requiring [54,33,31] versus [50,30,30], still infeasible. Four seeds do not establish
statistical superiority or disprove the value of better group-transfer methods.

Last-minute best-score improvements occurred in 0/4 independent20, 1/4 independent80,
1/4 cooperative80 runs. Median improvements occurred in 1/4, 4/4, 3/4 respectively.
Larger populations were still improving broadly but remained behind; distributing
fixed work across more candidates is a plausible explanation, not proven causality.
All 720 archives independently audited for separation, relations, extents and
feasibility; source hashes and initialization matching verified. Optimal BKS hash
unchanged. Positive extent-excess scores are not revenue gaps. No further runs.

Artifacts: `experiments/BL40_cooperation_300s/REPORT.md`, `summary.json`,
`comparison.png`, `completion.json`. Code: `bl40_relations_coop.py`,
`plot_bl40_cooperation.py`, `run_bl40_cooperation.py`.

### BL40 recipient-aware group selection, population 20 (2026-10-14)

Completed 12 runs, four seeds per arm, 300 wall seconds/run, four concurrent CPU
workers. All arms population 20 and identical initial populations. Compared
independent20, compact20 (original bounding-box-density group selection) and
targeted20 (recipient overfull-chain anchored groups, grown by donor surface
proximity, ranked by overflow-weighted recipient span reduction plus compactness).
Both cooperation arms protect four explorers and share transfer frequency,
elite selection, translation, external-relation reconstruction and acceptance.
No certificate initialization, exact repair, rotation or box deletion.

| Arm | Mean seed-best | Best overall | Mean seed-median | Feasible |
|---|---:|---:|---:|---:|
| independent20 | 0.021211 | 0.009156 | 0.075383 | 0/80 |
| compact20 | 0.033989 | 0.030489 | 0.091061 | 0/80 |
| targeted20 | 0.037700 | 0.030489 | 0.087772 | 0/80 |

Scores are squared relative extent excess, not revenue gaps. Best independent
layout needs [53,31,32] against [50,30,30]. No archive is feasible. Targeted
selection slightly improves mean median versus compact selection, but worsens
mean best; independent search beats both aggregate metrics. Four seeds provide
exploratory evidence rather than proof of universal superiority.

Crucial diagnostic: compact20 has 1,423 empty-group and 1,424 unchanged attempts
out of 115,570 transfers; targeted20 has 35,697 empty/unchanged out of 93,298
(38.26%). After excluding unchanged proposals, compact accepts 755/114,146
(0.661%) and targeted accepts 154/57,601 (0.267%). Raw accepted counts include
no-ops and must not be interpreted as successful transfers. Strict archive
improvements: 108 compact, 54 targeted. Targeting critical boxes often leaves
no sampled donor group whose spans fit the container; even actual changed
transfers rarely help under current integration. The span proxy does not ensure
reduced global critical paths; boundary compatibility remains a hypothesis.

Aggregate CPU seconds: independent 941.76, compact 946.86, targeted 936.77
(within 1.1%). Proposals: 1,592,330 / 1,449,014 / 1,163,520. Targeted selection
also costs throughput (19.7% fewer proposals than compact). Final-minute best
improvements occur in 2/4, 1/4, 0/4 runs; median improvements in 3/4, 1/4, 2/4.
Diversity remains comparable (0.7064 / 0.7047 / 0.7172). No evidence here to
adopt the revised selector at this budget. If revisited, feasible group growth
and recipient boundary compatibility need attention, not just donor compactness.

All 240 saved layouts independently audited for pair separation, saved relations,
extents and wall-feasibility classification. Source hashes and initial populations
checked; optimal BKS hash unchanged. No further experiment started.
Artifacts: `experiments/BL40_groups20_300s/REPORT.md`, `summary.json`,
`comparison.png`, `completion.json`. Code: `bl40_groups20.py`,
`plot_bl40_groups20.py`, `run_bl40_groups20.py`.

### BL40 group boundary compatibility diagnostic (2026-10-14)

Sampled 800 transfers from frozen final compact20/targeted20 archives (100 per
seed per selector), yielding 396 compact and 307 targeted nonempty groups.
This is a paired diagnostic, not a search benchmark or equal-time comparison.
Held donor group internal relations and recipient outside-to-outside relations
fixed. Compared original transfer, retaining old recipient boundary relations,
and original plus 16 alternative boundary placements (corners, recipient group
origin and face-coordinate combinations). Independently audited 703 best layouts.

| Diagnostic | Compact (396 groups) | Targeted (307 groups) |
|---|---:|---:|
| Old boundary with donor internals creates cycle | 327 | 237 |
| Alternative boundary beats original transfer | 367 | 264 |
| Original transfer beats recipient excess | 0 | 0 |
| Alternative boundary beats recipient excess | 1 | 0 |
| Feasible | 0 | 0 |
| Even removing all boundary edges leaves excess | 396 | 307 |
| Relaxation already prevents strict excess improvement | 291 | 131 |

Crucial stronger check: all 703 fixed outside-group relation sets alone exceed
the container, verified separately in remainder_check.json. Thus no boundary
choice can make these particular transfers feasible without also changing
relations among the remaining boxes. This is a conditional infeasibility result,
not a claim that any BL40 instance or these groups are inherently infeasible.
The remaining-layout graph may contain several overfull paths, so simply
anchoring a group on one critical path is insufficient for one-step feasibility.

Boundary placement clearly matters (most original transfers become less bad),
but only one beats its recipient: score 0.131111 → 0.125556, extents [55,32,40],
still infeasible. Group span/compactness alone is a poor proxy for recipient
integration on these sampled archived states. A next approach would need to
release obstructing relations beyond the group, or choose groups intersecting
all residual overfull paths; neither has been tested here. Finite placement
sampling does not rule out untested boundaries improving the score. Final
archives differ from live states, so counts are not online acceptance estimates.

Artifacts: `experiments/BL40_boundary_diagnostic/REPORT.md`, `summary.json`,
`records.json`, `winners.json`, `boundary_comparison.png`, `remainder_check.json`.
Code: `bl40_boundary_diagnostic.py`. BKS hash unchanged; no long run started.

### BL40 outside-group repair, population 20 (2026-10-15)

Completed 12 fresh runs, four seeds per arm, 300 wall seconds/run, population20,
four concurrent workers. Same initial populations, local block moves and cooling.
Released20 uses compact20's donor group selector and transfer, then up to 32
critical-path relation proposals outside frozen donor internals, favoring
outside-to-outside edges. Short Metropolis repair returns its best state; all
repair work counts against budget. No constraints permanently removed, exact
oracle, certificate initialization, rotations or box deletion.

| Arm | Mean seed-best | Best overall | Mean seed-median | Feasible |
|---|---:|---:|---:|---:|
| independent20 | 0.028378 | 0.020489 | 0.076106 | 0/80 |
| compact20 | 0.025611 | 0.020711 | 0.077439 | 0/80 |
| released20 | 0.032478 | 0.019378 | 0.090228 | 0/80 |

Repair produced the best individual layout ([52,34,30] versus [50,30,30]), but
worsened both aggregate metrics compared with either baseline. Positive extent
excess is infeasible, not a revenue gap. Four seeds are exploratory evidence.

Repair improves 80,314/82,086 initial transfers (97.84%), but that is improvement
over a potentially damaging transfer, not necessarily over its recipient.
Excluding unchanged proposals, transfer acceptance rises from 1,131/227,881
(0.496%) to 1,656/82,085 (2.017%). Strict archive improvements attributable to
accepted transfer proposals rise from 94 to 556. Thus modifying outside relations
helps integration, but did not pay for its computational cost in these runs.

Aggregate CPU seconds independent/compact/released: 961.16 / 964.93 / 960.83.
Outer proposals: 3,192,162 / 2,891,249 / 1,044,903. Repair adds 2,626,713 graph
evaluations, with 526,464 outside-to-outside and 161,685 boundary relation changes
in returned repair candidates. Outer proposals fall about 64% versus compact.
Final-minute best improvements: 1/4, 2/4, 1/4; median improvements: 0/4, 0/4,
3/4 respectively. Diversity remains similar (~0.70). Repair-only without donor
transfer would be needed to isolate cooperative value from extra local search;
no such ablation or further experiment started.

Independent audit passed all 240 archive geometries, relations, extents and
feasibility classifications. Matching initialization and source hashes checked;
optimal BKS hash unchanged. Artifacts: `experiments/BL40_release20_300s/REPORT.md`,
`summary.json`, `comparison.png`, `completion.json`. Code: `bl40_release20.py`,
`plot_bl40_release20.py`, `run_bl40_release20.py`.

### Revenue extraction from relation-search archives (2026-10-15)

Evaluated all 240 archives from the latest outside-group repair comparison and
80 from the earlier 1800-second block-move reference. Strict extraction removes
every box crossing a wall and keeps all contained boxes at saved coordinates.
No clipping, translation, repositioning, rotation, reinsertion or new search.
All positive revenues imply this is the maximum retained revenue for these
fixed coordinates, not for arbitrary repositioning. All 320 extracted packings
independently audited for wall containment and non-overlap. Per-seed winners
saved with IDs, positions, dimensions and revenue. Original BKS unchanged.

| Method | Mean seed-best revenue | Best revenue | Best gap | Best box count |
|---|---:|---:|---:|---:|
| Independent, 300s | 31560.75 | 37599 | 17.06% | 33 |
| Original transfer, 300s | 32073.75 | 35046 | 22.69% | 28 |
| Transfer + repair, 300s | 26365.25 | 32634 | 28.01% | 32 |
| Block moves, 1800s reference | 34257.00 | 39805 | 12.19% | 33 |

These are post-hoc results ranked across each seed's 20 saved best geometric
archives. Final live coordinates and complete trajectory packings were not
saved, so these are not all-time best feasible revenues or terminal live-state
measurements. The 1800s reference has a different budget and stretched cooling.

Geometric score and extracted revenue differ strongly: e.g. the independent
seed4 minimum-excess archive extracts only 12,916, while another archive yields
37,599. Box40 has revenue13,728 and is dropped in 71/80 independent,70/80 compact,
74/80 repaired,70/80 long-reference archives. Thus small wall protrusions can
cause large revenue loss; minimizing unweighted dimension excess does not
optimize feasible revenue. Global translation or compaction after dropping
could improve extraction, but neither was performed here.

Artifacts: `experiments/BL40_release20_revenue/REPORT.md`, `summary.json`,
`feasible_packings.json`, `revenue_comparison.png`, `verification.json`.
Reproduction: `evaluate_bl40_revenue.py` (creates a new output directory).

### Gradient-guided discrete moves (2026-10-19)

Completed random20 versus guided20, four seeds each, population20,300 wall seconds
per run,four workers. Identical starts, discrete extent objective, cooling and
acceptance. Guided arm replaces half the 35% one-box proposals (~17.5% overall)
with gradient-norm box selection, negative-gradient direction and projected line
search including face contacts. All inclusion variables remain fixed; this is
proposal guidance, not continuous inclusion. Analytic smooth overlap/wall gradient
passed finite differences (max error9.6e-12); local energy and geometry checks passed.

| Arm | Mean seed-best excess | Best excess | Mean seed-median | Mean seed-best extracted revenue | Best extracted revenue |
|---|---:|---:|---:|---:|---:|
| Random | 0.018467 | 0.006044 | 0.062939 | 27976.25 | 36766 |
| Guided | 0.019522 | 0.012489 | 0.070011 | 31911.00 | 38432 |

No all40 feasibility in either arm (0/80 each). Guided excess beats random in
2/4 seeds, worsens in2/4; extracted revenue also improves in2/4. Mean extracted
revenue increases about14.1%, but geometry aggregate scores worsen. This is a
mixed four-seed result, not established superiority. Extraction removes wall
crossers from saved best geometric archives; it is not optimized search revenue.

CPU totals random/guided1167.09/1166.73seconds; proposals4,452,855/3,269,309
(26.6% fewer with guidance). Guided arm gradient proposals571,883, unchanged
313,939 (54.9%), accepted457,173, strict archive improvements657. Excluding
unchanged, acceptance55.53% versus7.27% for random-box moves in the same arm.
Those random-box proposals produced1499 archive improvements from572,173
proposals. High gradient acceptance therefore does not imply stronger progress:
many moves are unchanged or accepted without new records. Per actual changed
proposal, record-improvement rates are similar (~0.255% gradient/~0.263% random).

Last-minute best improvements in2/4 seeds in both arms; median improvements2/4
random and1/4 guided. All160 archives audited; source hashes/initialization
checked, extracted packings saved, BKS hash unchanged. This tests one surrogate
and proposal policy, changing box choice,direction,length together. It does not
settle gradients generally; no new experiments launched.
Artifacts: `experiments/BL40_gradient_moves_300s/REPORT.md`, `summary.json`,
`comparison.png`, `revenue_packings.json`, `completion.json`.

## Comprehensive fixed-orientation solver comparison (2026-10-20, completed)

Added a common `allow_rotations=False` API/instance policy and GUI checkbox for
all standard solver families and constructors, including native C and MLX.
Fixed orientation is enforced during construction/proposals/repair and checked
in solution validation. Historical layer packers also needed a geometry/ID
pair-swap correction; fixed-dimension shape-cache keys prevent reusing patterns
for boxes that are only equivalent under rotation.

The authorized benchmark uses BL40, four seeds, 300 seconds per run, four
concurrent workers, and 20 candidates wherever the algorithm has a population.
It includes 17 available solver configurations plus 14 one-shot constructive
baselines. Gurobi is unavailable because `gurobipy` is not installed. Historical
Hybrid reduces to a single C-GA subproblem on this one-truck instance; its local
call receives the budget minus two seconds for setup/finalization. Other search
parameters retain defaults, with large iteration caps to allow the time limit
to govern. CPU workers are single-threaded; GPU runs share Metal. Only audited
feasible incumbents published within the wall budget count. No BKS warm start;
the certified optimum 45,331 is preserved. Earlier continuous/relation results
are historical references, not rerun arms.

Artifacts: `experiments/BL40_all_methods_no_rotations_300s/` (manifest, per-seed
checkpoints/logs, constructor packings, source snapshot; final REPORT.md,
summary.json and comparison.png generated automatically). All 68 runs finished;
64 provide scored method results. All 124 saved packings (including four empty
hybrid fallbacks and 56 constructor results) passed the independent geometry
audit. The BKS and all original source-snapshot hashes match the manifest.

| Method | Best revenue | Mean revenue | Mean gap | Optimal seeds |
|---|---:|---:|---:|---:|
| integrated | 45,331 | 45,331.00 | 0.00% | 4/4 |
| persistent | 45,331 | 45,331.00 | 0.00% | 4/4 |
| cooperative_persistent | 45,331 | 45,331.00 | 0.00% | 4/4 |
| sandwich | 45,331 | 45,331.00 | 0.00% | 4/4 |
| ghost_sandwich | 45,331 | 45,331.00 | 0.00% | 4/4 |
| exact_benders | 45,331 | 45,331.00 | 0.00% | 4/4 |
| vlsi_sa | 45,271 | 45,234.50 | 0.21% | 0/4 |
| anchor_sa | 45,135 | 44,794.25 | 1.18% | 0/4 |
| historical_ga | 44,316 | 44,241.25 | 2.40% | 0/4 |
| tabu | 43,636 | 42,377.75 | 6.51% | 0/4 |
| force_box | 32,583 | 32,246.50 | 28.86% | 0/4 |
| force_packing | 31,695 | 31,374.50 | 30.79% | 0/4 |
| genetic | 33,362 | 29,979.50 | 33.87% | 0/4 |
| sa_mlx | 30,576 | 29,912.50 | 34.01% | 0/4 |
| sa_native | 29,996 | 29,153.25 | 35.69% | 0/4 |
| mlx_ga | 17,702 | 16,601.50 | 63.38% | 0/4 |

Integrated reached the optimum in 0.14–1.66s across seeds; Exact Benders
finished in 1.59–2.42s wall time (mean 1.8 CPU seconds). Other optimal methods
reached it by 73.21s. Their final-minute gains are consequently zero. Mean
last-minute gains were VLSI +66.25, Anchor +25.75, historical GA +63, Tabu
+175.75, force-box +0, force-packing +496.75, GA +5.5, native SA +111,
MLX SA +429.25, and MLX GA +823.25. Late progress in weaker methods did not
close the substantial gap. CPU-based heuristics consumed roughly 265–291
CPU seconds/run; GPU variants used 111–242 host CPU seconds (GPU execution
is not included in that measurement). Best one-shot constructor: VLSI greedy
profit, 42,914 (5.33% gap), about 0.007s per call.

Historical Hybrid is unscored: its local GA uses CPU-clock timing, so 298 CPU
seconds exceeded the 300-second wall budget under contention. No local
incumbent was forwarded before the first outer callback, which arrived after
the wall deadline in all four seeds. The empty fallback is not a meaningful
algorithmic performance estimate. Mean CPU was 290.5s; no late solution was
credited and no additional experiments were launched. Gurobi remains unavailable.
The analysis was revised to exclude these four fallback-only runs from the
ranking; raw results and original source snapshots remain unchanged, with the
revised analysis script and explanation saved separately in analysis_revision/.
These four-seed results favor the structural packing methods on BL40, not a
universal claim about continuous or gradient methods. Earlier Adam, binary-SA
and compression–release figures remain historical comparisons with different
initialization and schedules.


## EP-60 comprehensive fixed-orientation comparison (2026-10-20–21, completed)

Authorized repeat of the BL40 comparison on `ep3-60-U-R-90`: 900 wall seconds
per run, seeds 1–4, population 20 where applicable, four concurrent workers,
17 available solver configurations and 14 attempted one-shot constructors.
Gurobi remains unavailable. Fresh starts, no BKS warm starts or modifications.
The fractional-volume upper bound is 604,880; it is not a certified optimum.
Revenue and gaps to that bound will be reported, separately from the stored
rotation-enabled BKS. Initialization is charged to the budget, Python imports
are excluded, and only audited within-budget publications count.

Two routine corrections relative to the BL40 run: pure single-bin Historical
Hybrid now forwards its local C-GA progress so within-budget incumbents are
captured; historical HEUR1/2 now use the same widened volume sentinel in both
initialization and the acceptance check. HEUR3 failed EP-60's non-overlap check
in preflight and will be recorded as an invalid constructor, never scored as
feasible. These changes do not alter the saved BL40 results. Constructor errors
are recorded separately so they cannot abort the timed comparison.

Artifacts: `experiments/EP60_all_methods_no_rotations_900s/`; runner
`benchmark_ep60_no_rotations.py`, final audit/report `plot_ep60_no_rotations.py`.
Completed 68/68 timed runs, zero failures, 120 audited saved packings.
Instance/BKS/source hashes verified; monitor removed after final review.

| EP-60 method | Best revenue | Mean revenue | Mean gap to 604,880 UB |
|---|---:|---:|---:|
| anchor_sa | 536,572 | 532,264.50 | 12.00% |
| persistent | 534,575 | 530,130.00 | 12.36% |
| cooperative_persistent | 531,388 | 530,039.25 | 12.37% |
| sandwich | 527,903 | 526,673.25 | 12.93% |
| integrated | 527,327 | 524,189.00 | 13.34% |
| ghost_sandwich | 522,072 | 520,341.75 | 13.98% |
| vlsi_sa | 509,732 | 507,115.50 | 16.16% |
| tabu | 473,292 | 462,628.00 | 23.52% |
| historical_ga | 461,035 | 458,652.25 | 24.17% |
| historical_hybrid | 461,035 | 458,442.00 | 24.21% |
| genetic | 312,923 | 291,649.75 | 51.78% |
| force_box | 257,591 | 253,031.25 | 58.17% |
| force_packing | 258,286 | 248,073.50 | 58.99% |
| sa_mlx | 239,970 | 225,609.00 | 62.70% |
| sa_native | 213,737 | 209,876.50 | 65.30% |
| mlx_ga | 84,715 | 75,577.75 | 87.51% |
| exact_benders | 0 | 0.00 | 100.00% |


### EP-60 interpretation and limitations

All 68 runs completed without solver exceptions. All 120 stored packings
(68 timed results and 52 valid constructor results) passed the scalar audit.
Instance, BKS and all manifest-listed source-snapshot hashes were verified.
Historical HEUR3 was rejected in all four constructor calls, leaving 13 valid
constructor methods. No BKS was changed and no additional runs were started.

Anchor-Repair SA was best by both maximum and mean revenue: 536,572 and
532,264.50. Its four seeds ranged from 527,513 to 536,572. Persistent Search
ranged from 526,581 to 534,575; Cooperative Persistent from 527,705 to 531,388.
Their means, 530,130 and 530,039.25, are almost tied. Four seeds do not establish
a reliable general ranking among these leading methods.

All four cold-start Exact Benders runs ended STOPPED at the external deadline,
with an upper bound of 604,852 and only the empty feasible incumbent. Unlike
BL40, this exact search did not find a nonempty packing without a warm start.
Zero here describes this cold-start configuration, not the instance optimum.
Combining the best audited packing with its bound gives
536,572 <= optimum <= 604,852 (11.29% bound-relative gap). The main table retains
the predeclared common fractional-volume bound of 604,880. Neither bound is a
certified optimum; the rotation-enabled BKS is not a comparison target.

During the final 180 seconds, mean revenue gains were zero for Anchor-Repair
and Integrated, 76.25 for Persistent, 1,127 for Cooperative Persistent, 624 for
Sandwich, 428 for Ghost Sandwich, and 1,178.75 for VLSI SA. Thus some leading
methods still improved, but the winning Anchor-Repair runs had plateaued.

Reported solver elapsed times were about 899.95–913.32 seconds; publications
after 900 seconds were excluded even when shutdown ran longer. These durations
use the guest's monotonic clock. The overnight run had long pauses consistent
with host sleep or VM suspension, so they are not uninterrupted calendar-wall
time. The exact cause was not established. Most CPU heuristic arms used
829–891 CPU seconds/run, but VLSI used 549, Historical GA 645, Historical Hybrid
762 and Exact Benders 628. GPU arms used 186–761 host CPU seconds, excluding GPU
execution. Unequal actual compute and suspension history limit strict speed
comparisons; per-seed figures are preserved in final_review.json.

Best one-shot constructor: Historical HEUR2, revenue 489,891, about 0.34 seconds.
All methods started fresh, with no BKS warm start, four concurrent workers,
one CPU worker per run, shared Metal GPU, and population20 where applicable.
Historical Hybrid is structurally redundant with Historical GA on one truck;
its local seed is offset by one, so three local seeds overlap across these arms.
Their agreement should not be interpreted as independent corroboration.

## EP-60 rotations and VLSI cooling comparison (2026-10-21, completed)

Authorized rotation-enabled repeat restricted to Anchor-Repair SA, Persistent,
Sandwich and VLSI SA, plus a VLSI faster-cooling ablation. All five arms use
900 seconds/run, seeds1–4, population20 where applicable, four concurrent CPU
workers, fresh starts and no BKS warm starts. The stored BKS is preserved.
No constructors or unrelated methods are rerun. The fractional-volume bound
604,880 remains a bound, not a certified optimum.

The earlier fixed-orientation VLSI runs completed437–446 population sweeps.
Default cooling0.9995 left about80% of the initial temperature, so excessive
cooling was not supported by those runs. Following the user's correction,
the ablation uses0.995 (ten times the per-sweep decrement) rather than a slower
schedule. At440 sweeps this leaves about11% of initial temperature. Default
and faster VLSI differ only in cooling rate; both retain the same initial
temperature rule, moves, population and seed pairs. Progress is sampled every
10 VLSI sweeps in both arms; temperature, cumulative acceptance, steps and
population mean objective are retained in per-seed diagnostics.

Artifacts: `experiments/EP60_rotations_900s/`; scripts
`benchmark_ep60_rotations.py`, `plot_ep60_rotations.py`. Final artifacts include
REPORT.md, summary.json, comparison.png and cooling.png. All20 runs complete; all20 packings audited; instance/BKS/source hashes verified.

| Method | Best | Mean | Mean UB gap |
|---|---:|---:|---:|
| persistent | 566,377 | 562,369.25 | 7.03% |
| sandwich | 561,247 | 559,371.75 | 7.52% |
| anchor_sa | 541,391 | 537,742.75 | 11.10% |
| vlsi_fast | 536,129 | 531,227.75 | 12.18% |
| vlsi_sa | 512,697 | 510,560.00 | 15.59% |


### Rotation and cooling results

All20 runs and saved packings passed validation; instance, BKS and every
manifest-listed source-snapshot hash matched. No BKS was changed. All five
arms used CPU backends; there were no GPU or constructor arms in this run.
Elapsed times were899.95–901.25s; only publications within900s were scored.
Mean CPU usage was733.6–748.5s per run, closely matched across arms.

Faster VLSI cooling won all four paired seeds, by [23432.0, 23689.0, 16363.0, 19187.0] revenue respectively.
Mean improvement was20,667.75 (+4.05%), from510,560 to531,227.75. At the last
within-budget diagnostic, default VLSI retained61.6–61.9% of initial temperature,
versus0.77–0.81% with faster cooling. Cumulative acceptance fell from roughly
78–79% to39–40%. This is total acceptance, including equal-score moves, not
specifically the probability of accepting worsening moves. Mean live-population
revenue rose from461,773.62
to512,741.28.
Default completed969–976 sweeps and fast962–979, so the gain is not explained
by a large throughput advantage. Initial best revenues match within each seed.

At60s, mean default VLSI revenue was494,311.5 versus490,910.75 for fast;
by300s fast led512,276 versus504,923. In the final180s fast gained4,441.75
on average versus1,617.25 for default. The faster schedule helped substantially
and still made late gains; this does not establish0.995 as the optimal rate.

Persistent was best: mean562,369.25, seed range559,033–566,377. Sandwich mean
559,371.75, range557,654–561,247. Anchor mean537,742.75, range532,386–541,391.
Every Persistent/Sandwich seed exceeded every Anchor seed. Already at60s,
their means555,437.75 and551,512.5 exceeded Anchor's final mean. Anchor
continued improving (mean+3,411.75 in the final180s), but did not catch up
within900s. Persistent gained270 and Sandwich zero in that final interval.

Compared with the prior no-rotation run, mean revenue increased32,239.25 for
Persistent,32,698.50 for Sandwich,5,478.25 for Anchor and3,444.50 for default
VLSI. These are observed run differences, not a clean estimate of the effect
of permitting rotations: stochastic paths, actual compute and suspension
history differed, and VLSI progress sampling was more frequent. Four seeds
support a clear result for this instance/configuration, not universal rankings.
All quoted gaps remain relative to604,880, a relaxation bound, not an optimum.

## Anchor-Repair SA schedule comparison (completed 2026-10-22)

Authorized EP-60 ep3-60-U-R-90 experiment with rotations, population20,
seeds1–4, 3600 seconds per run, four concurrent CPU workers. Four schedules:
- default: temperature multiplied by0.9995 per population sweep;
- stretched4: multiplier0.9995**0.25, fourfold slower decay per sweep;
- hour_geometric: time-based T0*.001**(elapsed/budget), reaching0.001*T0 at1h;
- reheat4: four equal-duration geometric cooldowns to0.001*T0, reheating toT0
  at900/1800/2700s while retaining the population and best archive.
All arms retain the default initial temperature, moves, cooperation, random
initialization and paired seeds. Fresh runs, not continuation of900s states.
No warm BKS, no BKS modifications. Reference upper bound604880 is not optimum;
stored rotation-enabled BKS567978 is a feasible best-known reference only.

Earlier Anchor runs executed about55,000 sweeps and ended near1e-12*T0;
late improvements thus did not imply ongoing high-temperature exploration.
Best-ever feasible archive is now exposed in progress snapshots, addressing
loss of transient records when the final return arrives after the deadline.
This metadata correction applies identically to all new arms; historical900s
comparisons retain a checkpointing limitation. Dedicated tests cover archive
monotonicity/feasibility and time-schedule boundaries/reheating. Four short
preflight runs passed the independent permutation, uniqueness, wall and overlap
audit. A caffeinate assertion tied to the launcher keeps this execution OS
awake, without guaranteeing the physical host if this OS is a VM guest.

Artifacts: `experiments/EP60_anchor_schedules_3600s/`, runner
`benchmark_anchor_schedules.py`, analysis`plot_anchor_schedules.py`.
All 16 runs completed and passed the independent packing audit; instance,
BKS and source snapshot hashes match. Best/mean revenues: stretched4
559818/556349.75, default 553241/552368.25, hour_geometric
554809/550563.00, reheat4 540129/538603.00. Stretched4 beat default in
all four seed pairs (+3981.5 mean, 0.72%); four seeds remain exploratory.
Mean revenues at 900/1800/3600s were respectively default
537742.75/545694.25/552368.25; stretched4
538401/546348/556349.75; hour_geometric
429295.5/523478.75/550563; reheat4 534600.25/537873.5/538603.
Mean last-720s gains were 893.5, 2078, 6949 and 690.75 respectively.
Moderately slower cooling helped; hour-long cooling was still catching up,
and full reheating hurt. Both per-sweep schedules ended effectively cold;
late improvement alone does not demonstrate thermal exploration.
Mean CPU times were 2969–2982s, process elapsed 3600.02–3600.43s;
only within-budget audited publications count. Best 559818 remains 8160
below stored BKS567978 and 7.45% below upper bound604880 (not optimum).
No BKS changes. Full paired results, temperatures, cumulative acceptance
and live-population means are in the report; historical900s comparisons
retain the callback caveat above.

[Report](experiments/EP60_anchor_schedules_3600s/REPORT.md),
[convergence](experiments/EP60_anchor_schedules_3600s/comparison.png),
[cooling](experiments/EP60_anchor_schedules_3600s/cooling.png).


## Population-decline adaptive Anchor SA (completed 2026-10-23)

EP60 with rotations, fresh starts, four seeds 1–4, population20 per seed,
3600 wall seconds per seed, four concurrent single-CPU workers. Same default
initial temperature, moves and cooperation as the schedule comparison; no BKS
warm start or modification. Static cooling is disabled. After each sweep the
controller observes the live population mean objective. It averages 100 sweeps
per nonoverlapping window; three consecutive strictly declining window averages
(four windows) trigger T *= 0.8. It then clears the baseline/streak so comparisons
never cross temperatures. Flat or rising averages reset the decline streak.
No scheduled cooling, reheating or plateau fallback. This is an exploratory
heuristic; declining mean is not a thermodynamic equilibrium test.

Six focused controller/integration/archive/schedule tests passed and the final
8-second smoke run passed the independent geometry audit. A broad unittest
invocation encountered an MLX duplicate-registration native abort; focused
Anchor tests passed independently. Per-window means, cooling events, wall times,
temperature and acceptance are logged alongside within-budget feasible archives.
All four runs completed and passed the packing audit. Instance, BKS and source
snapshot hashes match; logged cooling triggers were replay-verified. Revenues
by seed: 545682,548761,544922,546636; best548761, mean546500.25.
Adaptive lost all four pairs to default (mean deficit5868) and stretched4
(deficit9849.5,1.77%), and beat reheating. Mean revenues at900/1800/3600s:
510772/533874.25/546500.25; last720s mean gain4080, with gains in all seeds.
There were20–23 cooling events; final T/T0 was0.59–1.15%. Two seeds stopped
cooling for their final20–22minutes: stable/rising means reset the decline
streak. Falling means are not evidence of thermodynamic equilibrium.
Mean CPU2796.8s and mean111572sweeps versus stretched4's2969.1s/191318sweeps
limit causal interpretation; execution date, throughput and instrumentation
also differ. Process elapsed3600.88–3601.61s; only within-budget publications
count. Best/mean upper-bound gaps9.28%/9.65% (bound604880,not optimum).
Best is19217 below BKS567978; BKS unchanged. Four seeds remain exploratory.

[Full baseline comparison](experiments/EP60_anchor_adaptive_3600s/BASELINE_COMPARISON.md),
[comparison plot](experiments/EP60_anchor_adaptive_3600s/baseline_comparison.png),
[cooling diagnostics](experiments/EP60_anchor_adaptive_3600s/cooling.png).


## Population-plateau cooling with stagnation stop (completed 2026-10-23)

Authorized follow-up: EP60 rotations, four fresh seeds, population20, four CPU
workers. No fixed production wall budget. Average live population revenue in
nonoverlapping100-sweep windows; three consecutive windows that fail to exceed
the best window mean at the current temperature trigger T*=0.8. Reset window
record/patience after each cooling. Same initial T/moves/cooperation as before.
Each seed stops after300 monotonic seconds without strict improvement of its
best feasible revenue, observed after every sweep (equal revenue does not reset).
This operational stopping rule is not proof that no later improvement exists.
No BKS warm start or modification. Ten focused tests passed, including plateau
reset and strict-improvement stopping, plus an8s end-to-end audit smoke test.
All four completed and passed audits; hashes and cooling-trigger replay verified.
Seed revenues542309/548396/536230/532543; elapsed1571.3/2492.6/1101.4/1007.9s,
CPU1462.3/2378.9/996.4/905.0s. Best548396, mean539869.5. All stop reasons were
archive stagnation, with300.19–300.49s since the last strict improvement.
Cooling triggered64/145/28/20times; flat windows no longer stall cooling.
Two seeds stopped while live population means still rose: archive stagnation
is not population equilibrium or proof that further improvement is impossible.
At900s plateau mean531595.75 versus decline510772/default537742.75/
stretched538401. At each paired plateau stop time, saved baseline means were
decline523467.5/default540730.75/stretched542724.75 versus plateau539869.5.
These equal-time comparisons are more meaningful than3600s final scores;
different execution dates, throughput and declining CPU contention still matter.
Best/mean upper-bound gaps9.34%/10.75% (604880 is not optimum); BKS567978
unchanged. No further experiments. Detailed results:
[report](experiments/EP60_anchor_plateau_stagnation/BASELINE_COMPARISON.md),
[plot](experiments/EP60_anchor_plateau_stagnation/baseline_comparison.png),
[cooling](experiments/EP60_anchor_plateau_stagnation/cooling.png).
Runner `benchmark_anchor_plateau.py`, analyzer `plot_anchor_plateau.py`.
Compare differing actual runtimes and CPU/proposal counts against saved schedules;
full-run final scores no longer have equal budgets. Caffeinate protects execution
OS idle sleep only; monitoring will inspect logs, hashes and packing audits.


## Three-hour population-plateau Anchor SA (completed 2026-10-23)

Authorized repeat of plateau cooling with no archive-stagnation stop. Four
fresh seeds1–4, population20 each, EP60 rotations, four concurrent CPU workers,
10800 wall seconds per seed. Same100-sweep mean windows, three windows without
a new best mean at current T trigger T*=0.8; reset baseline after cooling.
Archive stagnation is recorded diagnostically but cannot stop these runs.
No BKS warm start or modification. Ten focused tests passed;8s smoke completed
with wall_time_limit stop reason and independent packing audit passed.
All four completed at wall limit, passed independent geometry audits, and
matched instance/BKS/source snapshot hashes; cooling triggers replay verified.
Seed revenues560913/562549/559139/560471; best562549, mean560768.
Mean at900/1800/3600/7200/10800s:524717/538906.75/548709.75/558228/560768.
Last2160s gains0/6049/120/184 (mean1588.25). At equal3600s, new mean was7640
below saved stretched4 baseline556349.75; three-hour final superiority to that
one-hour result does not show schedule superiority. No three-hour static arm.
All seeds improved after archive gaps exceeding300s; longest gaps971/1263/
2325/1555s. Approximate retrospective first300s stopping would miss18604/
28220/22909/27928 revenue; publication timestamps differ from per-sweep timing.
There were671–688cooling events; temperatures ended effectively zero, so late
gains do not imply thermal exploration. Mean live population552583.46;
cumulative acceptance43.20% includes equal moves. CPU8555–8577s, elapsed
10800.21–10800.43s; a suspension-like calendar pause means monotonic runtime
is not calendar or CPU time. Best remains5429 below BKS567978, unchanged;
best/mean upper-bound gaps7.00%/7.29% (604880 not certified optimum).
[Final report](experiments/EP60_anchor_plateau_10800s/BASELINE_COMPARISON.md),
[comparison](experiments/EP60_anchor_plateau_10800s/baseline_comparison.png),
[cooling](experiments/EP60_anchor_plateau_10800s/cooling.png).
Runner `benchmark_anchor_plateau_long.py`, analyzer `plot_anchor_plateau_long.py`.
Compare900/1800/3600/7200/10800s checkpoints and gains after300s archive gaps;
prior stagnation-stopped results are different-budget references. Caffeinate
is tied to launcher on execution OS; monitoring checks progress and final audits.


## Plateau cooling factor0.99 comparison (completed 2026-10-23)

Authorized comparison against saved factor0.8 three-hour plateau runs. Four
fresh paired seeds1–4, population20, EP60 rotations,10800 wall seconds each,
four concurrent single-CPU workers, no stagnation stop. Only cooling factor
changes:0.99 instead of0.8. Same100-sweep live mean windows and three windows
without a new best mean at current T trigger cooling and reset the baseline.
Manifest explicitly records factor/window/patience. Eleven focused tests pass,
including two0.99 cooling events/reset;8s smoke passes audit and wall-limit stop.
All four completed at wall limit and passed packing audit; instance/BKS/source
snapshot hashes match and0.99 triggers replay verified. Revenues by seed:
557846/559287/559188/557981; mean558575.5 versus0.8 mean560768 (−2192.5,
−0.39%). Paired differences−3067/−3262/+49/−2490:0.99 lost three of four.
Mean900/1800/3600/7200/10800s revenue402720/464750.25/525966.75/552404/
558575.5: much slower initial convergence, narrowing the gap late.
Last2160s gains822/1490/4324/1959 (mean2148.75 versus0.8's1588.25).
Actual cooling events827–846 versus671–688; final T/T0 0.0203–0.0246%,
versus effectively zero. Cumulative acceptance54.14% versus43.20% includes
equal moves; mean live population551545.95 versus552583.46. Mean CPU8658.9s
versus8569.6, mean sweeps541439 versus385472; equal wall budgets are not equal
work, and historical execution conditions differ. Factor changes also affect
trigger frequency. Best559287 is8691 below BKS567978; best/mean upper-bound
gaps7.54%/7.66% (604880 not optimum). No BKS modification or extra experiments.
[Report](experiments/EP60_anchor_plateau099_10800s/FACTOR_COMPARISON.md),
[factor plot](experiments/EP60_anchor_plateau099_10800s/factor_comparison.png),
[cooling](experiments/EP60_anchor_plateau099_10800s/cooling.png).
Runner `benchmark_anchor_plateau099.py`, analyzer `plot_anchor_plateau099.py`.


## Cooling × cooperation comparison (2026-10-24, complete)

Authorized2×3 grid: cooling factors0.8/0.95 and cooperation probabilities
0/0.1/0.3 per candidate per sweep. Reuse saved0.8/0.1 results in
`EP60_anchor_plateau_10800s`; five new configurations ×four seeds1–4,
10800s/run,population20,EP60 rotations,four concurrent CPU workers,
no stagnation stop. About15 awake hours. All new runs start fresh without BKS.
Same100-sweep population mean windows and three stale windows per cooling event.

New optional diagnostics observer preserves RNG/search decisions (fixed-sweep
regression verified). It counts local/cooperation proposals, unchanged states,
accepted changes, strict recipient and global archive improvements; captures
unique encoded states, decoded packings and served subsets. Changed acceptance
is accepted_changed/(attempts-unchanged), not raw acceptance inflated by no-ops.
State uniqueness alone is not a complete geometric diversity measure. Counters
are descriptive, not causal attribution of later improvements. Saved baseline
has no per-move diagnostics; mark unavailable rather than invent them.
Instrumentation adds overhead; CPU and proposal throughput must be compared.

Fourteen focused tests passed. All five8s smoke arms completed and passed audits;
zero-cooperation counters remain zero. Initial smoke setup exposed a manifest
lookup error, fixed before successful smoke and production launch.
All20 new runs completed, plus four historical baseline results independently
rechecked. Instance/BKS/source snapshot/baseline hashes match; geometry and
within-budget publications verified; all wall-time stops. Mean/best revenues:
0.8/0%560252.25/564389; 0.8/10%560768/562549 (historical);
0.8/30%566053.5/569017; 0.95/0%560145.25/562651;
0.95/10%563974.75/566062; 0.95/30%566911.5/569897.
The best0.95/30% seed4 candidate569897 exceeds stored567978 by1919;
independently verified and preserved as an experiment artifact, BKS unchanged.
Best/mean upper-bound gaps5.78%/6.28%; bound604880 is not optimum.
Cooperation30% improves over0% at both factors (0.8:+5801.25 mean;
0.95:+6766.25). Cooling0.95 vs0.8 gives−107 at0%,+3206.75 at10%,
+858 at30%; the30% comparison wins only2/4 paired seeds. Four seeds remain
exploratory. The winning arm had9857 mean CPU seconds vs~8950–8970 for
other new arms and8569.6 for historical baseline, despite equal10800s walls.
Mean final20% gains range1033.5–1990.25; winner1591.25. Trigger counts
vary with trajectories; final temperatures are effectively cold for all arms.
Cooperation changed acceptance18.22% (0.8/30%),19.75% (0.95/10%),20.61%
(0.95/30%); immediate archive improvements153/94/189. Zero-rate attempts
are zero. All final new populations retain20 unique states/packings/served sets;
these counts do not quantify full geometric diversity. Historical diagnostics
unavailable; instrumentation overhead and execution timing are caveats.
[Full report and diagnostics](experiments/EP60_anchor_factor_cooperation_10800s/FULL_COMPARISON.md),
[full plot](experiments/EP60_anchor_factor_cooperation_10800s/full_comparison.png),
[per-seed review](experiments/EP60_anchor_factor_cooperation_10800s/final_review.json).
Runner `benchmark_anchor_factor_cooperation.py`; analyzer
`plot_anchor_factor_cooperation.py`. Manifest records configurations and hashes
of reused baseline files. Preserve BKS567978; bound604880 is not an optimum.

## Higher cooperation rates (2026-10-24, complete)

Authorized staged EP60 rotations comparison, factor0.95, population20,
seeds1–4, four concurrent CPU workers. Fresh300s and900s runs each compare
30% control with50/70/100%; then3600s runs compare30% and the two higher
rates with highest900s mean (best breaks ties). No stagnation stop. Same
100-sweep live mean windows, three stale windows, temperature factor0.95.
100% adds cooperation for every candidate each sweep; local proposals remain.
Higher rates cost more per sweep. Budgets start fresh, not resumed.
All four8s smoke runs passed geometry audits;100% cooperation attempts equal
local attempts. Runner `benchmark_anchor_high_cooperation.py`, analyzer
`plot_anchor_high_cooperation.py`, staged launcher
`run_anchor_high_cooperation_stages.py`. Outputs
`experiments/EP60_anchor_high_cooperation_{300,900,3600}s`; progress in
`experiments/EP60_anchor_high_cooperation_stages/status.json`.
Compare wall budgets and actual CPU/proposals; four seeds exploratory and
finalists selected using900s performance. All existing BKS files preserved,
including named569897 record; upper bound604880 is not certified optimum.

Final review: all44 runs audited, instance/canonical BKS/source hashes verified,
no failures. At3600s mean/best:30%555731.5/559239;50%554950.5/557497;
70%555053.25/561792. Higher rates lost mean781/678.25 vs30%, each won2/4
paired seeds. Best561792 is8105 below saved569897. All BKS preserved.
Mean CPU2916.7/2937.4/2929.3s and sweeps171569/128261/112609 for30/50/70%.
Mean cooling counts204.75/134.75/112.5; final T/T0 approximately0.000031/
0.001071/0.003171. Higher cooperation slows sweeps and wall-time cooling.
Mean final720s gains2269/2539.5/3458.5. All final populations have20 distinct
states/packings/served sets; uniqueness is not full geometric diversity.
300s winner30%;900s50/70% effectively tied, but900s CPU differences substantial.
No clear one-hour benefit above30% in four exploratory seeds;100% not tested
at3600s after screening. Fresh runs at every budget, not resumed.
[Combined report](experiments/EP60_anchor_high_cooperation_stages/BUDGET_COMPARISON.md),
[budget plot](experiments/EP60_anchor_high_cooperation_stages/budget_comparison.png),
[per-seed diagnostics](experiments/EP60_anchor_high_cooperation_stages/diagnostics.json).

## Population size at 30% cooperation (completed 2026-10-25)

All 16 fresh runs completed the uninterrupted 10,800s wall budget, with 30%
cooperation, factor0.95, rotations, and no stagnation stop. All 48 final/300s/900s
packings passed independent geometry/revenue audits. Instance, canonical BKS and
153 source snapshot hashes match; wall stops, within-budget histories and cooling
multiplications passed. Four paired seeds remain exploratory.

Population10/20/50/100 final means: 568767.25 / 567882.50 / 561406.75 / 555027.
Final bests: 570926 / 569897 / 564937 / 559694. Population10 leads all recorded
budget means; final advantage over20 is884.75, winning3/4 paired seeds. Larger
populations cool much more slowly with the same sweep-based rule; this compares
whole configurations, not diversity alone. CPU means are nearly equal. Last20%
mean gains1874 / 2193.75 / 2396.75 / 5341.25 show continued improvement.

Verified population10 candidates570183(seed3) and570926(seed4) are saved only as
experiment artifacts. Existing named569897 and canonical567978 BKS remain unchanged.
Upper bound604880 is not a certified optimum.

[Full comparison](experiments/EP60_anchor_population_10800s/FULL_COMPARISON.md),
[budget plot](experiments/EP60_anchor_population_10800s/population_final.png),
[cooling/diversity](experiments/EP60_anchor_population_10800s/population_diagnostics.png),
[per-seed diagnostics](experiments/EP60_anchor_population_10800s/final_review.json).

## Shared-temperature populations 2/5/10 (completed 2026-10-25; audited 2026-10-26)

User authorized simultaneous populations2/5/10 at30% cooperation with a pooled
annealing decision. Four fresh seed batches, 10800s each, three CPU workers,
no stagnation stop. Shared temperature starts after initialization barrier;
initialization is excluded from timed budget and recorded separately. Each arm
runs freely; every .01 wall seconds the coordinator samples their latest live
means, weighted2/17,5/17,10/17. 100 samples/window (~1s); three windows without a
new best pooled window mean trigger shared T*=.95, then reset. Missed deadlines
are not backfilled. Workers read T at sweep boundaries; applications logged.
Cooperation stays within arms; no donor sharing across populations. This removes
arm-specific cooling schedules but couples the arms and gives N10 most weight.
Fixed wall-time sampling was selected to avoid forcing smaller populations to
wait after each sweep. Four seeds exploratory; prior timing included initialization.

Eight-second three-arm smoke passed geometry, pooled signal, common-temperature
version checks, controller replay, within-budget publication and wall stops;
synthetic flat signal confirmed cooling/reset. Runner
`benchmark_anchor_shared_temperature.py`; outputs
`experiments/EP60_anchor_shared_temperature_10800s`. The300/900s checkpoint reports were issued from saved cutoff
snapshots; all runs continued unchanged through3h. Monitoring heartbeat:
`monitor-shared-temperature-population-comparison`. Existing BKS untouched;
new named stored BKS570926 from prior population10/seed4 has49 boxes and passed
portable BKS roundtrip validation. Canonical567978 preserved.


All 12 runs completed at their 10800-second wall limits. Final revenues by seed:

| Population | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean |
|---|---|---|---|---|---|
| 2 | 570877 | 568999 | 574284 | 570888 | 571262 |
| 5 | 570633 | 569830 | 572376 | 570014 | 570713.25 |
| 10 | 567405 | 565956 | 569496 | 571581 | 568609.5 |

N2 exceeds N5 by 548.75 and N10 by 2652.5 on average, winning 3/4 paired seeds
against each. N10 leads at300s, the means nearly coincide at900s, then N2 leads
at3h. Four seeds remain exploratory. Similar CPU (~10480s) and proposal counts
(~17m) yield much greater per-member sweep depth at N2 (6.59m versus2.60m/1.30m).
All arms retained full observed state/packing uniqueness; one N10 run briefly
had9 distinct served sets. This does not establish diversity as a causal mechanism.

All36 checkpoint/final geometry and revenue audits passed; histories/diagnostics
within cutoffs, wall stops verified,154 snapshot hashes, instance hashes and5 BKS
hashes match. All controller samples replay exactly. Actual cadence averaged
14.8–15.3ms, so100-sample windows averaged1.48–1.53s, not the nominal1s.
No cooling versions skipped by any arm; maximum application lag0.821s and
measurement age2.225s. Arms remain coupled with N10 weight10/17, and temperatures
apply at sweep boundaries. Initialization excluded unlike prior experiment.
Best574284 (N2seed3), +3358 versus namedBKS570926, preserved only as experiment
artifact; N5seed3=572376 and N10seed4=571581 likewise preserved. All BKS unchanged;
canonical567978. Upper bound604880 is not an optimum.

[Combined report](experiments/EP60_anchor_shared_temperature_10800s/FULL_COMPARISON.md),
[revenue plots](experiments/EP60_anchor_shared_temperature_10800s/shared_temperature_results.png),
[diagnostic plots](experiments/EP60_anchor_shared_temperature_10800s/shared_temperature_diagnostics.png),
[audit details](experiments/EP60_anchor_shared_temperature_10800s/final_review.json).
Monitoring is complete; the heartbeat is retired after report completion.

## Single-chain SA replay baseline (2026-10-26, launched)

User requested population1 without cooperation and selected replay of the saved
per-seed shared-temperature schedules. Four fresh seeds1–4 run concurrently,
10800s each, initialization excluded, rotations enabled, no stagnation stop.
Runner `benchmark_anchor_single_replay.py` reuses the audited shared worker with
cooperation0. Solver now accepts population1 only when cooperation is zero;
existing population>=2 behavior is preserved. Forty-five focused tests passed.
Four-worker8s smoke passed geometry, zero-cooperation, proposal-count, source/
instance/BKS/reference hash and replay timing audits. Initial smoke exposed
short-lived multiprocessing shared-array references; retaining them fixed it.

Production outputs: `experiments/EP60_anchor_single_replay_10800s`.
Runner writes `FULL_COMPARISON.md`, `final_review.json`, and `completion.json`
after all runs finish, including historical N2/5/10 comparisons,300/900s
checkpoints, CPU/proposals and replay/application lag. Four concurrent workers
versus the historical three is a throughput caveat. N1 does not influence the
replayed controller, which was originally weighted toward N10. Four seeds are
exploratory; population and cooperation both change. No new heartbeat created.

User also explicitly authorized exporting the previous best574284, N2seed3.
Saved and roundtrip-validated48 boxes using portable BKS format at
`instances/Pisinger_Egeblad_09/ep3-60-U-R-90.574284.anchor-sa.shared-temperature.c30.population2.seed3.bks.json`.
Existing named570926 and canonical567978 files remain unchanged. This new named
BKS is now the best stored incumbent;604880 remains a relaxation bound.

Single-chain replay completion (2026-10-26): all four10800s runs completed and
final/checkpoint packing, revenue, hash, cutoff and zero-cooperation audits passed.
Final N1 revenues573451/569737/571732/573997; mean572229.25, best573997.
Mean advantage versus N2/N5/N10:967.25/1516/3619.75; paired wins3/4,2/4,4/4.
N1 lagged at300s(mean402335.25) and900s(530049), then led final mean.
Mean CPU9037.22s versus~10480s historically;11.245m local proposals versus
~16.9–17.1m combined local/cooperation proposals. Four concurrent workers versus
three historically limits equal-compute interpretation. No skipped cooling
versions; maximum application lag0.466s. Four seeds and historical controller
replay remain exploratory and do not isolate cooperation causally.
Best stored BKS574284 remains287 above N1 best; no BKS changes from these runs.
Report: `experiments/EP60_anchor_single_replay_10800s/FULL_COMPARISON.md`;
audit: `experiments/EP60_anchor_single_replay_10800s/final_review.json`.

## Standalone cooling and cooperation investigation (2026-10-26)

User authorized investigation of whether N1's replay advantage survives its own
live cooling, and whether cooperation helps at N2. Planned four concurrent arms:
N1/live/0%, N1/replay/0%, N2/live/0%, N2/live/30%. Four sequential seed batches1–4,
10800s/arm, initialization excluded, rotations enabled, no stagnation stop and
no BKS initialization. Runtime approximately12 awake hours. Fresh N1 replay is
a contemporaneous control for execution conditions; its schedules are the saved
per-seed shared N2/5/10 schedules. No schedule selection based on new outcomes.

Runner `benchmark_anchor_live_comparison.py` uses independent live controllers:
latest own-arm mean sampled on a common nominal.01s wall clock,100 samples per
window,3 stale windows, T*=.95 then reset. No samples backfilled. Workers apply
T at sweep boundaries. N2 c0 versus c30 measures the total cooperation effect,
including changed controller response, not the direct effect at fixed T. Four
seeds remain exploratory; random streams diverge after configuration changes.
Common wall budgets do not guarantee equal CPU/proposal counts; both are saved.

Outputs `experiments/EP60_anchor_live_comparison_10800s`; automatic final report
`FULL_COMPARISON.md`, independent packing/revenue and controller replay audit
`final_review.json`, per-seed histories/checkpoints/controller logs. Source,
instance, reference schedule and BKS hashes recorded; workspace source changes
between batches stop execution to protect provenance. Existing best stored
BKS574284 and all other BKS files are preserved. No heartbeat requested/created.

Standalone investigation completed (checked2026-10-27): all16 runs and automatic
final/checkpoint geometry, revenue, controller replay and hash audits passed.
Final means: N1live572202.75; N1replay570974.50; N2c0live568601;
N2c30live573534. CPU means10461.74/10461.83/10468.22/10469.25s.
N1live beats replay by1228.25,3/4 seeds: no observed replay advantage here.
N2cooperation improves mean4933,4/4 seeds versus N2c0, including cooling feedback.
N2c30 beats N1live mean1331.25 but only2/4 seeds; four seeds exploratory.
Best new candidate576532=N1live seed3,2248 above stored574284; N2c30 seed3
575726 and seed4 575602 also exceed stored best. These remain experiment
artifacts; no new BKS export authorized or performed in this investigation.
Full report: `experiments/EP60_anchor_live_comparison_10800s/FULL_COMPARISON.md`.

User authorized new BKS export2026-10-27: N1live seed3 revenue576532, 49 boxes. Independently audited and portable save/load roundtrip validated. Saved as `instances/Pisinger_Egeblad_09/ep3-60-U-R-90.576532.anchor-sa.live-temperature.c0.population1.seed3.bks.json`. Previous named BKS574284 and canonical567978 remain unchanged. Best stored incumbent now576532; relaxation bound604880 is not a known optimum.

## Population4 individual versus shared cooling (2026-10-27, launching)

User authorized the full four-arm factorial: shared-cooling/c0, shared-cooling/c30,
individual-cooling/c0, individual-cooling/c30. Population4 in every arm; four
paired seed batches1–4,10800s per arm, four arms concurrent, approximately12h.
Initialization excluded; fresh random initialization, rotations, no stagnation
stop. No BKS initialization or modification. Starting T identical for all.

Each arm has either one live controller of its population mean or four independent
controllers of current candidate revenue. All sample on a common nominal.01s
wall clock;100 samples/window,3 stale windows,T*=.95 with reset, no backfill.
Candidate identities are fixed; controller state/temperatures are never copied.
Both local and cooperation moves use recipient temperature. Signals reflect
local and cooperation outcomes at the next sweep boundary. All arms use the same
vector-temperature callback and diagnostic path to match implementation overhead.
Scalar Solution.temperature is the vector mean; exact vectors saved separately.

Runner `benchmark_anchor_individual_cooling.py`; solver optional callback
`individual_temperature_control`. Forty focused tests passed, including fixed-T
trajectory equivalence and local/cooperation recipient-temperature acceptance.
Two-batch20s smoke (8 runs) passed independent packing/revenue and controller
replay audits with no skipped temperature versions. Individual cooling versions
diverged as expected; shared-arm versions stayed equal across candidates.

Outputs `experiments/EP60_anchor_individual_cooling_10800s`: per-arm histories,
300/900s checkpoints, temperature applications and diagnostic vectors; complete
controller samples, cooling windows, per-seed audits; automatic final factorial
comparison, CPU/proposals, final20% gains and interaction estimate. Source hashes
checked before each seed batch; saved source/instance/BKS hashes audited at end.
Four seeds exploratory; cooling feedback is part of the intervention. Preserve
stored best576532. No heartbeat created.

2026-10-28 recovery: original population4 experiment stopped during seed3 at
~3318s due to ENOSPC. The failure/status write also failed, leaving stale
'running' status; launcher11739 no longer exists. Original status corrected to
'interrupted'. Seeds1/2 completed with audits passed; seed3 partial is not scored.
User requested resume. Free disk checked at3.8GiB. Recovery runner
`benchmark_anchor_individual_cooling_recovery.py` preserves original artifacts,
reuses completed seeds1/2 after hash and controller/packing revalidation, restarts
seed3 fresh, then runs seed4. No exact search-state resume is available.
Original source hashes unchanged. Gzip level1 new controller logs reduce disk
usage; free-space guard stops at256MiB reserve.8s gzip/replay smoke passed.
Recovery output: `experiments/EP60_anchor_individual_cooling_recovered_10800s`.
Combined report includes recovery provenance and execution-condition caveat.
No BKS modifications; remaining runtime about6h plus audits.
Recovery setup found canonical ep3-60-U-R-90.bks.json hash differs from original
launch. BKS is never a search input, so preserve current file and record old/new
hashes in recovery manifest; verify current hashes thereafter. First setup stopped
before workers started; its directory preserved with `_setup_aborted` suffix.
Relaunched recovery with explicit BKS-change provenance; solver/input hashes match.

Population4 recovery complete (2026-10-29): all16 final runs, checkpoints,
controller replays and saved hashes passed audits. Seeds1/2 retained; interrupted
seed3 excluded and restarted fresh; seed4 completed. Final means:
shared0=569205.75; shared30=570596.50; individual0=570287.50;
individual30=572644.75. Individual30 beats shared30 by2048.25 (3/4 seeds),
and individual0 by2357.25 (2/4). Individual0 beats shared0 by1081.75 (3/4).
Shared cooperation benefit1390.75 (3/4); factorial interaction+966.50.
Mean CPU tightly matched10503–10504s; proposals14.68–15.17m. Best575748
(individual30 seed4) remains784 below named stored576532. No BKS changes.
Results favor individual cooling plus cooperation on mean, but four seeds remain
exploratory. Its cooperation benefit is negative for seeds1/2 and positive for
recovered seeds3/4, so seed variation and changed execution conditions cannot be
separated. Full report `experiments/EP60_anchor_individual_cooling_recovered_10800s/FULL_COMPARISON.md`.

## BL40 population4 cooling/cooperation factorial (2026-10-29, preparing)

User requested testing the individual-cooling/cooperation hypothesis on smaller
BL40 at900s. Four arms: shared-cooling/c0, shared-cooling/c30, individual-cooling/c0,
individual-cooling/c30; population4 throughout. Four paired seeds1–4, four arms
concurrent per seed, about1h total. Uses established fixed-orientation BL40 scope
(instances/BL40.json), certified optimum45331. Initialization excluded, fresh
random initialization, no BKS initialization, no stagnation stop or early stop
at optimum. Same recipient-temperature acceptance, own-current-revenue versus
population-mean controllers, nominal.01s sampling,100 samples/window,3 stale
windows,T*=.95 and reset. All arms use same vector callback and diagnostics.

Runner `benchmark_bl40_individual_cooling.py`, output
`experiments/BL40_individual_cooling_900s`. Compressed controller logs and disk
reserve guard retained;4.2GiB free before smoke. Independent audit explicitly
checks fixed orientations as well as geometry/revenue. Report includes paired
factorial differences/interaction, CPU/proposals, late gains, optimum hit counts,
first-hit publication times and gaps. Nonhits are censored at900s. BKS untouched.

BL40 factorial stopped at explicit user request; process group8960 terminated. Saved partial artifacts preserved in experiments/BL40_individual_cooling_900s; status stopped_by_user. No further runs authorized.

User revised BL40 budget to300s per arm on2026-10-29. Fresh four-arm/four-seed experiment launched at experiments/BL40_individual_cooling_300s; prior900s partials remain separate. Expected runtime20min. Initial300s launch restarted immediately to fix report budget label; its partials retained in _initial_launch. Active launcher9463. BKS unchanged.

BL40 300s factorial completed:16/16 runs and all audits passed. Means shared0
38961.25, shared30 40586.75, individual0 39085.75, individual30 40799.
Individual30 versus shared30:+212.25 (0.523%,3/4 seeds); cooperation benefit
+1625.5 shared and+1713.25 individual,4/4 wins each. Individual cooling alone
+124.5,2/4 wins; interaction+87.75. CPU295.99–296.31s matched; cooperative
arms ~1.248m proposals versus~1.635m without cooperation. No optimum45331 hits;
best41232, individual30 seed2. Mean last20% gain1530 for individual30 indicates
continued improvement at300s. Cooperation benefit is consistent within four
seeds; extra individual-cooling advantage is small/exploratory, not established
superiority. BKS unchanged. Report experiments/BL40_individual_cooling_300s/FULL_COMPARISON.md.

User authorized fresh900s BL40 repetition after300s results,2026-10-29. Same four population4 arms and seeds1–4, fixed orientations, initialization excluded, no BKS initialization or changes. Active launcher10810; output experiments/BL40_individual_cooling_900s_repeat. Original interrupted900s and completed300s results remain separate. Compressed logs, disk guard and automatic final audits/report retained. Expected runtime about1h.

BL40 fresh900s factorial complete:16 runs/all audits passed. Final means:
shared0 44947.75, shared30 45154.25, individual0 44987.75, individual30 45052.75.
Shared30 leads; individual30 minus shared30=-101.50,1/4 wins. Cooperation
benefit+206.50 shared and+65 individual,3/4 wins each; individual-only cooling
benefit+40,2/4 wins. Interaction=-141.50. CPU888.19–888.94s matched.
No45331 optimum hits; best45210 (shared30 seed3),121 below optimum (~0.267%).
Mean optimum gaps0.8454/0.3899/0.7572/0.6138%. Within these same runs at300s,
individual30 mean40694 exceeded shared30 40478.75; ranking reversed at900s.
Individual cooling plus cooperation therefore did not retain superiority on
BL40 with the longer budget. Four seeds exploratory; BKS unchanged.
Report experiments/BL40_individual_cooling_900s_repeat/FULL_COMPARISON.md.

## EP60 fixed-orientation factorial (2026-10-29, preparing)

User requested repeating EP60 with rotations disabled to investigate whether
rotation exchange explains different cooperation/cooling behavior. Same four
population4 arms (shared/individual cooling x0/30% cooperation), seeds1–4,
10800s/arm, four concurrent arms per sequential seed batch (~12h). Initialization
excluded; fresh starts, no BKS initialization or changes. Fixed input dimensions,
independently audited without permutation allowance. Bound604880 remains a
volume relaxation, not a known optimum for either rotation policy.

Cooperation copies one box's donor orientation, anchor, assignment and relative
order. With rotations off orientation copying is inert; other components remain.
The existing local rotation-proposal branch also becomes a no-op; preserve it to
repeat the existing algorithm's rotation-policy switch. Report CPU/proposal and
unchanged-move diagnostics. This changes feasible space, initialization and local
moves as well as cooperation, so it cannot isolate orientation-only cooperation.

Runner benchmark_ep60_no_rotations_individual_cooling.py; outputs
experiments/EP60_no_rotations_individual_cooling_10800s. Compressed logs and disk
reserve guard;4.2GiB free at setup. Automatic report compares factorial effects
with saved rotation-enabled EP60 results (snapshot/hash references recorded),
not raw revenue as evidence of algorithm superiority across different problems.
Earlier rotation-enabled recovery/execution conditions and four seeds remain
limitations. Same sampling/window/patience/factor and recipient temperature rule.

EP60 fixed-orientation launch confirmed: two-batch12s smoke (8 runs) passed all audits; production launcher16020, all four arms progressing.

EP60 no-rotation factorial complete (2026-10-30): all16 runs/all packing,
fixed-orientation, controller replay and hash audits passed. Final means:
shared0=553969.25; shared30=557407; individual0=553436.75; individual30=556072.25.
Shared30 beats individual30 by1334.75,3/4 seeds; individual cooling without
cooperation difference-532.5,2/4 wins. Cooperation benefits+3437.75 shared
(4/4 wins) and+2635.5 individual(3/4). Interaction-802.25. Mean CPU tightly
matched10667.92–10669.43s. Best559897(shared30 seed2). Fixed-orientation results
are not BKS comparisons against rotation-enabled576532; all BKS unchanged.
Rotations-on individual30 advantage+2048.25 reverses to-1334.75 off. This is
consistent with rotation-dependent cooling behavior, but does not isolate
orientation transfer from changed local search/initialization/feasible space.
Cooperation remains beneficial without rotations; it is not solely an orientation
transfer effect. Individual30 still gained4008.25 in final20% vs1566.25 shared30;
not evidence of convergence or permanent shared superiority. Four seeds and
historical execution/recovery caveats remain. Report:
experiments/EP60_no_rotations_individual_cooling_10800s/FULL_COMPARISON.md.
