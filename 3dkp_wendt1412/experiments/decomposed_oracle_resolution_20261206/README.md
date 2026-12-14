# Decomposed geometric-oracle experiment — 6 December 2026

Proved optima: 2/6 before and 2/6 after. UNKNOWN calls: 4 before and 4 after. Mean final gap: 22.311% → 22.311%.

This is a performance experiment, not evidence that every UNKNOWN instance is infeasible. A smaller branch count at the time limit does not establish a speedup.

## Matched end-to-end runs

All six cases use 60 seconds, one worker, seed zero, the enhanced native bound stack, and identical validated initial packings. Version order alternates by case; only one solver run executes at a time. Imports and native loading are excluded; construction, initialization and all search are included. Each pair is a single observation, not a statistically established speedup. Gap is (upper − lower) / max(1, lower). CP-SAT branch counts sum all solves and are not unique tree nodes.

| Instance | Rotations | Seconds before → after | LB before → after | UB before → after | Gap % before → after | Branches before → after |
|---|---|---:|---:|---:|---:|---:|
| ep3-20-F-C-50 | False | 0.075 → 0.058 | 71816 → 71816 | 71816 → 71816 | 0.000 → 0.000 | 483 → 302 |
| ep3-20-F-C-50 | True | 60.004 → 60.008 | 78048 → 78048 | 109968 → 109968 | 40.898 → 40.898 | 1,072,288 → 784,451 |
| ep3-40-U-R-90 | False | 60.079 → 60.005 | 300577 → 300577 | 395838 → 395838 | 31.693 → 31.693 | 4,966,835 → 5,253,886 |
| ep3-40-U-R-90 | True | 60.046 → 60.099 | 293496 → 293496 | 401482 → 401482 | 36.793 → 36.793 | 2,375,476 → 3,376,029 |
| ep3-60-F-C-50 | False | 3.747 → 0.970 | 467730 → 467730 | 467730 → 467730 | 0.000 → 0.000 | 250,318 → 47,115 |
| ep3-60-F-C-50 | True | 60.010 → 60.035 | 419850 → 419850 | 522640 → 522640 | 24.483 → 24.483 | 826,578 → 1,395,914 |

For the solved 60-item fixed case, the measured improvement is in the master: solver time 3.017 → 0.057 seconds and branches 227,402 → 2,484. Oracle solver time was 0.294 → 0.481 seconds. This is not a demonstrated speedup of the unresolved geometric fallback.

Three additional alternating-order repeats of that solved case gave median runtime 4.499 → 2.029 seconds (2.22×). All six repeat runs proved optimum 467730 with identical initial packing hashes.

Time-limited runs are censored: 60/60 seconds is not a time-to-optimum speedup. The complete result JSON preserves oracle selections, cuts, bound certificates, branch totals by role, CP logs and any budget overrun. The short constructive oracle uses a wall-clock budget, so a fixed seed does not guarantee identical partial packings under different machine load.

## Implemented changes

- Mandatory geometric fallback: grouped subset-sum container contraction; identical-shape orientation ordering followed by x ordering; an existential reflection anchor compatible with that order and normal-coordinate domains.
- Decomposed master: most-profitable-copy prefixes for identical physical shapes, canonical orientation order, validated packing reuse by shape counts, and canonicalized proved infeasible cores.
- UNKNOWN remains unresolved. It never becomes an infeasibility cut or removes a selection from the global upper bound. Partial packings count only after exact validation.

The classical fast probe, native bound code, exact rational certificates, integrated model and overall oracle scheduling remain unchanged. `EXACTNESS.md` gives preservation arguments and test coverage. Only `snapshots/after/packing_cp_oracle.py` and `snapshots/after/decomposed_archive/exact.py` differ from the frozen baseline.

## Validation

23 existing regression methods and four new methods passed, including 206 exhaustive geometry cases, 20 additional unequal-profit/type-permutation optimum comparisons, and shape-cache/normal-domain checks. The independent preflight passed all 32 model/version/rotation combinations. Every measured incumbent passed two validators; every root LP certificate was replayed using exact rational arithmetic after timing.

## Baseline and provenance

The before snapshot exactly matches the previously installed application and `search_optimization/decomposed_v2/snapshots/after`. The earlier published timing numbers are not substituted for the freshly rerun before measurements. `protocol.json` contains source and input SHA-256 hashes and library versions. There is no Git checkout metadata available, so no commit IDs are claimed. Application paths are `/Users/admin/python/3dkp_cvrp/packing_cp_oracle.py` and `/Users/admin/python/3dkp_cvrp/packing_decomposed/exact.py`.

## Fixed-selection checks

The six previously captured selections were replayed with identical payloads and hints, 15 seconds per call, one worker and seed zero. These isolate oracle resolution from master selection changes.

| Selection | Rotations | Status before → after | Seconds before → after | Branches before → after |
|---|---|---|---:|---:|
| ep3-20-F-C-50 | False | FEASIBLE → FEASIBLE | 0.002 → 0.002 | 0 → 0 |
| ep3-20-F-C-50 | True | UNKNOWN → UNKNOWN | 15.005 → 15.051 | 371,554 → 343,663 |
| ep3-40-U-R-90 | False | UNKNOWN → UNKNOWN | 15.006 → 15.006 | 636,344 → 587,638 |
| ep3-40-U-R-90 | True | UNKNOWN → UNKNOWN | 15.069 → 15.011 | 436,258 → 448,509 |
| ep3-60-F-C-50 | False | FEASIBLE → FEASIBLE | 0.647 → 0.719 | 22,916 → 22,916 |
| ep3-60-F-C-50 | True | UNKNOWN → UNKNOWN | 15.005 → 15.008 | 225,172 → 223,233 |

## Exploratory additions not enabled

The following retained probes used differing short limits; they are ablations, not a fair runtime ranking. None of their UNKNOWN results is an infeasibility proof.

- Native packing-class oracle: five-second calls; the four hard selections remained UNKNOWN. It also missed the previously easy 60-item fixed selection at that limit.
- Unit-profit subset LP certificates: exact replayed count bounds equaled the selected count in all four hard cases; none rejected a selection.
- Rotation-only symmetry (15 seconds), DFF cumulative constraints (15 seconds), count rows plus DFF (30 seconds), and sampled exact 2D slices (30 seconds): all four hard selections remained UNKNOWN in each probe.
- 53 short subset probes found no infeasible core. No core-probing overhead was added to the default path.
- The probes directory retains the source formulations and JSON/log evidence; they were not quietly discarded or installed as demonstrated improvements.

The hard captured selections use approximately 83.95%, 96.45%, 99.38%, and 97.35% of container volume. Dense packing infeasibility remains a difficult geometric proof problem; their actual feasibility is not established by this experiment.

An additional 15-second cumulative-overload/timetable-edge-finding probe returned: UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN. Its parameter settings and results are in `probes/overload.json`; this tuning is not part of the end-to-end candidate.

## Installation

The two source files were installed into `/Users/admin/python/3dkp_cvrp` after checking their baseline hashes and backing up the originals. Fresh-process checks loaded the application modules from their installed paths, proved both small reference optima, and checked feasible and infeasible direct fallback cases. `results/installation.json` records before/after hashes; `deployment_backups/` contains the originals.
