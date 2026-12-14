# Stronger exact geometric oracle — 7 December 2026

Proved optima: 2/6 → 3/6. Oracle UNKNOWN calls: 4 → 3. Proved infeasibility cuts: 0 → 5. Mean gap: 22.311% → 15.495%.

Resolving a geometric selection is distinct from proving a whole knapsack instance optimal. The master may propose further unexamined selections after a valid infeasibility cut. A TIME_LIMIT status without an UNKNOWN oracle is still an unresolved whole instance.

## Paired end-to-end benchmark

Fresh before/after runs use the same six instances, 60-second budgets, seed zero, one solver worker, and identical validated initial packing hashes. Version order alternates. Only one benchmark/probe solver runs at a time. Initialization, model construction, row checking and all solving are timed; imports, compilation/loading, tiny warmup and independent final checks are excluded. Rows are single observations. Censored time-limit runs do not establish a time-to-optimum speedup.

| Instance | Rotate | Runtime s before → after | LB before → after | UB before → after | Gap % before → after | CP branches before → after |
|---|---|---:|---:|---:|---:|---:|
| ep3-20-F-C-50 | False | 0.022 → 0.026 | 71816 → 71816 | 71816 → 71816 | 0.000 → 0.000 | 302 → 302 |
| ep3-20-F-C-50 | True | 60.002 → 40.240 | 78048 → 104724 | 109968 → 104724 | 40.898 → 0.000 | 1,996,343 → 335,670 |
| ep3-40-U-R-90 | False | 60.005 → 60.005 | 300577 → 300577 | 395838 → 395838 | 31.693 → 31.693 | 5,130,440 → 4,297,071 |
| ep3-40-U-R-90 | True | 60.007 → 60.007 | 293496 → 293496 | 401482 → 401482 | 36.793 → 36.793 | 3,192,722 → 2,868,480 |
| ep3-60-F-C-50 | False | 0.899 → 0.952 | 467730 → 467730 | 467730 → 467730 | 0.000 → 0.000 | 47,115 → 47,115 |
| ep3-60-F-C-50 | True | 60.007 → 60.010 | 419850 → 419850 | 522640 → 522640 | 24.483 → 24.483 | 1,546,360 → 1,596,426 |

Gap is `(UB-LB)/max(1,LB)`. Branch counts are CP-SAT branches summed over all solves, not unique search-tree nodes. Full logs report role totals, solver parameters, individual oracle results and wall-clock overruns. Short wall-clock heuristic/probe budgets can change subsequent search trajectories under machine-load variation.

## Formulation

The existing constructive packing and one-second classical probe remain. The new fallback uses complete meet-in-the-middle (MIM) coordinate domains. Small domains are enumerated as physical-type placements, eliminating interchangeable labels. Occupancy cliques enforce at most one placement at a point. The full Cartesian grid of placement starts enforces all overlaps when small enough; larger grids use valid lazy occupancy cuts and independent candidate validation. Before solving, exact clique-superset dominance removes implied occupancy constraints. CP-SAT uses integer constraints with LP linearization level 2.

A 30,000-placement guard selects the coordinate formulation for larger cases. That formulation enforces orientation-conditional MIM coordinates, full 3D pair separation and cumulative area constraints. No placement-domain truncation can prove infeasibility. The old reflection anchor is omitted with optimized MIM thresholds. `EXACTNESS.md` gives completeness and preservation arguments.

The native bound engine, master constraints, initial incumbent and root-certificate logic are unchanged. Feasibility witnesses are checked with integer arithmetic; root LP certificates are replayed with exact rational arithmetic. CP-SAT remains the trusted integer solver; this is not an independently checkable UNSAT proof-trace exporter.

## Fixed-selection comparison

The exact six captured selections and hints from the previous experiment were replayed with equal 15-second limits. This separates oracle resolution from changes in master choices.

| Captured selection | Rotate | Status before → after | Seconds before → after |
|---|---|---|---:|
| ep3-20-F-C-50 | False | FEASIBLE → FEASIBLE | 0.001 → 0.001 |
| ep3-20-F-C-50 | True | UNKNOWN → INFEASIBLE | 15.003 → 4.373 |
| ep3-40-U-R-90 | False | UNKNOWN → UNKNOWN | 15.067 → 15.004 |
| ep3-40-U-R-90 | True | UNKNOWN → UNKNOWN | 15.006 → 15.006 |
| ep3-60-F-C-50 | False | FEASIBLE → FEASIBLE | 0.481 → 0.409 |
| ep3-60-F-C-50 | True | UNKNOWN → UNKNOWN | 15.004 → 15.007 |

## Validation and provenance

Both new formulations passed all 626 independent exhaustive geometry cases each (146 varied cases and 480 complete small-shape multiset cases). Eight new regression methods, 23 existing methods and 32 independent end-to-end preflight combinations passed. Every timed search incumbent passed two validators and every root certificate was replayed exactly.

The baseline is the installed 6 December `oracle_resolution/snapshots/after` revision, including its type symmetry and reflection/contraction improvements. It is not the older original Python/native solver. Source/input SHA-256 identities, library versions and protocol details are in `protocol.json`. The original application has no Git metadata, so no original commit IDs are claimed.

## Exploratory formulations

The earlier full-grid revision and its matched runs remain in the parent experiment directory. That revision reduced the 20-item rotated upper bound to 106244 but did not prove optimality in 60 seconds. The final candidate adds exact occupancy-clique dominance. In a separate preliminary run it proved optimum 104724 in 40.324 seconds. Two-type subset probes found no new infeasible core, and an assumption-core variant remained UNKNOWN at 15 seconds; neither is enabled. The first lazy placement probe left the 20-item rotated selection UNKNOWN at 30 seconds. Materializing all 7,018 occupancy constraints for its 1,780 complete MIM placements proved it infeasible in approximately 5.5 seconds in the exploratory run. The same compact coordinate formulation alone remained UNKNOWN at 15 seconds on all four captured hard selections. Those preliminary probes are retained under `../probes/`; they are not substituted for the matched benchmarks.

## Standalone bound-stack export

The bound stack was extracted before changing the oracle. The standalone `knapsack-bound-stack` package includes the byte-identical current C++ engine, vendored pybind11 headers/license, Python reference backend, CLI, build metadata, tests and provenance hashes. No application/search code is required. Fourteen tests and a fresh-cache native build passed from an isolated wheel installation. The export directory contains the Git repository ZIP, source distribution, wheel and SHA-256 checksums. No new license or source history was invented.

## Reproducible evidence

[Protocol and source hashes](protocol.json), [comparison CSV](results/comparison.csv), [optimal packing witness](results/new_optimum_witness.json), and [standalone witness checker](check_witness.py). The witness checker validates the geometric lower bound; the matching upper bound comes from the full CP-SAT master/oracle run.

## Installation

Installed `packing_cp_oracle.py`, `packing_placement_oracle.py` and `packing_mim_oracle.py` in `/Users/admin/python/3dkp_cvrp`. The previous wrapper is backed up and source hashes were checked against concurrent edits. Fresh-process application checks re-proved the formerly UNKNOWN selected case infeasible. Existing running Python processes must reload the modules or restart to use the new source.
