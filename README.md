# 3DMHKP

Built upon Ivancic89 and Mohanty94.

When comparing results across benchmarks, ensure the solver's value mode matches
the benchmark objective, such as profit maximization or volume occupancy.

## Egeblad 3D bounds

Submit `slurm_eg3d.sbatch` from the repository root to compute upper bounds
for the 60 Egeblad `ep3` instances, one array task per instance. It uses the
repository's `packing_bounds` full integer relaxation, original flat profits and
free orthogonal rotations. Each task allows 900 seconds of solver time and
1,200 seconds including model construction; results are saved as JSON in
`results_EG3D_bounds/`. A wall-time fallback is explicitly identified in the
result. These are upper bounds, not feasible packings or exact certificates.
The cluster Python environment must contain NumPy and SciPy; `highspy` is
optional. The `packing-bounds-1.0.0` release directory is not needed.

`slurm_eg3d_bounds_rot.sbatch` runs the native enhanced binary bound model on
all 60 EP3 instances with rotations enabled. It computes an upper bound only;
it does not search for a packing. Prepare the compatible HiGHS 1.16.0 runtime
once on the cluster, then submit from the repository root:

```bash
source /home/mcaspar/.3DMHKP314/bin/activate
python3 3dkp_wendt1412/prepare_native_bounds_runtime.py
sbatch slurm_eg3d_bounds_rot.sbatch
```

Runtime preparation requires CMake and a C++17 compiler. The batch job also
needs GMP development headers and Python development headers to build the
native bounds extension on first use (cached per node). Results are written to
`results_EG3D_native_bounds_rot/<array-job-id>/`, one JSON per instance.

For exact packings of the 20 `ep3-20` instances, submit
`sbatch slurm_eg3d_opt.sbatch` from the repository root. Each array task runs
the Gurobi MILP with flat profits and free rotations, using eight CPUs and up
to 23 hours 50 minutes of solver time (24 hours of Slurm wall time). Results,
including verified placements, the dual bound and `proven_optimal`, are written
to `results_EG3D_opt/` (`dual_bound` is null if no finite bound is available).
A task exits unsuccessfully if optimality was not proven; the time limit does
not guarantee a proof. The cluster environment
requires Gurobi and a valid license.

For the same 20 `ep3-20` instances with rotations disabled, submit
`sbatch slurm_eg3d_nrot_opt.sbatch`. Each box is restricted to its input
orientation, and results are written separately to `results_EG3D_nrot_opt/`.

## Egeblad 2D exact optimization

Submit `sbatch slurm_eg2d_opt.sbatch` from the repository root for all 80
`ep2` instances in the paper (20 each with 30, 50, 100 and 200 rectangles).
The original-format inputs are in `Egeblad/ep2/`, mirrored from
[PackingSolver](https://github.com/fontanf/packingsolver/tree/759f8627b5e2652014644e23303a5249cb84ca05/data/rectangle_raw/egeblad2009).
The model maximizes the original item profits in one bin, permits 90-degree
rotations and does not impose guillotine cuts. Each task uses Gurobi, eight
CPUs, 16 GB of memory and a 23-hour-50-minute solver limit within 24 hours of
Slurm time. The cluster environment needs Gurobi and a valid license.

Results and verified placements are saved in `results_EG2D_opt/`. Check
`proven_optimal`: a time limit does not guarantee a proof, and an unproven
task exits unsuccessfully after writing its incumbent and dual bound (null if
unavailable). Larger instances may need substantially more time or memory.

For the EG2D SA scripts, set `EG2D_SA_MOVE_PROFILE=orient2` when submitting
`slurm_eg2d_SA_rot.sbatch` or `slurm_eg2d_SA_nrot.sbatch` to use the orient2
weights. The default retains the baseline weights; the orientation move is
disabled for non-rotating instances.

## Beasley 2D exact optimization

Submit `sbatch slurm_beasley2d_opt.sbatch` from the repository root to process
the 210 instances in `Beasley/ngcutfs1.txt`, one per task. The model uses
original profits and copy limits, permits non-guillotine packings, and forbids
rotations. It solves the integral area-only 1D knapsack from Eq. (9) of
Egeblad and Pisinger (2009), then checks selected sets geometrically and cuts
only proven-infeasible selections. This is an exact method, but a 24-hour
Slurm limit (23 hours 50 minutes of optimization time) does not guarantee an
optimality proof. A greedy packing provides an initial incumbent. Each task
requests eight CPUs and 16 GB and needs Gurobi.

Per-instance JSON files are written under `results_Beasley2D_opt/<array-job-id>/`.
They include the exact 1D optimum when proved, incumbent placements, dual bound,
proof status, and percent deviation `100 * (1D - value) / 1D`. Unproven tasks
exit unsuccessfully. A dependent summary job writes `summary.json` with the
mean deviation, timings, proof count and missing instances; it includes
time-limited incumbents and identifies incomplete results. The paper's Table 3
time measures time to the best heuristic solution, so exact-solver times are
not directly comparable.

## Beasley 2D simulated annealing

Submit `sbatch slurm_beasley2d_SA_nrot.sbatch` to run the standalone
Anchor-SA solver without rotations on all 630 instances. Each array task
uses a 30-second budget and writes an audited JSON result to
`results_Beasley2D_anchor_SA_nrot/<array-job-id>/`. Override the budget with
`sbatch --export=ALL,BEASLEY2D_ANCHOR_SA_SECONDS=60 slurm_beasley2d_SA_nrot.sbatch`.
The job compiles the solver with capacity for 4,096 boxes and requires `cc`.

Submit `sbatch slurm_beasley2d_SA.sbatch` for fixed-orientation packings of
the 210 instances in each of `ngcutfs1`, `ngcutfs2` and `ngcutfs3`. Each task
runs SA for 30 seconds; results and a dependent summary are written to
`results_Beasley2D_SA_nrot/<array-job-id>/`.
The summary reports mean deviation from the integral 1D knapsack bound and
average time to the best solution. Matching the bound proves optimality;
other SA solutions are not necessarily optimal.
Move sampling draws at most 12 candidates without shuffling the entire list;
random seeds do not reproduce the search trajectories of older versions.

Submit `sbatch slurm_beasley2d_SA_rot.sbatch` to run the 210 instances in
each of `ngcutfs1`, `ngcutfs2` and `ngcutfs3` with rotations enabled. In
both jobs, tasks 0-209 run `ngcutfs2`, 210-419 run `ngcutfs3`, and 420-629
run `ngcutfs1`.
Results and a dependent summary are written to
`results_Beasley2D_SA/<array-job-id>/`.

The rotation and non-rotation SA scripts default to the `tuned` move profile.
Both also support `orient2`, for example:
`BEASLEY_SA_MOVE_PROFILE=orient2 sbatch slurm_beasley2d_SA_rot.sbatch`.
The orientation move is disabled for non-rotating instances. Each result
records the profile, move weights and seed. Set `BEASLEY_SA_SEED_OFFSET` to
an integer to try another seed; use the same offset for paired baseline and
2-opt jobs. Compare multiple seeds with the same time budget before drawing
conclusions.

Both Beasley jobs use the C decoder by default. Compile it on the cluster
before submitting a job:

```bash
gcc -O3 -std=c99 -shared -fPIC sa_2d_decoder.c -o sa_2d_decoder.so
sbatch slurm_beasley2d_SA.sbatch
sbatch slurm_beasley2d_SA_rot.sbatch
```

The jobs fail if the library is missing. To use the Python decoder instead,
set `BEASLEY_SA_DECODER=python` in the submission environment. An existing
`SA_2D_DECODER_LIBRARY` can override the default library path for C runs.
The decoder rejects unsupported instances rather than silently changing the
packing model. Both Beasley result JSON files record the decoder used.
Rebuild the library after updating `sa_2d_decoder.c` to enable native scratch
buffer reuse. The fixed-orientation launcher also records `effective_move_weights`
(after removing impossible operators) and `evaluated_neighbors_per_second`
((accepted + rejected) / elapsed SA seconds, excluding no-move draws from the
numerator). Skipping impossible operators changes the random draw sequence, so
the same seed need not reproduce a trajectory from an older solver version.
To test the compiled decoder against Python, run
`SA_2D_TEST_LIBRARY="$PWD/sa_2d_decoder.so" python -m unittest test_sa_2d_decoder`.

## CS instances

Submit `slurm_cs.sbatch` from the repository root to run one SA task per CS
instance, with 1,000 seconds of search per instance. Reports and placements
are written to `results_CS_SA/`. The batch script uses the same cluster Python
environment as the other SLURM scripts.

`CS-SA.py` enforces rotation and weight limits, load bearing, full support and
multi-drop accessibility. It uses conservative single-box support and
non-overlapping destination bands. It lexicographically minimizes unloaded-box
cost, container cost, stops and occupied length; the original paper's
objective weights are not specified in the data. The reported raw metrics
should therefore not be treated as the paper's weighted table values.