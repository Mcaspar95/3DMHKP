Accelerated AnchorSA with adaptive reheating (2026-12-17)

Build the portable version with make or tune for the current host with
make anchor_native. The latter uses -march=native on x86-64. From this folder

  make anchor_native
  ./anchor_native --input inputs/ep3-20-L-C-90.txt --output NEW_DIRECTORY \
    --seconds 3600 --seed 1

Ordinary timed standalone searches default to adaptive reheating. The solver
starts with the first stage and enters subsequent stages only if time remains.
The following times are absolute, so a one-hour run uses the first three rows.

  Start (s)    Sample interval (s)    Reference temperature
          0                 1/300    31661.15
        300                  0.01      747.74331197038316
        900                  0.04     1248.8678465730668
       3600                  0.12      674.83833905327072
      10800                  0.48     1314.5977332348073

Each target scales by total item profit / 633223, using 1 for a zero total.
Cool by a factor of 0.95 after three consecutive 100-sample windows without
a higher mean. At each new stage reset those statistics and take the higher
of the current temperature and the new target. Keep the chain and the best
packing. Neither constructive initialization nor exchange repair is enabled
by default.

Use --relaxation for the total-profit-normalized 60-U-R-90 relaxation curve,
with 20 equal-time bins across the requested duration. The curve was fitted
for one hour. Temperature changes are recorded in temperatures.jsonl.

Use --adaptive for plateau cooling without reheating or --reheat-plan FILE
for custom adaptive stages. Each row gives the elapsed start time, sampling
interval and target temperature, separated by whitespace. --temperature-plan
FILE uses the same columns for absolute temperature steps and ignores the
positive sampling interval. Choose only one controller. Explicit cooling
parameters or optional exchange mode retain the earlier behavior. Iteration
budgets use geometric cooling.

In the GUI select Anchor-Repair SA. Adaptive reheating and Relaxation share
the C decoder and schedule definitions with this executable. Select Manual /
cooperative for iteration limits, a temperature slider or population search.

The standalone executable and GUI engine support 1 to 1,024 rectangles or
boxes in one container, with nonnegative integer profits, no weights and no
routing. The limit includes rejected items. Choose one format per file.

  2D header    N width height
  2D item      customer_id width height profit

  3D header    N length width height
  3D item      customer_id length width height profit

Supply N item rows. The last axis of a triple is the depth for 2D detection.
If the container and every item have depth 1, the solver automatically uses
the same 2D search as for pairs. An item with a different depth keeps the 3D
search available even in a thin container. No separate executable is needed.

  ./anchor_native --input inputs/rectangles-12.txt --output NEW_DIRECTORY \
    --seconds 10 --seed 1

In 2D, anchor moves affect x and y only. Rotations swap width and height.
Use --no-rotations to keep the input orientation. The result.json dimensions
field is 2 or 3. Position and size arrays keep their existing three entries,
with z = 0 and depth 1 for rectangles. Use the accompanying audit.py,
anchor_input.py and repair_worker.py together to preserve orientation indices.
The GUI example is ../instances/rectangles-12.json.

The two engines share the proposal code, decoder and temperature schedules.
Each search allocates storage according to the actual instance size. Trial
and accepted states agree between proposals. Only the changed field or range
of order entries is copied to accept or undo a move. An accepted move swaps
layout caches and a successful exchange import rebuilds the active cache.

The decoder can reuse a previous placement or failure when the anchor,
orientation and preceding set of placed boxes agree, with identical geometry.
For each attempted box the cache stores the number of preceding placements
and its own placement index (or -1 on failure). If k distinct placed items
keep their geometry and all their old indices are below k, they form exactly
the old prefix of length k. Comparing this count with the cached count
replaces the fixed 128-bit item sets. Storage is linear in N.
The full decoder still validates imports. Compile with -DANCHOR_VERIFY for a
full reference decode and ordered geometry check of every changed proposal.

For container and item dimensions up to 32767, ARM64 uses NEON. GCC and
Clang x86-64 builds choose AVX-512BW or AVX2 at runtime. In 3D the x86
kernels process a 32-box mask at a time, using two 16-lane vectors for AVX2.
In 2D each slide tests only the transverse interval and reduces the nearest
bounds in vectors of 8 lanes on NEON, 16 on AVX2 and 32 on AVX-512BW.
Padded upper endpoints are zeroed for each decode. Larger coordinates,
other CPUs and -DANCHOR_SCALAR use full-width incremental decoding.
The result.json projection field reports neon, avx512bw, avx2 or scalar.
Use -DANCHOR_AVX2_ONLY on a portable x86-64 build to disable AVX-512.
See BENCHMARK_2D.md for rectangle measurements, BENCHMARK.md for 3D.
A faster search will make more proposals within a fixed wall-clock budget.
Only fixed-temperature or iteration-indexed comparisons with identical proposal
counts should be expected to reproduce the same state and RNG history.

Testing
  python3 tests/edges.py
  python3 tests/edges.py --avx2  # also exercise AVX2 on AVX-512 hosts
  python3 tests/edges.py --expect scalar
  python3 tests/check.py   # requires OR-Tools and a built anchor_sa
  python3 tests/temperature.py    # requires a built anchor_sa

The previous and baseline subdirectories contain the older exchange controls.

Historical notes from the exchange implementation follow.

Anchor-SA exchange-and-repack: larger retries (2026-12-04)

Build: make
Run: ./anchor_sa --input inputs/ep3-20-L-C-90.txt --output NEW_DIRECTORY \
  --seed 3 --seconds 900 --repair-python /absolute/path/to/python \
  --repair-worker /absolute/path/to/repair_worker.py --repair-retries
Python requires OR-Tools; the native engine requires POSIX and a C99 compiler.
Omit --repair-retries to use the previous repair policy. Omit both repair paths
for plain native Anchor-SA. Rotations default on; repair requires rotations.

New policy, enabled only by --repair-retries:
- Screen two ranked profitable exchanges for up to 5 seconds each.
- If screening returns UNKNOWN, retry that unresolved exchange for up to 25
  seconds before moving on. Among these two unresolved candidates, prioritize
  larger profit gain, then their original rank. Never retry proven INFEASIBLE.
- Each retry restarts CP-SAT with the same run seed and the larger allowance;
  it does not resume a saved solver. Stops on a feasible exchange proposal.
- Exchange calls have a hard 60-second wall limit, including process startup,
  imports, model construction, all screening/retry solves, encoding and native
  validation. Optional-selection repacking retains its 10-second call limit.
- All repair work is capped at 30% of the search budget (270 of 900 seconds).
  This is part of the 900 seconds, not additional time. No late result commits.
- Existing schedule unchanged: first call >=120 seconds, >=30 seconds without
  archive improvement, >=60 seconds after previous repair completion. Alternate
  exchange and optional-selection calls. Up to ten retained boxes may move in
  fixed exchanges; up to twelve incumbent boxes may move/remove in optional LNS.
- Remaining call/global/repair allowances always shorten solve limits. A 250 ms
  conversion reserve remains. Reaping can cause tiny clock overshoot; archive
  commits are checked against both call and global deadlines.
- Candidate ranking, random initialization, ordinary native moves, CP-SAT seed,
  one-worker solver setting, state import checks and adaptive cooling unchanged.
  The cooling controller samples the held current state while repair is running.
- Only instance and current archive are supplied to repair; no target scores,
  known solutions, BKS hints, or instance-specific branches are used.

Benchmark: 20-L-C-90, rotations, seeds 1/2/3, 900 seconds per run. Nine jobs on
separate physical cores on bisorossus: plain native Anchor-SA, frozen previous
repair implementation, and longer retries, all three seeds. Same start barrier.
Fresh controls are used to avoid comparing different simultaneous host loads.
The earlier three-seed results are also retained in the final comparison.

Accounting: result.json cpu_seconds is parent CPU; add repair_cpu_seconds for
total CPU. repair_wall_seconds includes waiting and repair work. steps counts
ordinary SA proposals only. Per-call request/response files preserve trial phase,
status, gain, allowed solve time and actual solve time. Each accepted packing
must round-trip exactly through the native decoder. The original controller,
packing and state audit is independently replayed after each completed run.

Source directories: src=current implementation; previous=frozen short-repair
control; baseline=frozen original native Anchor-SA. The GUI is not modified.
