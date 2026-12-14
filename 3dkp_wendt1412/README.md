# 3D knapsack with profitable vehicle routing

The original `3dkp_cvrp.py` contains the exact Gurobi model.  For larger
instances, `metaheuristics.py` provides three Gurobi-independent alternatives:

- `genetic_algorithm`
- `simulated_annealing`
- `tabu_search`

All three use the same instance dictionary as the exact model.  A candidate
stores a truck assignment (`0` means rejected) and a global customer
permutation. The assignment defines each truck's candidate pool; the
permutation induces only its visit order. Each truck then solves a subordinate
profit-maximizing 3-D knapsack that chooses its own subset, orientations, and
positions subject to both geometry and weight capacity. Pools of at most 14
items use bounded branch-and-bound; larger pools compare several deterministic
greedy profit/density orders. Subproblem results are cached by container,
candidate pool, and weight capacity. Thus every returned solution is feasible
for the routing and packing constraints in the exact model.

The expensive greedy placement and directed 2-opt kernels automatically use
the in-process C implementation in `native_decoder.c` when a C compiler is
available. The compiled library is cached in the operating-system temporary
directory; no binary is written into the project. Set
`THREEDKP_DISABLE_NATIVE=1` to force the pure-Python fallback.

Decoded routes are polished with best-improvement 2-opt. Initialization
balances box volume and weight across candidate pools, while selection and
weight feasibility remain decisions of the subordinate knapsacks. This avoids
making master fitness depend on which item happened to be inserted first.

The GA uses whole-route crossover: one parent's complete vehicle load replaces
the corresponding load in the other parent, leaving displaced customers
unserved. This preserves packing feasibility while recombining selection and
partition decisions. Explicit selection mutation and a small random-immigrant
fraction prevent rapid population collapse. The GUI reports unique individual
count and the population's served-customer range; the plotted individual is
still the current generation's best.

## Usage

Because the original module name starts with a digit, this example loads it by
path:

```python
import importlib.util

from metaheuristics import genetic_algorithm, validate_solution

spec = importlib.util.spec_from_file_location("exact_model", "3dkp_cvrp.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)

instance = model.generate_trickpack_first10_instance(m=3)
solution = genetic_algorithm(
    instance,
    population_size=100,
    generations=500,
    mutation_rate=0.25,
    time_limit=60,
    seed=42,
)
validate_solution(instance, solution)

print(solution.objective, solution.routes)
for truck, placements in solution.packing.items():
    for p in placements:
        print(truck, p.customer, p.position, p.dims)
```

The other algorithms have the same return type:

```python
from metaheuristics import simulated_annealing, tabu_search

sa = simulated_annealing(instance, iterations=50_000, time_limit=60, seed=42)
tabu = tabu_search(instance, iterations=5_000, neighborhood_size=80,
                   time_limit=60, seed=42)
```

The GUI also exposes **Historical C GA** separately from the Python genetic
algorithm. This compiles and runs the original absolute-coordinate `SOURCE/GA.C`
with the historical parameter values as defaults. Population size, random and
heuristic mutation rates, crossover rate, selection pressure, niche size,
absolute/relative location coding, fitness scaling, and mutation annealing are
editable in the GUI. The C process streams its best packing and population
average every **Progress interval** generations, updating the same live 3-D
view used by the Python solvers. It is a pure,
single-container 3DKP solver, so it requires one container, zero travel
multiplier, and a positive time limit. If weights are present, its constructor
admits a geometrically fitting item only while the cumulative load remains
within `weight_capacity`; absent weights retain the historical behavior.

**Historical Hybrid GA** adds a weight-aware multi-vehicle master around that
packing engine. Item weight is enforced directly when the C constructor admits
a box. The master proposes relocations and swaps, reoptimizes only the affected
vehicles, and caches previously evaluated vehicle pools. Master transitions use
Metropolis acceptance on the combined packing-and-routing objective, allowing
temporary deterioration according to the master temperature while preserving
the best-ever fleet separately.
`Local search seconds` controls each affected vehicle optimization, while
`Master iterations`, `Master temperature`, and `Master cooling` control the
inter-vehicle annealing process.

Simulated annealing uses 50 concurrent chains by default, with random absolute
coordinates, orientations and assignments. Search layouts may overlap; their
objective includes penalties. Configure `penalty_mode="volume"` or `"profit"`,
`clip_bounds`, and the additional unclipped `boundary_strength` term. Excluded
boxes stay fixed; reinsertion proposes a fresh random position inside the
container and undergoes normal acceptance.

`absolute_backend="mlx"` explicitly selects the GPU path, which requires one
container, gamma=0, and no weight-capacity constraint. Native mode uses Python
workers (`parallel_workers=1` disables multiprocessing). CPU and GPU move mixtures
are different; an equal seed does not imply equal trajectories. The legacy
`absolute_relaxation_steps` control is not used to relax persistent SA coordinates.
Use explicit `mlx` rather than relying on that control to activate `auto`.

Original MLX SA has two operator schedules, selected by **MLX dispatch**:

- `staged` (default): movement/inclusion followed by a sparse rotation stage.
- `homogeneous`: one operator category for the entire population at each step.
  With `rotation_probability=p`, rotation-only steps occur with probability
  `p/(1+p)`, preserving the expected movement-to-rotation ratio of staged mode.
  At p=0.10 this is 1/11. Each chain chooses one box; rotation proposals still use
  total-energy Metropolis acceptance. The schedule is sampled reproducibly on
  the CPU without GPU synchronization between steps. This is probabilistic,
  unlike the balanced 1-in-11 blocks used in the scheduling benchmark.

Homogeneous dispatch activates MLX with `auto`, rejects an explicit native backend,
and is currently available only for original SA. The two force variants retain
their existing schedules. Setting rotation probability to 0 disables rotations.
The acceptance statistic measures movement/inclusion steps, excluding rotations.

**Volume penalty multiplier** (`overlap_penalty_multiplier`, default 1) scales
`1.1 * max(item revenue / item volume)` in the volume objective. It applies to
pair overlap and outside-container volume in native, original MLX and force SA,
including rotation and cooperative acceptance. The boundary-distance and weight
penalties are unchanged. Use 1 in profit mode; other values are rejected there.
For a controlled comparison, try 1, 2, 5 and 10 with other settings fixed.

**MLX single-axis move probability** (`single_axis_probability`, default 0)
selects single-axis Gaussian translations independently per individual and movement
step. Use 0 for existing 3D moves, 0.5 for a mixture, or 1 for exclusively single-axis
ordinary translations. The axis is uniform among x/y/z, and the Gaussian standard
deviation stays 3 per moved axis (no rescaling of total distance). Compaction bias,
when applied, follows this same axis. Rotation, inclusion toggles and fresh
reinsertion positions are unchanged. Overlap-directed proposals already use one
axis; their ordinary fallback honors this setting. Positive values require original
MLX SA and activate MLX with auto backend. Both dispatch schedules are supported;
force SA retains its existing moves. Axis masks are generated in batches on MLX.

**MLX overlap-directed probability** (`overlap_directed_probability`, default 0)
is the probability that a movement step uses the directed operator, shared across
the population. Try 0.25 initially. It is available in original MLX SA with either
schedule; a positive value selects MLX when backend is auto. Each individual
chooses one box uniformly, checks its active neighbors, and proposes the shortest
axis-aligned translation that separates it from one overlapping neighbor. With
clipping enabled, destinations outside the container are excluded. A small
float32 clearance is added. Directed proposals preserve inclusion; when no valid
separation exists, the original displacement/inclusion proposal is used instead.
The full energy change controls acceptance, since other overlaps may increase.
This is a biased optimization proposal without a Hastings correction, not an
exact equilibrium sampler. Neighbor checks are O(population * boxes) tensor
operations fused into the directed kernel; total-energy evaluation remains
quadratic in box count. No per-box Python loop or extra GPU readback is added.
The movement acceptance statistic includes directed steps. Zero preserves the
original random schedule and kernels. Compare feasible archived revenue as well
as overlap counts; higher penalties can favor dropping items.

All SA variants now maintain two archives: best penalized search state and best
feasible packing. GPU paths check complete geometry after movement and rotation
stages, save coordinates, dimensions and inclusion masks, and transfer the archive
at block boundaries. Candidates must pass the independent CPU geometry/route
validator before being reported as feasible. Native search and cooperative moves
also update the feasible archive. The archive never participates in the population
or influences proposal acceptance. Empty packing is the initial feasible fallback;
no constructive seed is injected into the search. At initialization and after each
block, Python also extracts a feasible subset from that block's best penalized
layout. Out-of-bounds boxes are removed; overlapping boxes are removed greedily
by lowest revenue per remaining conflict, followed by a feasible add-back pass.
Weight limits are enforced where applicable and routes/objective are rebuilt.
This is an approximation to minimum revenue loss, not an exact optimum. The
independent validator checks the result before archival. Coordinates, rotations,
and the search population remain unchanged. GUI status marks recovered subsets.
Penalties remain fixed; recovery adds one CPU conflict-graph pass per block.
Progress reports the number of distinct selected boxes involved in overlaps
(counting each box once, excluding mere face contact and boundary violations).
The block recovery source has its own count and overlap volume, separate from
the displayed individual's diagnostics; these are refreshed every block and
shown at the configured progress checkpoints.

Progress snapshots show the **current population best**, with separate
`best_feasible_solution` and `best_penalized_solution` fields and GUI status values.
The final returned `Solution` is the **best validated feasible packing**, which may
be empty if none with positive objective was found. Its `best_penalized_solution`
field retains the best penalized state for analysis. GPU floating-point archive
candidates that fail strict CPU validation are discarded, not repaired.

Chains synchronize every `cooperative_interval` steps (default 100). Each chain
proposes cooperation with probability `cotrans_probability` (default 0.1), importing
one box's assignment, orientation and coordinates from a peer. Newly activated
boxes get fresh in-container coordinates. Archive updates and reporting occur at
these boundaries; the live population display does not substitute the archive.
The extra geometric archive checks have a runtime cost: the earlier scheduling
benchmark did not include this complete validated archive, so its speedups should
not be interpreted as timings of this new end-to-end solver.

### Anchor-Repair SA

Select **Anchor-Repair SA** in Configuration and choose a **Schedule**.

- **Adaptive reheating** is the default in the GUI and the timed standalone
  solver. The temperature drops by 5% after three consecutive 100-sample
  windows without an improved mean. Stages begin at 0, 300, 900, 3,600 and
  10,800 seconds. Only stages starting before the time limit are used.
  A 300-second run completes before the first reheat. Set 3,600 seconds to
  reproduce the one-hour schedule with reheats at 300 and 900 seconds.
- **Relaxation** uses a monotone curve in 20 equal time intervals.
  Both automatic schedules scale temperatures by the sum of all item profits
  relative to the 60-U-R-90 reference. Use the full time limit for both.
- **Manual / cooperative** keeps the original iteration settings, live
  temperature control, optional constructive seed, routing and population
  controls. The default here is 50 chains with a cooperation probability of
  0.1 after each local round.

For either automatic mode choose a single-container instance, such as
`instances/Pisinger_Egeblad_09/ep3-60-U-R-90.json`, with one truck, zero travel
cost, integer profits, no weight capacity and **Allow truck 0** enabled.
The native solver starts one random chain. It honors rotations, the seed,
the time limit and Stop. It publishes progress without a Python call per move.

The Python API keeps the previous behavior when no schedule is supplied.
For an automatic schedule, pass `schedule="reheating"` or
`schedule="relaxation"`, `population_size=1`, `cotrans_probability=0` and a
positive `time_limit` to `anchor_repair_simulated_annealing`. See the
[standalone instructions](native_anchor_sa/README.txt) for builds, parameters
and the optional `--relaxation` flag.

The **Heuristics** tab runs constructors without metaheuristic search. Choose
one method or **Run all**, then select a result row to view its packing and
routes (which can also be saved with **Save BKS**). The table compares objective,
revenue, travel cost, served items, and elapsed seconds. Available methods include
the four greedy priority orders, combined knapsack constructor, AnchorRepair and
sequence-triple seed adapters, best-of-12 initializer, VLSI density/profit seeds,
and historical C HEUR1–4.

Heuristic runs use Configuration's instance, truck count, travel multiplier, and
random seed. The individual greedy variants share the same vehicle partition for
a fixed seed; seed adapters retain their original initialization behavior.
Times include setup and historical C compilation, so they are end-to-end times.
The solver time limit does not apply; Stop ends a batch after its current method.
Historical C constructors require a C compiler, integer dimensions and revenues,
and no weight capacity. Unsupported methods show an explanation when selected;
other methods in the batch continue. Every returned packing is validated.

`Solution` exposes `objective`, `revenue`, `travel_cost`, `served`, `routes`,
and `packing`.  The optional `time_limit` is in seconds.  With a fixed seed and
no time limit, runs are reproducible.

## Instance files

The bundled data is stored in `instances/trickpack_first11.json`. The GUI's
**Browse…** button selects any JSON file with the same structure:

The classic single-container `BL9`, `BL20`, `BL25`, `BL40`, `PL23`, and
`PL50` sources can be regenerated as JSON with
`uv run python convert_bl_pl_instances.py`. They retain the explicit source
revenues, use `gamma = 0`, and deliberately omit weights because the source
files specify no weight constraint. Compare HEUR1--HEUR4 and the constructive
decoder with the cooperative population SA using, for example,
`uv run python benchmark_bl_pl.py --iterations 5000 --seeds 1 2 3`.

`instances/Mohanty-instances/instance16a.json`, `instance16b.json`, and
`instance16c.json` are independent pure-3DKP derivatives of Mohanty 16. Each
contains the complete item pool and one of the original three containers;
routing is disabled. Their summed results may exceed the joint instance 16
result because item copies are independently available in every derivative.

```json
{
  "name": "Example",
  "m": 2,
  "gamma": 1.0,
  "container": [29, 18, 12],
  "coords": {"0": [30, 40], "1": [37, 52]},
  "items": {"1": [12, 18, 8]},
  "revenues": {"1": 800}
}
```

`0` is the depot. Every nonzero customer in `items` must also occur in
`coords` and `revenues`; customer IDs need not be consecutive. Dimensions and
coordinates are interpreted in consistent user-defined units. Travel costs
are generated as `gamma * Euclidean distance`. The truck count and gamma in
the GUI override the values stored in the selected file. `capacity_per_tour`
and `tightness` may be included as optional metadata. For heterogeneous fleets,
replace `container` with an explicitly enumerated `containers` object such as
`{"1": [10, 6, 16], "2": [14, 14, 14]}`; its keys must be consecutive
vehicle IDs starting at 1.

Programmatic callers can use `load_instance` from `instance_io.py`.

`instances/E-n51-30.json` contains the 50-customer Christofides–Eilon
benchmark. Original demand is retained as independent item `weights` with
vehicle `weight_capacity` 160. Within each reference route, customers sorted
by decreasing weight receive the Trickpack11 boxes sorted by decreasing volume
and the corresponding Trickpack revenues. The equal containers are
`(30, 18, 12)`: length 30 is necessary because the 11 boxes have total volume
6480 and tile that container exactly (they cannot fit in the original code's
volume-6264 `(29, 18, 12)` container). The five known optimal routes are stored
as `reference_routes`; their rounded EUC_2D cost is 521.

Run the regression test with `python -m unittest -v`.

## Exact single-container 3DKP in the GUI

In **Configuration**, browse to a JSON instance under
`instances/Pisinger_Egeblad_09/`. Select **3DKP Integrated B&B** for joint
selection and placement, or **3DKP Decomposed B&B** for an integer master with
geometric feasibility checks. Use one truck, zero travel multiplier, integer
profits and no weight constraints. Set **Allow box rotations** for the desired
mode. The older **Integrated Search** and **Exact Benders** remain separate
routing algorithms. The **Bounds** tab computes relaxations only.

Both new entries use the December EP3 worker and the same fresh greedy start.
The default budget is 3,600 seconds including construction, with one solver
worker and seed 0. You can shorten the budget for a diagnostic run. The native
enhanced portfolio uses FS20, FS40, lifting, covers and phi/compositions,
with LP reuse, exact compaction and a five-second limit per root LP solve.
The decomposed solver uses CP-SAT with the MIM fallback. Experimental
families, cumulative constraints, handoff and bar placement stay disabled.

**Progress** reports lower and upper bounds. Completed jobs show the validated
packing, final gap and status. Steps are summed CP-SAT branches. Use **Save BKS**
to save the packing. **Stop** cancels the 3DKP child and discards that unfinished
run. The depot sequence in the plot is for display only and has zero cost.

Install the normal GUI dependencies, `requirements-bounds.txt` and
`requirements-exact.txt`, with C++17 and GMP development headers. On Linux
follow the [benchmark setup](reproduction/README.md) through `bash setup.sh`
to build the private HiGHS 1.16.0 library. The GUI search worker detects the
default bundle's runtime. To use the same library for the Bounds tab or a custom
location, set `PACKING_HIGHS_LIBRARY` to the absolute path of
`vendor/highs-build/lib/libhighs_ep3.so.1.16.0` inside the bundle before starting
the GUI. Use highspy 1.16.0 in the GUI environment too.

## Graphical interface

Install Matplotlib if needed and launch:

```bash
python gui.py
```

The interface lets you select an instance JSON file and algorithm, edit its
main parameters, choose the vehicle count and travel multiplier, and set a seed or time limit. It
plots improving solutions as the search runs: routes appear at the top and a
3-D loading diagram is shown for every used truck.  The optimization runs on a
worker thread, so the window remains responsive. The **Stop** button cancels
Python searches and the hybrid master, and terminates an active historical C
child process. The best solution obtained before cancellation remains visible,
and another run can be started without restarting the GUI.

The live plot receives the current search state after roughly every 1,000
candidate evaluations (and once at initialization). For SA and Tabu this can
temporarily deteriorate; for GA it is the current generation's best. The
completion frame is explicitly labeled as the best solution found. Customer
dots use the same stable color as their corresponding boxes in the 3-D plots;
the depot is shown as a black square. Solver checkpoints use render
back-pressure, ensuring each intermediate frame is painted before the search
continues instead of being overwritten by a later queued result.

The progress history records textual checkpoints every 100 steps without
replacing earlier lines, while the more expensive Matplotlib view is redrawn
every 1,000 steps. For simulated annealing the history also reports the current
temperature; while SA is running, the temperature slider can override it
immediately. The final-best frame retains the terminal step and temperature.

## Saving and inspecting a best-known solution (BKS)

Use **Load BKS…** in the GUI's Instance panel and select a `*.bks.json` file.
The loader opens its associated instance, restores the instance's truck count
and travel multiplier, validates the saved solution, and displays the routes
and rotatable 3-D truck packings without running a solver. Stop any running
solver before loading. Loading does not seed subsequent solver runs.

After a solver finishes (or after stopping it), use **Save BKS…** in the
Instance panel to save its result as `*.bks.json`. If the result includes a
best feasible solution, that solution is saved. Infeasible results are rejected.
The save dialog lets you choose a destination and confirms overwrites. The
saved file preserves the run's truck count and travel multiplier, including
GUI overrides, and is validated before replacing an existing file.

`instances/TRP/E-n51-29.bks.json` stores a verified solution serving all 50
customers with five 29 × 18 × 12 trucks. Revenue is 14,500, travel cost is
548, and objective is 13,952. A 120-second exact Benders run found this
incumbent and an upper bound of 14,090 (0.9891% gap); optimality is not yet
proved. The run is also saved as `E-n51-29.exact.bks.json`. Previous solutions
are preserved as `E-n51-29.49-customer.bks.json` (objective 13,884) and
`E-n51-29.all-50.bks.json` (objective 13,840).

BKS files use format `3dkp-cvrp-bks-v1`, a relative `instance` path, an
`instance_sha256` fingerprint, and a `solution` containing `routes`, `packing`,
`served`, `revenue`, `travel_cost` and `objective`. Each packing entry has
`customer`, `position` and oriented `dims`. Keep the instance and BKS together
when moving them. Changed instances, invalid rotations, repeated customers,
non-finite coordinates, overlaps, out-of-bounds boxes, excess weight and
inconsistent totals are rejected before display.

## Exact optimization: logic-based Benders

Select **Exact Benders** in the GUI. It maximizes revenue minus travel cost,
allows customer rejection and reassignment, and starts from the adjacent
`<instance>.bks.json` when present and compatible with the current settings.
The plot and progress history show the validated incumbent, global upper
bound, relative gap, elapsed time and packing-cut count. **OPTIMAL** means a
proof was obtained; **TIME_LIMIT**, **STOPPED**, **MASTER_LIMIT**, and
**PACKING_LIMIT** do not. A limit returns the best validated feasible solution,
including the initial BKS if search found no improvement. The GUI does not
silently overwrite BKS files. Loading a BKS alone still does not run a solver.

Install the optional solver dependency in the same Python environment:

```sh
uv pip install ortools==9.15.6755
```

For a longer run with a saved result:

```sh
.venv/bin/python exact_benders.py instances/TRP/E-n51-29.json \
  --time-limit 3600 --workers 4 \
  --output instances/TRP/E-n51-29.exact-next.bks.json
```

The output is compatible with **Load BKS…** and records the run's proof status
and bound in the `solution` fields. The CLI refuses to overwrite an existing
output. A time limit is a search budget, not a promised time to optimality.
Building models and validating/writing results add a small amount of overhead.

Use `--no-rotations` to fix every box to its input dimension order (Python API:
`allow_rotations=False`). The packing cache and identical-box symmetry then
distinguish dimension order. Incompatible rotated BKS warm starts are skipped;
an explicitly supplied rotated incumbent is rejected. Rotations remain enabled
by default. Output JSON records `allow_rotations` at the top level.

BL40 was solved without rotations in approximately 0.6 seconds with four workers:
all 40 boxes fit, revenue and upper bound are both **45,331**, and the optimality
gap is zero. No Benders cuts were required. Independent integer-coordinate,
fixed-orientation and pairwise-separation checks are saved with the result in
`experiments/BL40_exact_no_rotations/`. Since all positive-revenue boxes fit,
their total revenue provides an elementary optimality certificate independent
of the solver's status. Reproduce with:

```sh
.venv/bin/python exact_benders.py instances/BL40.json --no-rotations \
  --time-limit 300 --workers 4 --output <new-result.bks.json>
```

The routing master is an OR-Tools CP-SAT model with one optional circuit per
truck, customer selection, weight and volume bounds. Separate CP-SAT packing
subproblems enforce all six orthogonal rotations, containment and pairwise
non-overlap. A proven infeasible assigned set S produces
`sum(y[k,i] for i in S) <= len(S)-1`; the cut also applies to every other truck
with identical container dimensions. A timeout never produces this cut.
Geometry is cached by container dimensions and multiset of box shapes.
Master and packing time slices grow when they fail to resolve a candidate.

This is **logic-based Benders decomposition**, not branch-cut-and-price: there
is no column-generation/pricing component. Cuts currently exclude whole
infeasible loads rather than minimal infeasible subsets, and master searches
restart between rounds, so this first exact implementation is a correctness
baseline, not a tuned large-scale VRP solver. It does not model unloading order,
support, fragility or stability constraints absent from the original model.

The exact solver requires integral dimensions, weights, capacities, revenues
and already-computed travel costs, and rejects fractional data rather than
silently rounding. `E-n51-29.json` satisfies this requirement. Integer packing
coordinates are complete here: fixing the separating axes of a continuous
orthogonal packing and compacting the induced difference constraints gives
integral coordinates for integral box dimensions. There is no positive
optimality-gap tolerance. A valid master upper bound equal to the feasible incumbent certifies optimality for
these modeled inputs. Small-case tests independently enumerate assignments,
routes and grid packings to check the optimizer.

The implementation uses OR-Tools CP-SAT's documented solution/bound statuses:
https://developers.google.com/optimization/cp/cp_solver

## Integrated Search

**Integrated Search** combines constructive seeds with affected-vehicle packing
repair, customer relocation/exchange, priority changes, and route improvement.
It supports validated warm starts and persistent Python sessions. The default
wall-clock budget is now **300 seconds** in the API, benchmark CLI, and GUI. The initial
benchmark targets E-n51-29 and journal ep3-60-U-R-90 with a 30-second wall-clock budget,
against an equal-time repeated constructor portfolio.
See [INTEGRATED_SEARCH.md](INTEGRATED_SEARCH.md) for the API and process-guarded
benchmark protocol. The GUI uses cooperative deadlines; the benchmark enforces
the cutoff in a separate process. The search operators are unchanged for the
300-second diagnostic runs.
The [journal-instance rerun](experiments/integrated_30s_journal/RESULTS.md) and
[earlier fleet pilot](experiments/integrated_30s/RESULTS.md) include validated saved
solutions and timing histories. The earlier ep3d single-truck results concern a
different dataset; the current default uses Pisinger_Egeblad_09/ep3-60-U-R-90.json.
The experimental **Persistent Search** GUI option adds geometry-preserving local
repair and stagnation-based restarts; see [PERSISTENT_SEARCH.md](PERSISTENT_SEARCH.md).
Its optional `repair_backend='mlx'` batches local insertion collision checks on
Metal across replacement customers, orientations, face corners, and retained
boxes. Select `mlx` in its **Repair backend** GUI field to try it; `native` remains
the default, and ordinary packing/routing retain their existing CPU kernels.
The [300-second seed-42 comparison](experiments/persistent_300s/RESULTS.md) reports
13,908 for the fleet and 560,767 for the journal single-truck instance with
Persistent Search, alongside the original solver controls and saved solutions.

The separate **Cooperative Persistent Search** GUI option adds four independent
members and peer-guided cavity repair under one shared runtime budget. Its
cooperation probability and time-share target are configurable. See
[usage and scheduling](PERSISTENT_SEARCH.md#cooperative-population-pilot) and the
[BL40 pilot](experiments/population_persistent_pilot/RESULTS.md). Geometric block
and whole-load transplants remain later experiments.

The [full journal ep3 sweep](EP3_BATCH.md) runs Persistent Search for 300 seconds
on each of the 60 instances, seed 42, with four concurrent runs. It saves a
resumable progress report, CSV results, histories, and validated BKS files.

The experimental **Sandwich Search** solver anneals customer partitions using
cached per-truck lower/upper-bound midpoints. Revisited allocations resume
Cooperative Persistent Search with retained geometry and separate feasible
archives; neighboring allocations inherit retained box coordinates. A single
truck uses the cooperative engine directly for its full budget. The returned
fleet is always the best validated feasible witness. See [design, API and validation](SANDWICH_SEARCH.md).

## Continuous fixed-orientation 3DKP experiment

`continuous_3dkp.py` adds projected Adam optimization of continuous positions and
inclusion strengths. `benchmark_continuous_3dkp.py` compares it with the existing
binary MLX SA and collective force-SA kernels on identical fixed-orientation,
single-truck, zero-routing instances. See [CONTINUOUS_3DKP.md](CONTINUOUS_3DKP.md)
for the objective, common feasibility extraction, timing protocol, and limitations.

### Fixed box orientations across methods

Uncheck **Allow box rotations** in the GUI's Run panel to use the dimension
order listed in the instance. This also applies to the constructive-heuristic
tab. Rotations remain enabled by default.

All public heuristic solver functions and `run_heuristic` accept
`allow_rotations=False`, as do the decoder/search-session constructors and the
Gurobi model builder. Alternatively, set `instance['allow_rotations'] = False`;
nested searches inherit it. An explicit API argument overrides that instance
setting without changing the caller's dictionary. No rotation means fixed
axis dimensions, not merely disabling rotation mutations. Initialization,
native/GPU proposals, repairs, historical C methods and exact packing searches
all obey the setting. `validate_solution` checks orientation legality.

The comprehensive BL40 runner uses this restriction throughout:

```bash
.venv/bin/python benchmark_bl40_no_rotations.py --seconds 300 --seeds 4
```

It compares the available GUI solver configurations (including native and MLX
SA separately), uses 20 candidates where populations apply, and runs four
processes concurrently. One-shot constructors are reported separately. The
Gurobi model is marked unavailable if `gurobipy` is absent. The runner never
loads an optimal BKS as a starting solution and never writes a BKS. Results,
independent geometry audits, source snapshots and plots are saved under
`experiments/BL40_all_methods_no_rotations_300s/`.

### Shared EP3 bound stack and integrated pilot (29 November 2026)

The bounds panel defaults to **Enhanced bound stack (v2)**. The existing
**Full bound stack** entry remains the explicitly labelled legacy v1 baseline.
Both fixed orientations and all six axis-aligned orientations use the same
`packing_bound_stack.build` generator. Historical experiment snapshots are not
modified by this integration.

`packing_bound_candidates.py` adds a finite selection of FS04 scales (through
k=40), finite-item group lifting seeded from old and new maps, lifted literal
covers, and sampled phi/composed maps. It separates products across the combined
axis-map pools. All prior rows are retained. Two rounds of at most 256 new rows
per family bound the work; this is not exhaustive product enumeration. The SLP
prototype remains available for research but is not enabled by default after
the stratified screen found no extra integer-UB improvements. Full bar/slice
column generation and graph-conditional LP pruning remain explicitly deferred.

The optional `ccm1` family implements PackingSolver's `f_ccm_1` cardinality
scales on the shared orientation variables. Each physical item contributes its
shortest qualifying medium length once to the axis cardinality pool. Large
lengths receive the number of medium items they displace. Folded length
breakpoints match the upstream family; no-medium pools and unit axes are
skipped safely. The reference implementation is pinned to upstream commit
`9ae71316e8856c0a312f06b61b536e44f37d0d5d` in the function's docstring.
Enable it with `candidate_families=DEFAULT_FAMILIES + ('ccm1',)` in
`packing_bound_stack.build(..., stage='enhanced')` or
`packing_integrated.solve(...)`, importing `DEFAULT_FAMILIES` from
`packing_bound_candidates`. It is available for benchmarking separately from
the default profile.

`benchmark_ccm1.py` compares the enhanced prefix with an appended CCM1 stage
and an equal-round control that continues separation using only the existing
pools. It saves matrices, exact rational LP certificates, source snapshots,
input hashes and per-case CSV results. The default screen has 36 cases;
`--full-suite` selects all 60 journal instances in both orientation modes.
`benchmark_ccm1_mip.py` checks the production binary relaxation wherever either
tail adds rows. Neither driver measures geometric packing search speed.

The 36-case run in `experiments/ccm1_cardinality_20261129/REPORT.txt` found one
root improvement: fixed `ep3-20-U-C-90`, 136,900 to 136,894, versus both the
baseline and equal-round control. Its binary relaxation still reaches 136,820
with either profile; the other 35 cases produce identical matrices. CCM1's
extra stage took 2.11 seconds total. It remains optional because this screen
found no stronger binary bound and no improvement with rotations.

```bash
.venv/bin/python benchmark_ccm1.py --output experiments/ccm1_cardinality_20261129
.venv/bin/python benchmark_ccm1_mip.py --screen experiments/ccm1_cardinality_20261129 --seconds 10
```

Rotations share one orientation choice per physical item across all inequalities.
Each numerically optimized axis scale is certified/repaired by an exact
multiple-choice knapsack DP. Root LP bounds have rational multiplier
certificates. Integer row products are formed with Python integers before
range-checked conversion. Solver incumbents of a relaxation are not geometric
packing certificates.

`packing_integrated.solve(data, seconds=60, variant='enhanced', initial=packing)`
uses the same bound generator and one CP-SAT worker. Variants are `v1`,
`enhanced`, `enhanced_cumulative`, and `hybrid`. The cumulative variant adds
necessary cross-sectional cumulative constraints, not unconditional non-overlap
of 2D projections. The hybrid computes the enhanced certified LP upper bound,
discards its additional rows, and passes only the rounded-down integer objective
cap to the original v1 CP-SAT model. Its bound computation counts toward the same
total deadline. If that cap does not improve the existing volume bound, the
resulting CP-SAT model is identical to v1 and only setup cost has been added.
`packing_geometry.py` supplies common initialization and independent integer
geometry validation. The total deadline includes setup, root bound work and
search; all variants use the exact volume-knapsack cap when its DP fits the
documented size limit, with an exact fractional fallback otherwise. A supplied
initial packing uses indices in `prepare_instance(data)['items']` after filtering.
The GUI's separately labelled solver limit retains its existing convention.

`packing_integrated.solve_search_handoff(data, seconds=3600, probe_seconds=60,
initial=packing)` instead obtains a global upper bound from a short full-enhanced
CP-SAT search, then transfers only that scalar cap into v1. Both phases use one
worker and the same original start; a single outer deadline charges all setup,
search and handoff work. Probe packings are retained for the final result but
are not passed as v1 hints or lower-bound constraints. Internal transfer checks
match the full prepared problem fingerprint and validate the source packing;
this is not an API for authenticating arbitrary external bound claims.
The focused rotation experiment is in `experiments/cp_bound_handoff_20261130/`.

Reproducible screening and pilot drivers, matrices, certificates, source hashes
and reports are in `experiments/bound_screen_pilot_20261129/`. The 36-case screen
is stratified across 20/40/60 boxes, five shape families and both orientation
modes; it is not the full 120-case experiment batch. The pilot uses identical
fresh starts for paired variants, fresh processes, one worker each and sequential
instances. Timeouts are compared by bound/gap, not reported as solved speedups.

The scalar-bound handoff experiment is in
`experiments/hybrid_bound_transfer_20261129/`. It records one-hour hybrid runs,
a concurrent v1/hybrid positive control followed by a full-enhanced control,
saved starts, model hashes, auxiliary
LP matrices and independently checkable rational certificates. Comparisons that
reuse the preceding one-hour baseline are explicitly labelled in its protocol
and report; they are not presented as concurrent controls.
Those handoff benchmarks freeze the v2.0 generator; the optional CCM1 addition
in the live v2.1 generator is outside their tested profile.

Relevant sources: [Fekete and Schepers (2004)](https://arxiv.org/abs/cs/0402044)
and [Belov et al. (2013)](https://doi.org/10.1007/s00291-011-0277-9).
The group lifting, cover and SLP implementations are our adaptations, not the
authors' code or a claim to implement every published conservative-scale method.

```bash
.venv/bin/python -m unittest test_packing_bounds test_packing_bound_stack test_packing_bound_candidates test_packing_integrated
```


### Native GUI heuristic acceleration (2 December 2026)

The existing GUI method names and search parameters are preserved. VLSI placement,
refill and compaction, CPU-SA overlap scoring, Persistent cavity insertion, and
sequence-triple preparation/decoding now use optional C kernels. Axis-transformed
Integrated decoders are reused. The native geometry paths retain Python references
for unsupported numeric ranges and compiler-free environments.

The Anchor-Repair GUI and standalone solver share the incremental decoder.
It reuses valid placements and failed attempts across proposals, with vector
overlap checks on supported ARM64 and AVX-512BW builds. It accepts 1–128 boxes.
Manual mode also uses the native single-chain engine for compatible settings.
Other manual configurations retain the general implementation.

Native executables/libraries are cached by source, headers, compiler identity and
flags in a per-user temporary directory; atomic publication permits concurrent
workers. Historical C GA/HEUR invocations reuse compiled binaries while retaining
separate per-run problem files and process/RNG state.

GUI search no longer waits for plot rendering. At most one packing snapshot and
one coalesced latest-status notification are pending; packing refreshes are at
most once per second. Final results are delivered separately and retained.

Set `PACKING_PYTHON_REFERENCE=1` before starting Python to use the retained reference
geometry and general Anchor loop for differential checks. The existing native
primitive decoder remains available in this diagnostic mode.

Validation commands (CPU-only):

```sh
.venv/bin/python -m unittest test_native_heuristics test_vlsi_sa test_metaheuristics
.venv/bin/python -m unittest test_persistent_search test_population_persistent test_integrated_search test_gui_progress
```

MLX/Metal execution requires an accessible Metal device. This acceleration does
not change the GPU kernels or claim equivalence of timed search trajectories;
fixed-work comparisons and independent packing checks establish CPU correctness.
