# Packing bounds panel

Open **Bounds** beside **Heuristics**. The panel uses the Configuration instance
and **Allow box rotations** setting. Select one container (Trucks = 1).
**Full bound stack** is the default. Restart the GUI after updating the code.

## Methods

| Method | Constraints |
| --- | --- |
| Volume | Original volume capacity |
| Grouped cubes | Recursive cube dissection, projection, clique and threshold-product rows |
| Original boxes | Threshold products with shared orientation choices |
| Combined cubes + boxes | Both preceding geometric families, with original volume |
| Combined + floor products | Combined baseline plus mixed threshold/floor products |
| Combined + rounding products | Previous stages plus strengthened rounding products |
| Combined + data tightening | Previous stages plus exact data-dependent axis capacities |
| Full bound stack | All stages plus incompatible orientation pairs and greedy item cliques |

The four new methods are cumulative: each retains all earlier constraints.
Every row shares the same item-orientation variables. With rotations disabled,
only the original feasible orientation is used. Data-dependent capacities use
the union of lengths from all allowed feasible orientations. Dominance pruning
uses exact integer comparisons, including arbitrary-precision cross-products
when comparing product rows against the original volume row.

Choose **Integer (binary)** or **LP (continuous)**. Binary models retain integer
selection/orientation choices but relax geometric placement; LP additionally
allows fractional choices. Neither computes a feasible packing. An Optimal
status certifies the necessary-condition model, not the geometric optimum.

**Upper bound** bounds maximum revenue. **Model value** is a feasible objective
of the relaxed model, not a feasible packing profit. A time-limited incumbent
is never used as an upper bound. Integer-profit MIP upper bounds are rounded
down with a numerical tolerance; decimal profits retain decimal upper bounds.
Solver results use floating-point arithmetic, not exact rational certification.

## Running and exporting

Use **Run selected** or **Run all families**. Build and solve progress is shown.
Every family has its own solver time limit; startup and construction add time.
**Stop** terminates the active worker and cancels remaining families during
construction or optimization. The GUI remains responsive and does not replace
the current packing. A wall-time guard terminates a solver that overruns its
limit by five seconds and reports the fractional-volume fallback explicitly.

Time-limited results use a finite MIP global dual bound, an LP dual certificate
when available, or the volume fallback. Independently time-limited solves can
return nonmonotone upper bounds even though the exact nested model optima are
monotone. Run longer to compare their optimal values.

**Export JSON** includes method, mode, orientation policy, instance name, upper
bound, model value, status, rows, variables, construction time, total time,
solver backend, bound source, and stage statistics. All-empty instances return
zero without requiring numerical dependencies.

## Code and solver dependencies

- `packing_bounds.py`: input preparation, baseline models and solver interface.
- `packing_bound_stack.py`: mixed functions, exact axis-capacity DP, products,
  conflicts and cumulative sparse model construction. Self-contained within this
  project; it does not import benchmark scripts or their data directories.
- `packing_bounds_panel.py`: method selection, worker lifecycle, cancellation,
  progress, watchdog and JSON export.

Install into the Python environment used to launch the GUI:

```sh
uv pip install --python .venv/bin/python -r requirements-bounds.txt
.venv/bin/python gui.py
```

New integer methods prefer standalone HiGHS through `highspy` (the same backend
family used in the latest benchmarks). They fall back to SciPy/HiGHS if highspy
is absent. Existing methods and LP solves use SciPy/HiGHS. The GUI uses sparse row generation for the new integer methods, adding violated
constraints until a restricted optimum satisfies every full-model row. All
solves share one time budget inside the existing cancellable worker; no nested
processes are created. Restricted incumbents are validated against the full
model before reporting. LP solves use every row. Exact model optima match the
benchmark formulations; timing and time-limited solver bounds may differ.

Dependencies are loaded by the worker, so the rest of the GUI can start without
them. These remain single-container **3D** revenue bounds. Weight and routing
constraints are relaxed. Dimensions must be positive integers within the
supported numeric range, and oversized items are excluded according to the
rotation policy. Negative/nonfinite revenues are rejected.

Tests:

```sh
.venv/bin/python -m unittest test_packing_bounds test_packing_bound_stack -v
```
