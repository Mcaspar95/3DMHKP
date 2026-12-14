# Native bound computation

The application's default bound backend is C++17 with GMP exact arithmetic and direct calls to the HiGHS C API. `packing_bounds.run_bound`, `packing_bound_stack.build`, and the candidate module's `strengthen`, `certified_lp`, and `exact_volume_upper` dispatch to this engine. Integrated search also obtains its orientations from the native engine. The original Python implementation remains available explicitly with `PACKING_BOUNDS_BACKEND=python` for differential testing. Native failures raise an error; they do not silently select Python.

## What runs natively

- Cube dissection, threshold maps and Cartesian products, projection/cardinality rows, box orientations and orientation ownership.
- Floor and rounding maps, exact componentwise dominance and duplicate elimination, unbounded capacity tightening, mixed products, orientation conflicts and physical-item cliques.
- The complete default enhanced cascade: FS20, FS40, group-aware sequential lifting, lifted minimal covers, rational threshold maps and FS compositions.
- Optional SLP coordinate ascent with exact capacity repair, and CCM1 scales, with the same finite search limits as the reference implementation.
- Group multiple-choice dynamic programming and witnesses; full candidate separation, repeated LP solves, retained best certificates, binary row generation and full-row incumbent validation.
- Exact integer-profit volume dynamic programming and exact fractional-volume fallback.

Python still prepares instance inputs, marshals arrays/CSR matrices, returns result dictionaries/Fraction objects, launches the GUI worker, and builds the separate integrated geometry model. Low-level Python helper functions remain as reference code; production bound entry points bypass them. The extension uses Python's C API for binding and metadata, holds the GIL, and is not a standalone executable. There are no calls back into Python bound algorithms or Python solver methods. HiGHS is loaded from the installed `highspy` binary and invoked through its exported native C API.

## Arithmetic and validity

Row construction uses integers. GMP handles potentially large products before gcd normalization; checked 64/128-bit fast paths cover bounded cases. Exact dominance compares integer cross-products. Normalized coefficients and capacities must be below 2^53 and row activity below 2^60. Main model dimensions are positive integers at most 1,000,000; item/container volumes and total profit are capped at 2^50. Unsupported ranges fail explicitly instead of wrapping or silently rounding. Floating profits are treated as their exact binary floating-point values, as in the Python reference.

For normalized rows `A_r x / b_r <= 1` and `0 <= x <= 1`, any nonnegative rational multipliers lambda give the upper certificate

    sum_r lambda_r + sum_j max(0, p_j - sum_r lambda_r A_rj / b_r).

HiGHS supplies numerical candidates. The engine converts dual multipliers to rational numbers with denominator limit 10,000,000, then computes that expression exactly using GMP. This remains a valid bound even when the candidate multipliers are inexact. Missing duals/timeouts retain an earlier certificate or the trivial profit bound. Exact volume bounds provide another fallback. Conversion of a rational upper bound to floating point rounds outward.

The solver itself is not an exact-arithmetic LP/MIP solver. Binary-mode global dual bounds and optimal status still rely on HiGHS' numerical solver contract, as before. Full-row feasibility of a rounded binary incumbent is checked with exact integer arithmetic; an incumbent is used as an upper bound only after the restricted model reports optimality. Integer-profit global dual bounds are conservatively rounded up before intersection with certified bounds. This port does not implement a proof checker for MIP optimality.

Floating-point scores choose which valid cuts to generate. Their reduction order and solver time limits can affect the sequence/selection of cuts, without invalidating the exact rows or certificates. Consequently, universal bitwise equality of heuristic trajectories across platforms, BLAS implementations and timed runs is not promised.

## Build and use

Requirements: the application's Python environment with NumPy, SciPy and highspy; a C++17 compiler; GMP headers and libraries. On macOS install GMP with `brew install gmp`; on Linux use the distribution's GMP development package. `GMP_PREFIX` can select an alternate installation. Vendored pybind11 3.1.0 headers include their BSD license. The tested platform is macOS arm64; other platforms are not yet validated. The dynamic loading code requires POSIX `dlopen` and a 32-bit HiGHS integer ABI.

`native_bounds_build.py` uses the existing content-addressed compiler cache. It hashes source, headers and compiler settings, compiles atomically, and loads the resulting extension. First use includes compilation; warm use reuses the cache. To warm it before a timed run:

    .venv/bin/python -c 'import native_packing_bounds'

Default backend: `PACKING_BOUNDS_BACKEND=native` (also used when unset). Explicit reference backend: `PACKING_BOUNDS_BACKEND=python`. Invalid names raise an error. The application must be restarted to reload edited modules in an already running process.

The production enhanced-root LP allowance remains five seconds per solve, further limited by an integrated-search deadline. `PACKING_BOUNDS_LP_SECONDS` is an explicit native diagnostic override, not a shared Python setting. Benchmark scripts apply the same override to the frozen Python reference. SLP's auxiliary LP allowance remains 0.5 seconds. GUI model construction and solver time retain their existing accounting; integrated bound setup is charged to the search deadline. Warm compilation occurs outside per-solve budgets in tests.

## Validation and timing

See [the benchmark report](experiments/native_bound_port_20261206/results/BENCHMARK_REPORT.md) and its JSON logs for the tested parity scope, all timings, exceptions and source/input hashes. Construction-only timings are distinct from timings including numerical LP solves. Neither measures end-to-end geometric search speed.

## Enhanced LP reuse and exact duplicate compaction

The enhanced cascade now retains one native HiGHS model and adds only new rows between separation rounds, allowing the solver to reuse its basis. Each solve still produces an independently reconstructed GMP rational upper certificate. The root LP keeps the same objective, variable bounds, family order and separation limits.

The solver also keeps only the first representative of exactly proportional rows. Integer gcd normalization computes a hash, followed by exact 128-bit cross-product comparisons to verify every match. Hash collisions cannot remove different constraints. Coefficient/range checks from the bound engine ensure those cross-products fit. The full public matrix is retained; dual multipliers are mapped back to original row indices and omitted duplicate rows receive zero multipliers. This preserves the exact LP feasible set, rather than approximating the constraints or applying a floating-point redundancy tolerance.

HiGHS' run clock accumulates across solves. The persistent model adds the previous run time to each new allowance and caps the solve by the remaining external deadline after row setup. This avoids accidentally consuming the entire allowance on the first solve. Original certificates and safe timeout fallbacks remain in place.

Both optimizations default to enabled. For comparisons, `PACKING_BOUNDS_REUSE_LP=0` restores independent cold LP solves. With reuse enabled, `PACKING_BOUNDS_COMPACT_LP=0` disables duplicate compaction. These switches affect enhanced root separation; standalone LP/MIP solves and optional SLP axis subproblems retain their own solver instances. `PACKING_BOUNDS_BACKEND=python` still selects the original Python reference implementation.

A different numerical basis can change the primal point used to select cuts and the rationalized dual multipliers. Bitwise row/certificate parity is therefore not guaranteed. Exact certificate arithmetic and bound validity are preserved; the report records raw certificate differences and compares the resulting integer upper bounds.

Native profiling is available without Python callbacks inside the mathematical work:

```python
import native_packing_bounds as nb
nb.core.profile_start()
try:
    p, A, b, metadata = nb.build(C, items, True, 'enhanced')
finally:
    totals = nb.core.profile_stop()
solves = nb.core.profile_records()
```

Profiling is disabled by default and stored per thread. Timers cover base construction, pool expansion, cut separation, solver setup/run/extraction, exact certification and CSR output. Each solve record includes full/solver row counts, status and simplex iteration count. Expansion timers are inclusive; in optional SLP runs they overlap the nested LP timers and should not be added together as exclusive categories.

See the [profiling and optimization report](experiments/native_bound_profile_20261206/results/PROFILE_REPORT.md) for paired Python/previous-native/optimized-native measurements, validity checks and remaining bottlenecks. These measurements cover the enhanced builder/cascade, not a complete geometric search or the additional final solve in a GUI `run_bound` call.
