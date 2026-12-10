# Full 3DKP search reproduction bundle

This bundle reproduces the **8 December 2026 bisorossus Egeblad EP3 experiment**:
60 instances (20 each with 20, 40 and 60 boxes), both integrated and decomposed
search, and both fixed orientations and rotations: **240 runs, 3,600 seconds per
run**. The solver sources and benchmark worker/coordinator are unchanged from the
frozen experiment. The reproduction launcher and portable setup are new.

Unlike the earlier `knapsack-bound-stack-repository.zip`, this ZIP contains both
complete geometric search implementations, their oracles, all benchmark inputs,
the native bound engine, the Linux loader fix, regression tests and reference
results. It requires no application checkout, GUI, historical warm-start packing,
SCIP or Gurobi. Python orchestrates CP-SAT geometry and inputs/outputs; the bound
calculations run in C++17/GMP, with native HiGHS numerical LP candidates and exact
rational certificate reconstruction. This is not a standalone C++ executable.

## Start here: Linux

Use a fresh extraction of this directory. The reference environment is Linux
x86-64, **Python 3.14.10**, HiGHS/highspy 1.16.0, OR-Tools 9.15.6755, NumPy 2.5.5
and SciPy 1.18.1. All Python package versions are pinned in
`requirements-benchmark.txt`. Python itself must already be installed; setup does
not replace your system Python. Install the matching Python development headers.

On Debian/Ubuntu, install the compiler prerequisites (or ask your administrator):

```sh
sudo apt-get update
sudo apt-get install build-essential cmake libgmp-dev
python3.14 --version                 # must say Python 3.14.10 for the full run
bash setup.sh
.venv/bin/python reproduce.py quick
```

If Python 3.14.10 has another path, use
`PACKING_PYTHON=/path/to/python3.14 bash setup.sh`. Use `PACKING_BUILD_JOBS=8` to
change compiler parallelism; it does not change solver parallelism. Pip needs
network/package-index access. The exact HiGHS source archive is already bundled.
No precompiled extension or machine-specific shared library is required.

`quick` runs one real 20-box instance in all four model/orientation combinations,
with a 30-second budget each and two concurrent processes. Results and validation
are in `quick_runs/`. This is a diagnostic, not the one-hour benchmark. For a
broader check covering all sizes and both orientation modes:

```sh
.venv/bin/python reproduce.py quick --names ep3-20-F-C-50 ep3-40-U-R-90 ep3-60-F-R-50 --output-dir quick_all_sizes
```

Each quick output directory must be new, preventing accidental reuse of old
results. Every worker checks its final packing and reconstructs its root bound
certificate independently. Paired models must have identical initial packings.

## Run the full benchmark

```sh
.venv/bin/python reproduce.py full
```

This first runs the 38 regression test methods and the original six 30-second
stress pilots, then launches all 240 one-hour jobs. It uses the original queue:
up to **48 independent processes**, one solver worker per process, no size phase
barriers, 24 GiB free-memory reserve and a 200 GiB estimated active-memory cap.
Integrated rotating jobs have estimated weights 3/5/8 GiB for 20/40/60 boxes;
other jobs have weight 2 GiB. Bisorossus had 24 physical / 48 logical CPUs and
approximately 251 GiB RAM. Its reference batch took approximately four hours.

Use a comparable Linux server for a timing comparison. On a smaller server with
more than 24 GiB available memory you can explicitly reduce concurrency:

```sh
.venv/bin/python reproduce.py full --parallel 8
```

That preserves all per-instance search settings but changes the machine-load
conditions; it is not the original 48-process timing experiment. The launcher
rejects insufficient available memory before entering the queue. It does not
silently disable the memory guard or increase solver threads.

For a long unattended batch, for example:

```sh
nohup .venv/bin/python reproduce.py full > reproduction.log 2>&1 &
```

Do not launch a second coordinator in the same extraction while one is running.
After the original process has stopped, repeating the same full command resumes
validated completed jobs. Different source/runtime profiles are rejected; use a
fresh extraction for a different configuration. Failed jobs have logs in `logs/`.
`status.json` records progress, and `protocol.json` plus
`reproduction_profile.json` record the current run's environment and settings.

Outputs:

- `runs/*.json`: bounds, packing witnesses, elapsed time, CP branch counters,
  oracle outcomes, per-stage bound metadata and checked certificate records.
- `runs/*.cp.log` and `logs/`: solver traces and worker logs.
- `report_rows.csv`, `report_summary.json`: new results and summaries.
- `output/pdf/egeblad_ep3_bisorossus_updated_summary_20261208.pdf`: the original
  report format, including its comparison with the archived November 30 results.
  The frozen report retains its December 8 title/filename; current execution time
  and environment are in `protocol.json`.
- `comparison_dec08.csv`: direct new-minus-December-8 differences in runtime,
  branches, bounds and gap. You can regenerate it with
  `.venv/bin/python compare_reference.py`.

The reference 240 outcomes are isolated in `benchmark_reference/runs/`; they are
never used as warm starts or loaded as completed new jobs. The reference PDF and
summary CSV are in `benchmark_reference/` for comparison. The reference results
proved 44/120 integrated cases and 49/120 decomposed cases, with 51 distinct
instance/orientation settings proved by at least one current model.

## Exact benchmark portfolio and settings

**Use `reproduce.py`, not an all-options example from the previous export.** The
launcher overrides inherited `PACKING_BOUNDS_*` variables, disables native debug
logging, and verifies the hashes of the frozen code before running. It enforces:

| Setting | Value |
|---|---|
| Bound backend | `native` / C++17 + GMP |
| Stage / integrated variant | `enhanced` |
| Extra families, in order | `fs20`, `fs40`, `lifting`, `covers`, `phi_composed` |
| Enhanced LP allowance | 5 seconds per solve, capped by remaining search deadline |
| Persistent LP reuse | Enabled |
| Exact proportional-row LP compaction | Enabled |
| Enhanced separation | At most 2 rounds per family; at most 256 candidate cuts per round |
| CP-SAT / HiGHS workers | 1 each |
| CP-SAT seed | 0 |
| OMP / OpenBLAS / MKL / NumExpr threads | 1 each |
| Integrated | `packing_integrated.solve(..., variant='enhanced', seed=0)` |
| Decomposed | `solve_exact(..., stage='enhanced', master_seconds=3, oracle_seconds=3, seed=0, oracle_backend='cp-sat', oracle_large_placement_strategy='mim')` |

The base portfolio includes volume, box-threshold and cube-dissection rows,
orientation ownership, mixed floor/rounding/data-tightened scales, orientation
conflicts and physical-item cliques. The five-family enhancement follows these.
The full stack is built once. Integrated search transfers its scalar root cap
and materializes baseline/sparse/exact-certificate-support rows with exact row
reduction. Decomposed search lazily adds up to 128 violated bound rows per master
iteration. Rebuilding at each node, or materializing every row in the integrated
model, does not reproduce this experiment.

**Off:** SLP, CCM1, additional continuation passes, cumulative cross-sections,
hybrid/staged search handoff, the experimental bar oracle, external SCIP/Gurobi,
and historical warm starts. The archived source retains optional implementations
for completeness, but the verified launcher does not select them. `FAMILIES`
in the candidate module lists all supported research families; it is not the
default portfolio.

Use the two documented search entry points or the launcher. Unused experimental
source files are retained for provenance, not as additional supported APIs:
`packing_class_oracle.py` is an older prototype requiring the application's
`metaheuristics.Placement` type, and the SCIP/Gurobi adapters require their own
external packages. None is imported by the benchmark search configuration.

The literal `oracle_seconds=3` argument is preserved. In this frozen CP-SAT
path it is not a universal three-second oracle cap: ordinary CP-SAT oracle calls
can use the remaining outer deadline. Do not change that behavior when comparing.

The one-hour budget includes fresh deterministic greedy initialization, bound
and geometry construction, presolve, search and in-search witness validation.
It excludes imports, native compilation/loading, tiny solver warmup and the final
independent packing/certificate checks. `wall_seconds` uses this original timed
region. `branches` sums CP-SAT counters across calls; it is not a count of unique
geometric search nodes. Reported gap is `100 * (UB - LB) / max(1, LB)`.

## Linux fix and relocation

`src/native_bounds_build.py` supports `PACKING_HIGHS_LIBRARY`. Linux highspy wheels
can hide the C API, so `prepare_runtime.py` compiles the bundled official HiGHS
1.16.0 source with a 32-bit integer ABI and a private library name,
**`libhighs_ep3.so.1.16.0`**. The name avoids collision with OR-Tools' own HiGHS
library. It checks version/ABI and imports both engines together before writing
`runtime.json`. Do not substitute an arbitrary `libhighs.so`. Setup explicitly
sets `CMAKE_INSTALL_LIBDIR=lib` so the library is built at the expected path even
on systems whose default is `lib64`. Rerun `prepare_runtime.py` after updating
from an earlier setup script; the existing build directory can be reused.

The original patch is in `linux_loader.patch`, and the exact CMake name adapter
is in `highs_build_adapter.txt`. `runtime.json` is generated locally and contains
an absolute library path. After moving the extraction or recreating `.venv`, run:

```sh
.venv/bin/python prepare_runtime.py
```

The historical `benchmark_reference/runtime.json` is evidence only; never copy it
to the bundle root. No `/Users/admin` or bisorossus application path is needed at
runtime. Native compilation uses a per-user content-addressed temporary cache.

## Diagnostics, provenance and limits

```sh
python3 reproduce.py verify                       # standard library only
.venv/bin/python reproduce.py preflight           # regression tests only
.venv/bin/python reproduce.py smoke               # regression tests + six pilots
```

On macOS install GMP (`brew install gmp`), create a Python environment, install
the requirements and run `prepare_runtime.py`. The loader uses the highspy wheel
C API on macOS. Diagnostic commands can use `--allow-version-drift` when testing
another environment; differences are printed and quick results record them.
`full` deliberately rejects version drift and requires Linux. Windows requires
a Linux environment such as WSL2. None of these alternatives promises matching
wall-clock results on another platform.

`MANIFEST.json` records shipped-file SHA-256 values. `PROVENANCE.json` records the
source snapshot and packaging changes. The application did not have Git metadata;
source hashes identify this version. All files under `src/`, the inputs/tests,
and the frozen worker/coordinator match the benchmark protocol hashes. In
particular, `src/native_bounds.cpp` has SHA-256
`f22e1327fc250256bf907e48705048803962121811aa41e0a1e696830880ef45`.
`EXPORT_VALIDATION.json` describes the clean-extraction checks performed for this
release. See `LICENSE.md` for source and third-party licensing status.

Matching configuration is not a promise of bit-for-bit timed outcomes. CPU load,
compiler/library builds, numerical LP bases and deadline-dependent cut selection
can change paths and final gaps. Exact integer/GMP row generation and rational
certificates preserve bound validity, but HiGHS and CP-SAT are not wholly
exact-arithmetic solvers. UNKNOWN never becomes an infeasibility cut. The bundled
tests cover tiny exhaustive geometry and arithmetic checks; this packaging task
does not rerun the entire 240-hour-budget experiment.
