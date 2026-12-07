# Standalone 3DKP bound stack

The current application bound stack, extracted on 7 December 2026. C++17/GMP
computes the bounds, conservative scales, exact row reductions and rational LP
certificates. HiGHS supplies numerical LP candidates through its native C API.
Python provides input/output, sparse-array marshalling and an explicit reference
backend. This package has no GUI, routing, geometric-search or application-directory
dependency. It is a Python package backed by C++; it is not a standalone C++ CLI.

## Install

Use Python 3.10 or later, a C++17 compiler, and GMP development headers/libraries.
On macOS: `brew install gmp`. On Debian/Ubuntu: install `g++ libgmp-dev python3-dev`.
Set `GMP_PREFIX` for a nonstandard GMP installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m knapsack_bounds.cli examples/tiny.json
python -m unittest discover -s tests -v
```

First native use compiles into a content-addressed temporary cache. Installation
ships source, including vendored pybind11 headers, so it needs no application tree
or prebuilt machine-specific extension. Read-only installed package directories
are supported. The tested platform is macOS arm64, Python 3.14, HiGHS 1.16.
Linux is supported by the build design but has not been tested in this extraction;
Windows is not supported by the current POSIX dynamic loader. The HiGHS native
interface requires the 32-bit integer ABI. Dependencies are restricted to the
currently tested HiGHS minor version; other versions require validation.

## API

```python
from knapsack_bounds import build, certified_lp
items = [((2, 2, 2), 8), ((2, 2, 2), 7)]
p, A, b, metadata = build((3, 3, 3), items, rotate=True)
upper, relaxation, certificate = certified_lp(p, A, b, seconds=5)
print(upper)  # fractions.Fraction; an exact upper certificate
```

`build` defaults to the enhanced cascade. Stages are `floor_mixed`,
`rounding_mixed`, `data_mixed`, `full`, `enhanced`. The default extra families are
FS20, FS40, group-aware lifting, covers, and composed rational/FS maps. Optional
`slp` and `ccm1` families remain available through `candidate_families`; inspect
`FAMILIES` for the exact accepted names. `run_bound` retains the volume, cube,
box and full-stack method/mode interface. `compact_rows` exposes the exact
owner-group row preprocessing used by CP models.

The native backend is the default. Set `PACKING_BOUNDS_BACKEND=python` explicitly
for the reference implementation. Native failures raise; there is no silent
fallback. `PACKING_BOUNDS_REUSE_LP=0` and `PACKING_BOUNDS_COMPACT_LP=0` disable the
native persistent LP and exact proportional-row compaction for comparisons.
The ordinary enhanced root LP allowance is five seconds per solve. The CLI's
`--seconds` applies to its final certificate solve, not the complete build.

## Exactness and limits

Integer/GMP row generation and rational reconstruction certify an LP upper bound
from any nonnegative dual multipliers, including approximate numerical duals.
This does not make HiGHS an exact-arithmetic LP/MIP solver. Binary-mode optimality
still relies on its numerical solver contract; there is no MIP proof checker.
See `docs/ENGINE.md` for the arithmetic ranges, cascade details and limitations.
It is an archived application document: links to application experiments therein
refer to the original application, not files included in this repository.

Original numerical range checks remain in force. Numerical cut-selection scores,
LP bases and wall-clock limits can change heuristic trajectories across platforms.
The tests compare exact helpers/rows, replay rational certificates, enumerate small
feasible patterns and compare the explicit Python reference. Enhanced trajectories
are not promised bit-for-bit identical.

## Provenance and export

`PROVENANCE.json` records original and packaged module hashes. The C++ source is
byte-identical to the installed application; internal Python imports were changed
to package-relative imports. Public convenience API, CLI and packaging are new.
`tests/test_extraction.py` additionally checks packaged/source semantic identity.
The source application had no Git metadata. This directory is a new Git repository;
no original commit history is invented. See `LICENSE.md` for licensing status.

To build distributable source and wheel artifacts:

```sh
python -m pip install build
python -m build
```
