# Native bound stack: end-to-end search benchmark

Start with `results/SEARCH_BENCHMARK.md`. Per-run metrics are in
`results/metrics.csv`, paired comparisons in `results/pairs.json`, and complete
search events, packings, certificates and solver counters in `runs/*.json`.

This compares the native stack before and after persistent LP reuse and exact
duplicate compaction. It does **not** compare native against Python. Integrated
search uses the production runner. Decomposed search uses archived
packing-bounds-1.5.0 with a common experiment-only enhanced-stack adapter for both
versions; it is not an as-deployed historical comparison. No production solver
files were changed by this experiment.

Each of six instance/rotation cases is run with both models and both native
versions: 24 serial runs, seed 0, one worker, a 60-second total budget. The root
LP uses the production five-second allowance. The previous kernel benchmark
used a longer per-LP allowance, so its speedup is not an end-to-end prediction.
The main panel has one repetition per case; five additional timing repeats check the solved fixed 60-item decomposed case. Branches are CP-SAT branch counters, not a
count of unique branch-and-bound nodes.

## Reproduction

Use a copy of this directory so recorded results remain intact. Remove generated
`runs/` and `results/`, recreate those two directories, then run these scripts
with the application virtual environment (Python 3.14 and the package versions
recorded in `protocol.json`):

```sh
python build_engines.py
python preflight.py
python run_all.py
python verify_results.py
python repeat_proof.py
python summarize.py
python plot.py
```

`build_engines.py` targets macOS with clang++ and GMP installed under
`/opt/homebrew`; adapt include/library paths for another host. The extension
initializes the C API from the installed HiGHS library. Binary artifacts are
platform and Python-ABI specific. For an audit of existing results, run only
`verify_results.py`; rebuilding binaries changes their recorded hashes.

`protocol.json` freezes all solver source, native engines, headers, inputs,
benchmark harness and package versions. There was no Git metadata in the
available application directory; SHA-256 hashes identify the compared versions.
`original/decomposed_exact.py` preserves the untouched archive runner;
`snapshot/decomposed_archive/exact.py` contains the common adapter.
