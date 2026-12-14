# Native bounds verification evidence

The original Python baseline is preserved in `reference/`; final C++ source is in `src/`. The version used in the initial repeated/optional benchmark is preserved separately as `reference/native_bounds_benchmarked.cpp`. Source hashes distinguish these versions. The final source is benchmarked in `results/release.json` and `results/legacy_panel.json`.

Read [the benchmark report](results/BENCHMARK_REPORT.md) and the application's [native backend guide](../../NATIVE_BOUNDS.md).

To reproduce, use the application virtual environment. From this directory:

    ../../.venv/bin/python build.py
    ../../.venv/bin/python test_native_bounds.py
    ../../.venv/bin/python legacy_panel.py
    ../../.venv/bin/python benchmark.py --subset --repeats 3
    ../../.venv/bin/python benchmark.py --subset --optional

Run timing panels sequentially. Scripts overwrite their result JSON/log files when redirected, so copy the evidence directory first if preserving the recorded run. Compilation, imports, and solver warmup are excluded from timing. The compilation helper targets the tested macOS/GMP layout; the production loader supports configurable GMP_PREFIX.
