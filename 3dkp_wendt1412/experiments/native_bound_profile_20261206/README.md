# Enhanced bound-stack profiling evidence

Read [the report](results/PROFILE_REPORT.md) for profiling, before/after timing, certificate verification and remaining limitations.

This directory contains a frozen previous native backend, the original Python reference, the final optimized C++ source, and raw evidence. Current application code is two directories above.

Using the application virtual environment from this directory:

    ../../.venv/bin/python build.py --baseline
    ../../.venv/bin/python build.py
    ../../.venv/bin/python benchmark_compare.py
    ../../.venv/bin/python benchmark_compare.py --repeats 1 --backends before after --optional --output optional.json
    ../../.venv/bin/python benchmark_compare.py --repeats 1 --backends before after --seconds 5 --output production.json
    ../../.venv/bin/python profile_stack.py --output current_profile.json

Run timing programs sequentially. They overwrite result files, so work in a copy if preserving the supplied evidence. The build helper uses the tested macOS/GMP layout and the application's vendored pybind11 headers. The production loader separately supports GMP_PREFIX.

`baseline/profiled.cpp` and `baseline/warm_only.cpp` preserve the intermediate instrumented sources for the initial ablation. Their legacy profiling binding accepted a list of records; the final profiler instead returns C++-stored records after the solve. The repeated three-backend benchmark uses the frozen uninstrumented original source and the final optimized source, with profiling disabled.
