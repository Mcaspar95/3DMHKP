# Persistent Search: Mohanty sweep

Run all 19 existing Mohanty JSON instances with 300 wall-clock seconds per instance,
seed 40 and four concurrent workers. This includes fleet instances 01–16 with their
existing routing costs and independent pure-packing variants 16a, 16b and 16c.
Solver seed 40 does not regenerate the instance coordinates.

[Progress and results](experiments/persistent_mohanty_300s_seed40/RESULTS.md)

The batch freezes solver sources, JSON inputs and original typed TXT sources.
Every JSON was checked against the source converter before launch. No saved BKS
seeds the search. Each saved solution is reloaded and strictly validated. Reports
include net objective, revenue, travel cost, served count and a fractional volume
upper bound pooling all vehicle capacities and ignoring geometry and travel.

Expected elapsed time is about 25 minutes plus overhead. Four concurrent workers
may produce different results from sequential runs within the same wall budget.

Reproduce in a new output directory:

```sh
.venv/bin/python benchmark_ep3_batch.py --suite mohanty --seconds 300 --seed 40 --workers 4 \
    --output experiments/persistent_mohanty_reproduction
```

A `STOP` file in the output directory stops further scheduling after active runs
finish. Remove it and resume with:

```sh
.venv/bin/python benchmark_ep3_batch.py --resume \
    --output experiments/persistent_mohanty_300s_seed40
```

The manifest controls resumed settings. Frozen hashes and completed solutions are
checked before resuming. The log is `experiments/persistent_mohanty_300s_seed40.log`.
