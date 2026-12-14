# Current subset rerun: ep3-60, 900 seconds, seed 40

The new batch runs Persistent Search on the **20 journal ep3-60 instances**,
with **900 seconds each**, **seed 40**, and **four concurrent runs**. Expected
elapsed time is about 75 minutes plus overhead. Solver sources and inputs match
the first sweep; both are frozen again for this run.

[Live subset progress and saved solutions](experiments/persistent_ep3_60_900s_seed40/RESULTS.md)
are updated after each instance. The coordinator log is
`experiments/persistent_ep3_60_900s_seed40.log`.

```sh
.venv/bin/python benchmark_ep3_batch.py --size 60 --seconds 900 --seed 40 --workers 4 \
    --output experiments/persistent_ep3_60_reproduction
```

Resume this batch using:

```sh
.venv/bin/python benchmark_ep3_batch.py --resume \
    --output experiments/persistent_ep3_60_900s_seed40
```

The earlier 300-second, seed-42 sweep completed all 60 instances with zero failures.
The details below describe that earlier run. Both sweeps save validated results
incrementally and preserve original BKS files.

# Persistent Search: full journal ep3 sweep

The first batch covered all 60 JSON instances in `instances/Pisinger_Egeblad_09`,
excluding BKS files. Each instance receives 300 seconds of wall-clock search with
seed 42. Four runs execute concurrently, as requested. Expected elapsed time is
about 75 minutes plus startup and artifact overhead. CPU contention can affect
quality relative to the earlier sequential experiments.

[Live progress and saved solutions](experiments/persistent_ep3_300s_seed42/RESULTS.md)
are updated after each instance. [CSV results](experiments/persistent_ep3_300s_seed42/results.csv)
and [complete histories](experiments/persistent_ep3_300s_seed42/results.json) are
also saved incrementally. The coordinator log is
`experiments/persistent_ep3_300s_seed42.log`.

The batch runs as a detached process, independent of an open terminal. The
coordinator PID is recorded in its output directory.

Solver source and all inputs are frozen inside the output directory. Every JSON
input was checked against its source `.3kp` file before launch. All saved results
are reloaded through the BKS validator, checked with the strict incumbent
validator, and checked against an exact fractional-volume upper bound. Bounds
ignore geometric restrictions and are not known optima. No saved BKS seeds search;
original instance/BKS files are untouched.

To stop scheduling after the current four instances finish, create an empty file
named `STOP` in the output directory. To resume, remove `STOP` and run:

```sh
.venv/bin/python benchmark_ep3_batch.py --resume \
    --output experiments/persistent_ep3_300s_seed42
```

Resume uses the frozen manifest's instance list, budget, seed, and worker count.
It verifies frozen-file hashes and completed BKS files, skips valid completed
runs, and retries unfinished runs. An exclusive coordinator lock prevents two
coordinators from writing the same batch simultaneously. Individual failures are
recorded without aborting unrelated instances.

To reproduce in a new directory:

```sh
.venv/bin/python benchmark_ep3_batch.py --seconds 300 --seed 42 --workers 4 \
    --output experiments/persistent_ep3_reproduction
```

Use `--workers 1` for sequential measurements. A one-instance smoke test and a
four-worker/four-instance smoke test passed; resuming the completed smoke batch
performed no additional solver runs.
