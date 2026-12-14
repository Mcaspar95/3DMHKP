# Sequence triple versus native transfers

The active comparison excludes reversal-only search and defers MLX work.
Instance: `ep3-60-U-R-90`, fixed orientations, seeds 1/2/3, 300 seconds per
method and seed. The experiment has six concurrent processes with separate
wall-time budgets. This host reports four logical CPUs, so the searches share
CPU capacity; raw throughput should not be compared directly with earlier
serial microbenchmarks.

Both methods require native decoders. Their starting A/B/C permutations and
initial packings match within each seed. Guidance stays at 80%; native transfers
use a 50/50 mix of same-axis reversals and checked other-axis changes. Geometric
cooling remains 0.05 to 0.0001 times total profit over the 300-second budget.
No parameter tuning, restarts, or rotations are introduced.

The benchmark records all best-profit improvements by attempted transition and
elapsed time. It exports full final states, a CSV of improvements, source/input
snapshots and hashes, independent geometry/state audits, and history checks.
The summary plot shows mean best profit with seed min/max shading. Its transition
panel ends at the smallest completed transition count across all six runs,
avoiding extrapolation. Separate per-seed panels show the full observed runs.
Cooling is time-based, so the transition plot is not a matched-temperature test.

```sh
MPLCONFIGDIR=/tmp/native-pair-mpl .venv/bin/python benchmark_native_pair.py --seconds 300 --seeds 3 --workers 6 --output experiments/native_pair_300s_new
```

Use `--workers 1` for serial execution or another worker count for a different
contention setting. That changes the benchmark conditions and may affect both
transition counts and search trajectories under time-driven cooling.

A two-method smoke run with two seeds exercised native-backend enforcement,
parallel output isolation, the generalized two-variant audit, history validation,
and plotting before launching the full comparison.

Full output: `experiments/native_pair_300s_3seeds_20261118/`.

## Completed comparison

All six 300-second runs completed and passed independent reconstruction,
geometry, objective, pair-coverage, source/input-hash, and history audits.

| Seed | Sequence triple | Native transfers | Transfer gain |
|---|---:|---:|---:|
| 1 | 498,242 | 503,531 | +5,289 |
| 2 | 482,762 | 498,941 | +16,179 |
| 3 | 477,084 | 501,653 | +24,569 |
| Mean | 486,029.3 | 501,375.0 | +15,345.7 |

Native transfers win all three pairs; mean profit is 3.16% higher. Mean attempted
transitions are 960,048 for transfers versus 459,857 for the triple method, a
2.09x throughput ratio under this contention setting. The methods have broadly
similar progress across much of the common transition range, while transfers
advance substantially faster over wall time. This observation is consistent
with the throughput advantage contributing to the result, but time-driven
cooling prevents treating the transition plot as a controlled causal comparison.
Three seeds on one instance are encouraging evidence, not a general superiority
claim. No MLX work was performed.
