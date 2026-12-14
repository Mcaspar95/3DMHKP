# 300-second comparison with transition histories

Run requested on 2026-11-18. Scope: the 60-box pilot instance
`ep3-60-U-R-90`, seed 1, 300 seconds of search per method. The three methods
are `triple80`, `direct80`, and `transfer80` from the earlier experiments.
All initialize from identical seed-1 A/B/C permutations with fixed orientations.
Three separate worker processes run concurrently, each with its own 300-second
wall-time budget. The transfer probability remains 0.5 and guidance remains 0.8.
No parameter retuning, restarts, or rotations are introduced.

Both solvers now support optional `collect_history` and `progress_callback`
arguments. They record the initial state and every strict improvement to the
best feasible profit, with attempted-transition count and elapsed search time.
Attempted transitions include rejected moves. Logging makes no random calls;
fixed-transition tests verify that enabling it preserves search trajectories.
The initial and every improving event are flushed to per-method JSONL files.

`benchmark_axis_transfer_history.py` saves full final results and best packing
states, audits them with `audit_axis_transfer.py`, validates histories against
JSONL records, and writes `convergence.png`, `convergence.svg`, and `RESULTS.md`.
The plot has separate transition and wall-time panels, with curves extended
only to each method's actual endpoint. The common initial profit is marked.

Cooling is still driven by elapsed time. Thus the transition plot compares
progress per attempt under each run's time-based cooling trajectory, not at
matched temperatures or at a shared total transition budget. The earlier
1,000-proposal experiment remains the controlled equal-transition-budget view.
Native triple decoding and Python graph decoding differ in throughput; concurrent
CPU use can also affect throughput. One seed cannot establish statistical
superiority or characterize run-to-run variability.

Reproduce with a fresh output directory:

```sh
.venv/bin/python -m unittest test_search_history test_axis_transfer_sa test_direct_graph_sa test_critical_triple_sa
MPLCONFIGDIR=/tmp/axis-history-mpl .venv/bin/python benchmark_axis_transfer_history.py --seconds 300 --seed 1 --output experiments/axis_history_300s_new
```

Output: `experiments/axis_history_300s_seed1_20261118/`.

## Completed result

All three runs completed 300 seconds and passed saved-state and history audits.
Thirteen unit tests passed before launching the benchmark.

| Method | Best profit | Attempted transitions |
|---|---:|---:|
| triple80 | 493,184 | 728,306 |
| direct80 | 233,409 | 347,305 |
| transfer80 | 475,850 | 332,114 |

The transfer variant progresses faster per attempt over much of this trajectory,
but the triple method completes more than twice as many attempts and finishes
with the highest profit. Time-driven cooling means equal transition counts do
not correspond to equal temperatures. This is one paired seed, not evidence of
statistical superiority. Raw improvement events are also exported as
`improvements.csv` in the results directory.
