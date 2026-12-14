# Critical-edge reversals with checked axis transfers

Follow-up to `DIRECT_GRAPH_SA.md`, 2026-11-18. This experiment removes the
fixed pair-axis restriction by adding transfers to the direct graph solver.

## Move definition, fixed before the pilot

The pair-selection rule is unchanged: attempt critical guidance on 80% of
proposals, selecting an excluded box by profit/excess, a violated axis by excess,
and an edge from its binding predecessor paths. Otherwise select a random pair.
When no guided edge is available, fall back to a random pair.

After selecting the pair, `transfer80` chooses:

- With probability 0.5: reverse its edge on the same axis.
- With probability 0.5: move its separating edge to one of the other two axes,
  selecting uniformly among both directions on each axis (four possibilities).

Before inserting u -> v on the new axis, search that axis for a path v -> u.
If such a path exists, reject the proposal. Otherwise the transfer is acyclic:
removing the original edge cannot create a cycle, and the destination has no
return path. Full topological decoding additionally checks this condition.
Critical same-axis reversals retain the earlier theorem's safety assertion.

Exactly one separating constraint per unordered pair is maintained. Longest-path
coordinates satisfy all chosen constraints; boxes that exceed the container are
excluded from profit. No box rotations, restarts, reheating, or reinsertion are
added. The Metropolis acceptance objective remains profit alone.

`axis_transfer_probability=0` is the default in `direct_graph_sa.py`. It preserves
the previous random stream and fixed-proposal trajectory, verified against the
saved original implementation. The earlier experiment and reports remain intact.

## Comparison

Fresh runs of `triple80`, `direct80`, and `transfer80` on the same three instances,
with five paired seeds. Initial A/B/C permutations and decoded packings are
identical across methods. Geometric cooling remains 0.05 to 0.0001 times total
item profit. Execution is sequential with rotated variant order.

Two budgets: 1,000 attempted proposals and 3 seconds per run. Cyclic rejected
proposals count toward the budget. Setup is outside search timing. The timed
comparison includes implementation throughput (native triple decoding versus
Python graph decoding); equal proposals provide a second view of move quality.
These are short exploratory pilots, with the transfer probability fixed at 0.5
before inspecting results rather than tuned across settings.

```sh
.venv/bin/python -m unittest test_axis_transfer_sa test_direct_graph_sa test_critical_triple_sa
.venv/bin/python benchmark_axis_transfer.py --iterations 1000 --seeds 5 --output experiments/axis_transfer_moves_new
.venv/bin/python benchmark_axis_transfer.py --seconds 3 --seeds 5 --output experiments/axis_transfer_time_new
.venv/bin/python audit_axis_transfer.py experiments/axis_transfer_moves_new experiments/axis_transfer_time_new
```

The new tests compare destination reachability against full cycle detection for
all four transfer choices on random DAGs, check a specific cyclic transfer,
verify unchanged trajectories with transfers disabled, and exercise accepted
transfers and reproducibility. Every returned solution passes the project
validator. The standalone audit independently reconstructs graph coordinates
by iterative relaxation, verifies nonoverlap for the full layout, selected
profits, saved geometry, pair coverage, and axis-change counts.

Results and source/input snapshots:

- `experiments/axis_transfer_1000moves_20261118/`
- `experiments/axis_transfer_3s_20261118/`

## Fixed-proposal results

All 45 runs at 1,000 proposals passed independent audit. Both baseline variants
exactly reproduced all 30 previous fixed-proposal runs, including objectives,
accepted move counts, best search states, and saved packings.

| Instance | Triple80 mean | Direct80 mean | Transfer80 mean | Transfer vs direct W/T/L |
|---|---:|---:|---:|---:|
| ep3-20-C-C-50 | 62,639.0 | 46,332.4 | 53,488.6 | 3/1/1 |
| ep3-40-D-R-50 | 17,674.4 | 10,116.2 | 14,897.6 | 5/0/0 |
| ep3-60-U-R-90 | 241,742.8 | 104,435.0 | 176,550.2 | 5/0/0 |

Transfers improve mean profit on all three instances, with 13 wins, one tie,
and one loss against reversal-only search. They still lose all 15 paired
comparisons against the triple baseline. Of 7,554 transfer proposals, 4,727
were accepted and 1,184 rejected by the destination-cycle check. The remaining
transfers were rejected by SA acceptance. No checked transfer or critical
reversal violated acyclicity. These results support adding axis mobility to
this local search, but do not establish that single-pair moves can outperform
sequence-triple swaps with longer budgets or different schedules.

## Equal-time results

All 45 fresh 3-second runs passed independent audit, bringing the total to 90
validated runs. All 12 unit tests passed. Mean profits over five paired seeds:

| Instance | Triple80 | Direct80 | Transfer80 |
|---|---:|---:|---:|
| ep3-20-C-C-50 | 65,308.0 | 55,064.8 | 65,163.6 |
| ep3-40-D-R-50 | 22,146.0 | 12,666.0 | 20,206.2 |
| ep3-60-U-R-90 | 363,831.4 | 137,919.0 | 274,229.2 |

Transfers beat reversal-only search on all 15 timed pairs. Against the triple
baseline, transfer80 has one win, four ties, and ten losses, with lower means
on each instance. Axis mobility helps substantially in this pilot but does not
close the gap to sequence-triple swaps. This remains a short-budget result;
no claim is made about long-run convergence or the best attainable packing.
