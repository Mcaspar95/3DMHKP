# Direct critical-edge reversals versus sequence-triple swaps

This experiment implements the JSSP-style move discussed on 2026-11-18.
`direct_graph_sa.py` stores exactly one directed separating edge per unordered
box pair, assigned to X, Y, or Z. Each axis is a separate DAG. Coordinates are
longest-path distances using box dimensions as positive node weights. A cycle
across different axes is allowed; a cycle within one axis is rejected.

A guided move selects an excluded, individually fitting box with weight
`profit / (1 + summed normalized boundary excess)`, then selects a violated
axis proportional to its excess. It traces every binding predecessor path to
that box, picks one edge uniformly from their union, and reverses only that
edge on the same axis. Thus the endpoints are consecutive along a longest
path to the target; they need not be adjacent in any global permutation.

With positive dimensions, this reversal preserves acyclicity: any alternative
path between the edge endpoints would have extra positive length and contradict
the selected path being longest. The implementation still checks every candidate
and aborts if a guided move violates this property. Container fit is not guaranteed;
only boxes entirely inside contribute profit. The best feasible subset is retained.

The three variants are:

- `triple80`: the unchanged earlier Python `critical_triple_sa` baseline,
  80% binding-path-guided swaps in one or more of A/B/C, otherwise random swaps.
- `direct80`: 80% guided single-edge reversals, otherwise a random single-edge
  reversal on its existing axis. Cyclic random proposals are rejected.
- `direct100`: 100% guided selection when available. As in the baseline,
  unavailable guidance falls back to a random move.

The direct neighborhood fixes each pair's separating axis for the whole run.
It does not implement axis transfers, box reinsertion, rotations, or restarts.
It can represent the nine-box mixed-axis-cycle counterexample, but that does
not imply it can reach it from every initial pair-axis assignment. The triple
baseline changes axes and can change many other pair constraints in one swap.

## Benchmark protocol

Three earlier pilot instances: ep3-20-C-C-50, ep3-40-D-R-50, ep3-60-U-R-90.
Five paired seeds, sequential runs, rotated variant execution order. Initial
random A/B/C permutations are identical for each seed across variants. Their
pairwise relations initialize the graph search; exact coordinate equality is
asserted. Initial profits must also match. Orientations are fixed, with no
routing or weight capacity. Both methods use geometric cooling from 0.05 to
0.0001 times total item profit and the earlier Metropolis profit acceptance rule.

Two independent comparisons: 1,000 proposals per run and 3 seconds per run.
This is a short pilot, not a long-run tuning exercise. Equal-time performance
includes implementation differences: the earlier triple decoder can use native
C, while the graph decoder is Python. Equal-proposal results separately assess
progress per attempted move. Rejected cyclic random moves count as attempts.
All search timing excludes initialization. Results include full best search
states, feasible packing coordinates, counters, source snapshots, and hashes.

Reproduce from the repository root (choose new output directories):

```sh
.venv/bin/python -m unittest test_direct_graph_sa test_critical_triple_sa
.venv/bin/python benchmark_direct_graph.py --iterations 1000 --seeds 5 --output experiments/direct_graph_moves_new
.venv/bin/python benchmark_direct_graph.py --seconds 3 --seeds 5 --output experiments/direct_graph_time_new
```

The tests cover rejection of within-axis cycles, allowance of mixed-axis cycles,
representation of the nine-box counterexample, critical-edge reversal safety on
random DAGs, identical initial profits, and deterministic fixed-budget runs.
Every returned solution also passes the project's geometric/objective validator.

Reports are in `experiments/direct_graph_1000moves_20261118/RESULTS.md` and
`experiments/direct_graph_3s_20261118/RESULTS.md`.

## Completed pilot results

All 90 runs completed and passed both the project validator and independent
saved-state reconstruction/geometry audits. Eight unit tests passed. Both direct
variants lost every paired comparison against triple80: 15/15 losses per variant
at each budget. No guided critical-edge reversal created a cycle.

Mean profit at 3 seconds per run:

| Instance | Triple80 | Direct80 | Direct100 |
|---|---:|---:|---:|
| ep3-20-C-C-50 | 65,308.0 | 58,673.6 | 55,002.4 |
| ep3-40-D-R-50 | 22,663.0 | 12,736.8 | 12,202.2 |
| ep3-60-U-R-90 | 353,020.4 | 119,440.6 | 132,482.8 |

The 1,000-proposal comparison also favors triple80 on all pairs, so implementation
throughput alone does not explain this pilot. Fixing the pair-axis assignment
is a plausible restriction, but these runs do not isolate it from other effects
such as neighborhood size, cooling, and the coarseness of the profit objective.
A follow-up could add reachability-checked axis transfers as a separate variant,
retaining critical-edge reversal as an ablation. No such transfers were included
in this experiment.
