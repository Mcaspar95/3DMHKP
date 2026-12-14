# Native kernels for reversals and axis transfers

`direct_graph_sa` now accepts `backend='auto'` (default), `'native'`, or `'python'`.
Auto uses the compiled kernels when available and records any fallback reason.
Explicit native mode fails clearly if the compiler or native loading is unavailable.

Implemented in `native_graph.c`, wrapped by `native_graph.py`:

- Longest-path coordinates and cycle detection for the three independent DAGs.
- Destination reachability before transferring a pair constraint to another axis.
- Binding-predecessor tracing, returning the same sorted candidate-edge indices.
- Single-edge mutations and rollbacks in persistent native storage.

Graph memory and scratch buffers are allocated once per search. Per-move calls
avoid serializing all pair edges into C. Dimensions use doubles; integer instances
whose possible path sums exceed exact double integer precision fall back in auto
mode. No fast-math flags are used. Compilation uses a source/platform hash and a
unique temporary build path followed by atomic publication for concurrent workers.

RNG, guided target selection, cooling, SA acceptance and the profit objective
remain in Python. This is native graph-kernel acceleration, not a rewritten
full native SA loop. The native decoder currently recomputes all three DAGs;
it does not yet use incremental longest-path propagation.

## Validation and timing

17 tests passed, including random graph mutations and rollbacks, cyclic/acyclic
transfers, binding-path ties, empty/single-box cases, fallback behavior, and
Python/native complete trajectory equivalence. The C source passes strict compiler
warnings (`-Wall -Wextra -Werror`).

EP3-60-U-R-90, 10,000 transitions per run, three seeds, serial execution with
rotated method order, build and initialization excluded:

| Method | Mean seconds | Transitions/second |
|---|---:|---:|
| Sequence triple with native decoder | 2.697 | 3,708 |
| Transfer search with Python graphs | 5.652 | 1,769 |
| Transfer search with native graphs | 1.229 | 8,140 |

Native transfer search is approximately 4.60x faster than the Python version and
2.20x faster than the current triple implementation in this microbenchmark.
Python/native transfer searches match exactly for all three seeds: objectives,
best pair relations, coordinates, accepted moves, cycle rejections, and the full
sequence of best-profit improvements. This demonstrates implementation speed;
it does not establish superior equal-time packing quality.

```sh
.venv/bin/python -m unittest test_native_graph test_search_history test_axis_transfer_sa test_direct_graph_sa test_critical_triple_sa
.venv/bin/python benchmark_native_graph.py --iterations 10000 --seeds 3 --output experiments/native_graph_new
```

Evidence: `experiments/native_graph_10000moves_20261118/RESULTS.md` and
`results.json`, including source and input snapshots/hashes. Older experiment
snapshots preserve their original Python implementations. Current benchmark
scripts snapshot the new native sources and record each graph run's backend.

## Potential for MLX

A parallel relaxation on one axis can update all box distances simultaneously:

    d_next[j] = max(0, max(d[i] + size[i] for every edge i -> j))

Starting at zero, at most n-1 rounds suffice for a DAG with n vertices. Each
round parallelizes over boxes, predecessor reductions, all three axes, and all
candidate graphs/chains. This provides an exact parallel formulation, although
it does more work than a single topological pass. Level-synchronous propagation
or an affected-region frontier can reduce the work.

A reversal or transfer removes a constraint as well as adding one. Distances
can decrease; simply retaining previous distances and propagating only increases
is incorrect. Reset affected descendants (preserving boundary values) or recompute
from zero. A single critical edge can influence most boxes downstream, so
neighboring endpoints do not guarantee a small affected region.

For GPU evaluation, batch independent chains or candidate graphs, retain state
and acceptance on-device, and consider a custom Metal kernel to avoid a host
synchronization after each small graph operation. Evaluating several alternatives
from one state in parallel is possible, but selecting among them changes the
search policy unless that batch-selection rule is explicitly accounted for.
Independent chains preserve the single-chain policy. No GPU speedup is claimed
without a benchmark against the native CPU baseline.

Relevant official MLX documentation:
- https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html
- https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html
