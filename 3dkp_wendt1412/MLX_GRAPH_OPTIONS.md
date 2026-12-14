# MLX options for native transfer search

This is a validated decoder prototype and microbenchmark, not an MLX search
solver. Existing native transfer SA remains the production baseline.

## Implemented alternatives

`mlx_graph.py` provides two exact int32 batched graph decoders:

1. `tensor`: compiled MLX masked max-reductions. It performs n synchronous
   longest-path relaxation rounds and uses the final change to detect cycles.
2. `metal`: one fused custom Metal launch. One threadgroup evaluates one graph
   axis, with a thread per box and threadgroup-memory distance buffers. All
   three axes and batch members run independently. Each round updates boxes
   simultaneously and stops when unchanged; change on round n indicates a cycle.

Acyclic graphs with n vertices have paths of at most n-1 edges. Positive item
lengths make every directed cycle cause continued growth. Coordinates for
cyclic inputs are unspecified and always masked by the feasibility flags.
Distances start at zero for each candidate, so removals/reversals that shorten
paths are handled correctly. Integer-range guards prevent overflow even while
detecting cyclic candidates. The prototype supports at most 256 boxes in the
fused kernel; the benchmark uses 60.

`MLXGraphBatch.evaluate` can also compute inside-subset profit on the GPU.
Graph states use dense B x n x n directed axis labels. These prototypes do not
yet generate moves, choose targets, perform SA acceptance, or maintain chain
state on-device.

## Correctness and hardware

Five GPU unit tests passed, covering positive cycles, mixed-axis cycles,
random DAG mutations for 5/17/60 boxes, the nine-box counterexample, score
calculation, removal-induced decreases, singleton inputs, and input guards.
All benchmark batches were additionally checked against the Python DAG decoder
for exact valid coordinates and feasibility flags; native C was checked too.

Metal was inaccessible inside the sandbox but available through authorized
execution outside it. The GPU reports **Apple Paravirtual device**, not a
specific physical M-series GPU. Results describe this environment and should
be remeasured on the intended deployment machine.

## Measured batch latency

EP3-60-U-R-90 dimensions. Half the input graphs are random valid sequence-triple
initial states, half single-pair trials (some cyclic). Median of 15 timed
repetitions after warm-up. Compilation excluded. GPU inputs already resident;
GPU timings include dispatch and synchronization. CPU one-thread batches use
one C function call, avoiding per-graph Python call overhead. Four-thread CPU
batches use a persistent thread pool and disjoint native graph states, including
submission/wait overhead.

| Graphs | Native C, one thread (ms) | Native C, four threads (ms) | MLX tensor (ms) | Fused Metal (ms) |
|---:|---:|---:|---:|---:|
| 1 | 0.0112 | 0.0513 | 2.4331 | 1.7400 |
| 8 | 0.1528 | 0.1991 | 3.0592 | 1.8207 |
| 32 | 0.7750 | 0.5048 | 6.4483 | 1.0846 |
| 128 | 4.0701 | 2.0184 | 11.3895 | 1.8269 |
| 512 | 16.9232 | 8.5516 | 84.2191 | 3.0192 |

At 512 graphs, fused Metal is 5.61x faster than the serial native batch and
2.83x faster than the threaded batch. At 128 graphs the threaded comparison
is only 1.10x. Small batches lose to native C. Tensor-only relaxation loses
at all measured batch sizes and is useful as a readable GPU reference.

A Python-host roundtrip (dense encoding, input creation, execution, full
position/flag readback) costs 251.96 ms at batch 512, erasing the kernel gain.
Therefore these numbers are not end-to-end search speedups.

## Recommended next experiment

Use the fused Metal decoder in a **GPU-resident population of roughly 512
independent transfer chains**, keeping graph matrices, positions, proposal RNG,
acceptance decisions, and best-profit archives on-device. Read back only periodic
summary statistics and final packings. Compare against native transfer chains
with the same initialization/population and equal wall-time/resource budgets;
report aggregate transitions and profit, not just kernel latency.

The present kernel computes whole graphs. Incremental affected-region propagation
is a separate optimization: it must handle both increases and decreases and may
still touch most downstream boxes. Batching speculative moves from one chain
is also possible, but choosing among them changes the search policy; independent
chains preserve the single-chain SA policy more directly.

Reproduce in a session with Metal access:

```sh
.venv/bin/python -m unittest test_mlx_graph
.venv/bin/python benchmark_mlx_graph.py --batches 1 8 32 128 512 --repeats 15 --output experiments/mlx_graph_options_new
.venv/bin/python benchmark_mlx_cpu_threads.py experiments/mlx_graph_options_new --workers 4
```

Raw data, cases, timing samples and source snapshots:
`experiments/mlx_graph_options_20261118/`.

Official APIs used:
- https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html
- https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html

## Follow-up: resident population tested

The proposed end-to-end experiment is now implemented. In the 60-second,
512-chain pilot, native C with four workers was 3.12x faster than the
resident MLX search. The decoder-only gain did not survive the full pipeline.
See [TRANSFER_POPULATION.md](TRANSFER_POPULATION.md) for matched-policy details,
correctness checks, results, and limitations.
