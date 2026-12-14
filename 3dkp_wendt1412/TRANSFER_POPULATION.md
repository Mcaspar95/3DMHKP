# Resident transfer-chain experiment

`transfer_population.py` implements the same population search on native C
(four CPU workers by default) and a custom Metal kernel launched through MLX.
Each chain has its own directed separation graph, RNG, current coordinates,
current profit, and best graph/coordinates. No crossover or exchange occurs.
Orientations are fixed. Each pair has exactly one directed separation on one
axis; each axis must remain acyclic.

The GPU runs one threadgroup per chain, with one lane per box/axis for
synchronous longest-path relaxation. The cooperative variant distributes target weights, eligible-edge counts,
profit reductions and frontier traversal across lanes. RNG and small control
decisions remain in one lane. Stage 0 retains the original serial proposal
implementation for comparison. Each dispatch performs eight transitions per chain by
default. All chain data stay on-device between calls; Python reads only
aggregate summaries during search, then final states for auditing. Buffers are
reallocated/ping-ponged by MLX, with device-side copies of current/best graphs.

## Matched policy

CPU and GPU share the RNG and arithmetic helpers in
`transfer_population_core.h`. Cooperative GPU control and reductions live in
`mlx_parallel_proposal.h`; exact-state tests enforce the same proposal and
acceptance decisions as native C. This is a quantized port of the earlier guided transfer
policy, not a reproduction of its Python RNG trajectory:

- 80% guided target selection, weighted by profit / (1 + normalized excess).
  Excess uses Q12 fixed point; target weights use integer division (minimum
  one for eligible targets).
- Select an overflowing axis by excess, then uniformly select a binding edge
  among the target's longest-path ancestors. Otherwise choose a random pair.
- 50% reversal, 50% transfer to one of the four other-axis orientations.
  Transfers first check destination reachability. Reversals are checked during
  decoding; binding-edge reversals should always preserve acyclicity.
- Independent xorshift32 RNG per chain, integer multiply-high sampling.
- Metropolis acceptance uses a shared exp(-q/1024) lookup, with temperature
  quantized to 1/1024 and q floored to 1/1024 increments in loss/temperature.
  Loss/temperature >= 64 rejects. Non-worsening proposals are accepted.
- Geometric cooling from 0.05 to 0.0001 times total profit by attempted
  transitions per chain. `--anneal-transitions` defaults to 20,000; afterward
  the final temperature is held. A preloaded table is indexed inside both kernels on every attempted
  transition, so changing block size preserves trajectories. The historical pilot below
  used wall-time cooling.

The CPU decoder uses topological propagation. GPU relaxation starts at zero
for every candidate (so decreases work), stopping on convergence or detecting
a cycle if the nth round still changes. Positive integer dimensions and range
guards are required. The prototype supports 1–128 boxes, one container, no
routing/weight constraints, nonnegative integer profits, and bounded dimensions.
Counters are uint32; runs must remain below 2^32 transitions per chain.

## Validation

`test_transfer_population.py` checks complete CPU/GPU state equality after
every block, including RNG, graph, coordinates, current/best scores, archives,
and counters. Cases include 20 and 60 boxes, changing temperatures, singleton
chains, and block equivalence. An independent Python topological decoder
checks saved coordinates, exactly one separation per pair, acyclicity, and
profit. Every current and best chain in timed runs receives the same audit.

## Benchmark protocol

`benchmark_transfer_population.py` runs the backends sequentially from exactly
the same initial population. Initialization and compilation are excluded.
Timed search includes dispatch, execution, synchronization, and periodic
aggregate summaries. Final full readback and independent audits are excluded
and reported separately. Each backend gets the requested wall-time budget;
the last indivisible block can overshoot. Cooling now uses attempted transitions per chain, with a shared horizon
independent of throughput. The historical pilot used elapsed wall time, so
its trajectories differ when throughputs differ even though the policy matches.
The fixed-block tests establish identical trajectories at equal temperatures.
The block-size experiment also checks complete final-state hashes across
launch sizes and bounded asynchronous submission.

The hardware reports Apple Paravirtual device; these measurements are specific
to this environment. A population benchmark is not directly comparable to
previous single-chain sequence-triple/native-transfer experiments.

```sh
.venv/bin/python -m unittest test_transfer_population
MPLCONFIGDIR=/tmp/robot-mpl .venv/bin/python benchmark_transfer_population.py \
  --seconds 60 --chains 512 --workers 4 --block 8 \
  --output experiments/transfer_population_new
```

## 60-second pilot results (2026-11-18)

Instance EP3-60-U-R-90, seed 1, 512 chains, blocks of 8 transitions per
chain. One run per backend; native ran first. No claim of statistical
significance across seeds/instances.

| Backend | Aggregate transitions | Transitions/s | Best profit | Mean chain-best profit |
|---|---:|---:|---:|---:|
| Native C, 4 workers | 9,093,120 | 151,492 | 442,788 | 394,363.2 |
| Resident MLX | 2,916,352 | 48,557 | 352,641 | 291,277.3 |

Native is **3.12x faster** in full search.
The decoder-only GPU advantage did not carry over to this implementation.
The fused search includes serial guided-target selection, binding-ancestor
traversal, pair enumeration, destination reachability, and acceptance in one
lane per chain. These are candidates for profiling/parallelization; this
experiment does not isolate their individual cost. The decoder here also
shares a threadgroup across three axes, unlike the earlier decoder benchmark.

All 512 current and 512 best states passed independent audits for each backend,
with zero guided-reversal/transfer cycle-invariant errors. Four unit tests
passed, including exact state parity for a full 512-chain population over
three changing-temperature blocks. A subsequent int32 container-bound guard
was added; it does not affect the benchmark instance. Benchmark source snapshots
preserve the exact measured version.

The transitions plot is **not an equal-temperature comparison**: wall-time
cooling makes the slower backend cool faster per transition. Thus its better
profit at some equal transition counts does not establish a better search
policy. For equal temperature sequences, tested CPU/GPU trajectories match
exactly. These are independent populations with less search depth per chain,
so their profits are not a matched comparison to earlier single-chain runs.

Artifacts: `experiments/transfer_population_60s_20261118/`, including
`convergence.png`, `history.csv`, `results.json`, initial and final states,
metadata, and source snapshots.

Next optimization: profile proposal phases, then distribute target weights,
binding-edge filtering, and reachability across the threadgroup. Retain the
shared policy and state-parity checks before repeating end-to-end timings.

## Follow-up: launch size and communication

See [the controlled block-size experiment](experiments/transfer_blocks_20261118/RESULTS.md).
All 21 runs had identical final states. Larger blocks did not help; bounded
asynchronous submission gained only 1.6%. CPU/GPU coordination is not the
main bottleneck in this implementation. Cooling now runs per transition
inside both kernels, so launch size does not change the search trajectory.

## Follow-up: cooperative selection and traversal

The [staged parallelization experiment](experiments/mlx_parallel_20261118/RESULTS.md)
raises GPU throughput from 44,965 to 106,137 transitions/s (2.36x), with
identical final states. Native remains 1.47x faster in this controlled case.
Stage 4 (parallel selection/reductions plus bitset frontier traversal) is the
new MLX default; stage 0 retains the original GPU implementation.
