# Fully native guided sequence-triple population

`NativeTriplePopulation` in `triple_population.py` uses four persistent thread
workers and ctypes calls into `native_triple_population.c`. Proposal generation,
MT19937 sampling, sequence swaps, longest-path decoding, Metropolis acceptance,
and best-state archives all run in C. There are no per-transition Python calls.

The port preserves `critical_triple_sa.propose`: 80% guidance; targets enumerated
in B-sequence order; profit/(1+normalized excess) weights; overflowing-axis
selection; all binding ancestors; lexicographically sorted directed binding
edges; uniform choice among swap masks changing the targeted relation; and
random fallback pairs/masks. It reproduces Python's MT19937 random(), rejection
sampling for randbelow, and both random.sample branches for population sizes
supported by the solver. Floating-point arithmetic is compiled without FMA
contraction. Temperature is loaded from the precomputed per-transition table.
The Egeblad representation is used; this is not the paper's complete algorithm.

Three tests compare entire native and Python states after blocks, including
RNG, current and best genomes, positions, scores, acceptance/guidance counts
and best-step counters. Cases cover benchmark instances, n=1/2/21/22/65/128,
sampling boundaries, different worker counts, and chunk sizes. Independent
DAG decoding audits geometric coordinates and profit. All passed.

A 512-chain, four-worker preflight with 10 seconds per method completed and
all current/best states passed audits. Its short calibration measured about
257k triple transitions/s versus 161k transfer transitions/s; these are
preflight figures, not the long-run outcome.

## Three-hour comparison

`benchmark_long_population_pair.py` now explicitly uses NativeTriplePopulation.
Each method receives three hours with four workers, sequentially (roughly six
hours total plus calibration/audits), from the same 512 initial packings on
EP3-60-U-R-90. Fixed orientations; no restarts or chain exchange.

Per user preference, each method's transition horizon is calibrated separately
to approximately three hours, then fixed. Cooling uses attempted transitions
per chain, not elapsed time; 0.05 -> 0.0001 times total profit. Temperatures
therefore differ at equal transition counts. Calibration states are discarded.

Both methods are fully native but retain their existing numerical policies:
transfers use xorshift32, Q12 weights and quantized acceptance; triples retain
MT19937, floating-point weights and Metropolis acceptance. This preserves the
triple reference rather than silently replacing its search policy.

The runner saves histories/status every 10 seconds, a current checkpoint every
five minutes, and final best packings, audited results and convergence plots.
Histories are sampled, not logs of every strict per-chain improvement. All
sources and input data are snapshotted and hashed. Checkpoint overhead counts
within the wall budget; final readback/audits/plots do not.

```sh
.venv/bin/python -m unittest test_native_triple_population
MPLCONFIGDIR=/tmp/robot-mpl .venv/bin/python benchmark_long_population_pair.py \
  --seconds 10800 --calibration-seconds 45 --workers 4 --chains 512 \
  --output experiments/native_long_pair_3h_20261118
```
