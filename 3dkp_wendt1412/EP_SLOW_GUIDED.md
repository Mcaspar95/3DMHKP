# Slower annealing versus critical-path guidance

This controlled EP-60 experiment uses the shaded Egeblad–Pisinger decoder and
C++ search throughout. It compares two variants at the same wall-time budget:
`slow_random` and `slow_guided80`. No orientation changes, restarts, or reheating
are used. Both start from identical permutations for a given seed. Random streams
diverge thereafter because the proposals consume different random draws.

## Schedule fixed before the pilot

At elapsed budget fraction f, relative-loss temperature is
`T(f) = 0.02 * (0.0001 / 0.02)^f`. A worsening proposal is accepted with
`exp(-((current_profit - trial_profit) / current_profit) / T(f))`.
Nondecreasing profit is always accepted; best-so-far solutions are archived.
This is an explicitly different schedule from the printed paper parameters.
A 1% loss has acceptance probability approximately 0.607 initially. The final
relative temperature is 0.0001. The endpoints were specified before observing
pilot quality and are not claimed optimal. For deterministic tests with an
iteration cap, fraction means iteration fraction instead of elapsed time.

## Guidance

Random moves exchange two distinct box IDs in one of the seven equally likely
nonempty subsets of A, B, C. The guided variant attempts guidance on 80% of
proposals and otherwise uses this random neighborhood:

1. Select an excluded, individually fitting box, weighted by
   profit / (1 + sum of normalized excesses beyond the container faces).
2. Choose a violated axis, weighted by normalized excess.
3. Trace all binding predecessor paths on that axis to the target, including
   tied paths; choose an edge uniformly from their union.
4. Swap its two endpoints in a uniformly selected sequence subset which changes
   the targeted directed axis constraint. Decode once and apply SA acceptance.

Crucially, binding predecessors are recorded while the **shaded** decoder runs,
before the active set changes for the next placement. Reconstructing an
unshaded graph afterward would guide the search using constraints the decoder
did not actually use. Bit masks support up to 64 boxes, sufficient for EP-60.
Both variants use identical decoder instrumentation; extra target/path selection
cost belongs to the guided variant. Nonadjacent swaps may affect many other
constraints; changing one binding edge need not improve the target or profit.
The proposal is state dependent; no stationary-distribution claim or
Metropolis–Hastings correction is made.

## Experiment and validation

- EP `ep3-60-U-R-90`, original journal data, fixed orientations.
- Ten paired seeds, 600 seconds per variant/seed, four workers (20 runs).
- Alternating variant order by seed, with pairs adjacent in the task queue.
- Same C++ binary, initialization, decoder, objective, schedule, and validation.
- Independent Python decoder checks every best layout and the existing validator
  checks boundary, overlap, orientation, and objective consistency.
- Ten equal budget intervals record proposals, worsening proposals, accepted
  worsening proposals, and guided proposals. This distinguishes actual
  annealing from effectively greedy search.
- Save source/input hashes, full best permutations and coordinates, move counts,
  acceptance counters, best-improvement histories, and atomic run status.

The previous literal-schedule run (best 548867, mean 540479.4) is a historical
reference, not a fresh paired experiment: execution time and CPU concurrency
were partly different. The initial Python guidance pilot also used a different
(unshaded) decoder, so its scores cannot isolate the effect of guidance here.
Concurrent runs can evaluate fewer moves per wall second than serial runs;
the equal-time comparison measures solution quality including guidance overhead.

```sh
.venv/bin/python -m unittest test_ep_guided_sa test_ep_paper_sa
.venv/bin/python benchmark_ep_guided.py --seconds 600 --seeds 10 --workers 4 --run-dir experiments/ep_slow_guided_600s
```
