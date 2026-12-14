# Egeblad–Pisinger EP-60 reconstruction

This is newly written code based on the 2009 journal paper, not recovered author
source. It targets `ep3-60-U-R-90` with original fixed orientations. The old
critical-triple pilot remains unchanged for comparison.

## Source availability checked on 2026-10-30

- https://hjemmesider.diku.dk/~jegeblad/ lists the paper and thesis, but no solver download.
- https://hjemmesider.diku.dk/~pisinger/codes.html could not be retrieved: both browsing and a direct request timed out.
- The journal paper Section 6.3.1 links instances and the source code **to generate them**; that is not a promise of solver source.
- Targeted searches did not locate an original SA implementation. This is not proof that none exists.
- The 2006 technical report at https://di.ku.dk/forskning/Publikationer/tekniske_rapporter/tekniske-rapporter-2006/06-13.pdf has the same printed cooling formula, but different benchmark data. It was not substituted for the journal dataset.

## What is reproduced

`ep_paper_sa.cpp` runs the entire search in compiled C++17 (`-O3`), including
sequence swaps, placement and acceptance. `ep_paper_sa.py` compiles it, verifies
inputs, independently decodes and validates every returned solution, and saves
results and improvement histories after each seed.

- Three permutations and separation rules from Sections 5.1–5.2.
- B-order placement with max predecessor extents.
- Section 5.2 shading: after placing i, remove j from the active predecessor set
  when its x and y upper faces are no larger than i's, and its z upper face is
  strictly smaller. Retain its placed geometry and profit eligibility.
- Fixed orientations; sum profits only for boxes wholly inside the container.
- Pair swaps in nonempty subsets of A, B, C (Section 5.3).
- Accepted-move cooling: T = 1 / (t0 + ts * a), with accepted equal-profit moves
  included in a. Rejections do not cool. No restarts or reheating.
- Printed 3D parameters: t0 = n1^2 / 5, ts = n1^2 (Section 6.3.2, page 1045).
- Exact volume-knapsack relaxation via profit-indexed dynamic programming gives
  upper bound 604852 and n1 = 55, matching Table 8. Hence t0 = 605 and ts = 3025.
- Journal `.3kp` dimensions/profits checked against JSON, without regeneration.
- Full baseline experiment: 600 seconds per seed, 10 seeds, matching Table 8's budget.

## Explicit ambiguities and choices

Figure 4 is written as minimization although the text defines packed profit as
the objective. We use the natural maximization interpretation: always accept
nondecreasing profit, and accept a loss with probability
`exp(-((current_profit - trial_profit) / current_profit) * (t0 + ts*a))`.
This preserves relative-current-objective normalization. Zero current profit
cannot encounter a worse nonnegative-profit candidate. We do not claim that
this resolves the authors' actual implementation of f(s).

The paper does not state initialization, PRNG, actual seed values, or precise
move probabilities. We choose three independent uniform random permutations,
`std::mt19937_64`, seeds 1–10, distinct item pairs, and seven equally likely
nonempty sequence masks. `--mask-classes 5` exposes an alternative interpretation:
uniform among the five listed classes, with a uniform sequence choice inside
the single-sequence class. This option is not the default and has not been
selected based on benchmark quality.

We retain the best encountered packing, as needed to reproduce reported best
profits, even though Figure 4's abbreviated pseudocode returns current s.
No speculative correction is made to the very large printed ts. Smoke tests
accepted no worsening moves; equal-profit walks still permit improvements.
Section 4.3 discusses item elimination in the 2D algorithm; it is not applied
here because the 3D section does not explicitly specify it.

The earlier pilot omitted shading. Shading changed coordinates in all 100
random EP-60 triples inspected, so this is a substantive decoder difference,
not merely a speed optimization in our implementation. Randomized tests check
all-box nonoverlap and independently reproduce the shaded C++ coordinates.

## Reproduction

```sh
.venv/bin/python -m unittest test_ep_paper_sa
.venv/bin/python ep_paper_sa.py --seconds 600 --seeds 10 --output experiments/ep_paper_600s/results.json
```

Do not reuse an existing output filename: the runner refuses overwrites.
`--unshaded` is provided solely as a diagnostic ablation. `--mask-classes 5`
allows a move-probability sensitivity experiment. Full result JSON includes
all three best permutations, positions, included box indices, exact parameters,
accepted equal/worse counts, move counts, objective history, and source/input
hashes. Item indices in native output are zero-based into sorted customer IDs.

This reconstruction has not yet established equivalence with the authors'
original implementation. Its full-budget results must be assessed before
critical-path guidance is reintroduced.
