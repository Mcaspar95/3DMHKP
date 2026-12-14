# Bound-stack export and stronger exact geometric oracle

The standalone bound-stack repository is ready to export. The new exact geometric
oracle is installed in the application and proves one additional whole-instance
optimum under the original 60-second limit.

- [Final benchmark report](compact/README.md): 3/6 optima versus 2/6; mean gap
  15.495% versus 22.311%. The 20-item rotated optimum is 104724, proved in 40.240 s.
- [Exactness arguments](compact/EXACTNESS.md), [CSV results](compact/results/comparison.csv),
  [optimal packing witness](compact/results/new_optimum_witness.json), and
  [independent witness checker](compact/check_witness.py).
- [Standalone Git repository ZIP](exports/knapsack-bound-stack-repository.zip),
  [wheel](exports/dist/knapsack_bound_stack-0.1.0-py3-none-any.whl),
  [source distribution](exports/dist/knapsack_bound_stack-0.1.0.tar.gz), and
  [SHA-256 checksums](exports/SHA256SUMS).

The repository contains the current byte-identical C++/GMP engine, Python API and
explicit reference backend, build metadata, tests, documentation and provenance.
It is independent of the application, not a pure C++ executable. Git is initialized
with staged files; no author identity, original commit history or new license was
invented. The archive was unpacked and its Git index verified. A fresh-cache build
from an isolated wheel installation and all 14 export tests passed.

The final oracle passed 31 regression methods, including 626 independent exhaustive
packing cases per new formulation, 12800 clique-dominance assignment checks and
32 end-to-end preflight combinations. Native bound computation is unchanged.

The three other hard selections remain UNKNOWN. The new optimum is supported by
a validated 11-box packing and the CP-SAT master with five proved geometric cuts.
CP-SAT remains the trusted integer solver; no independent UNSAT proof trace is
claimed. All final sources, hashes, solver logs and installation backups are retained
under `compact/`. The [initial uncompressed formulation](PRELIMINARY_REPORT.md) and
all rejected probes remain available for comparison.
