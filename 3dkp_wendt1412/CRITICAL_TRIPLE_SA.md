# Critical-path-guided sequence-triple SA

This standalone experiment tests whether binding predecessor paths to excluded
boxes help choose Egeblad–Pisinger sequence swaps. Existing solvers and GUI
settings are unchanged. Scope: one container, fixed orientations, no routing,
no weight capacity.

`critical_triple_sa.py` uses the existing sequence-triple coordinate decoder.
Both variants initialize the same three random permutations for each seed,
maximize the sum of profits of boxes entirely within the container, and retain
the best feasible solution. Temperature decreases geometrically from 0.05 to
0.0001 times total item profit, by budget fraction. This schedule is an
experimental control, not a reproduction of the paper's acceptance-count schedule.

The random baseline samples two distinct boxes and one of seven nonempty
sequence subsets uniformly. The guided variant attempts a directed move with
probability 0.8, otherwise using the baseline move:

1. Choose an excluded, individually fitting box with weight
   `profit / (1 + summed normalized boundary excess)`.
2. Choose a violated axis weighted by its normalized excess.
3. Trace all binding predecessor paths to the target along that axis, including
   ties. Choose one edge uniformly from their union.
4. Choose uniformly among sequence-subset swaps of its endpoints that change
   that directed separating constraint.
5. Decode once and apply the same Metropolis profit acceptance as the baseline.

If no recoverable target or binding edge is available, fall back to random.
Guidance does not guarantee improvement: swaps can affect other constraints,
transfer a separation to another axis, and displace profitable packed boxes.
An unchanged tied path can also prevent the target from moving. The directed
proposal is asymmetric; ordinary Metropolis here is an optimization heuristic,
not a sampler with a claimed Boltzmann stationary distribution.

Run the tests:

```sh
.venv/bin/python -m unittest test_critical_triple_sa
```

Reproduce the short pilot (wall-time results naturally vary):

```sh
.venv/bin/python benchmark_critical_triple.py --seconds 2 --seeds 5
.venv/bin/python benchmark_critical_triple.py --iterations 5000 --seeds 5 --output experiments/critical_triple/equal_iterations.json
```

Raw results include starting profit, ending best profit, move and acceptance
counts, actual runtime, and the best sequence triple for reconstruction. Every
returned packing is checked by `validate_solution`. The benchmark alternates
variant execution order by seed. The two variants share initial states but
consume random numbers differently thereafter. This is a small untuned pilot;
it does not compare against the project's best packing algorithms or establish
statistical significance.
