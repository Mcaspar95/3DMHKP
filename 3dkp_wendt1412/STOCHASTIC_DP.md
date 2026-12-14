# Single-truck stochastic dynamic program

`stochastic_single_truck.py` solves the finite-horizon admission problem exactly when all required packing checks finish. Each arrival is independent and uniformly sampled with replacement from that instance's customers. The horizon counts requests, not distinct customers. An accepted request contributes its original revenue and another box with its original weight. Repacking is allowed; accepted requests cannot be discarded. Routes are optimized after the final arrival. Multiple requests at a location require only one visit. All orthogonal rotations are allowed by default, matching the static solver.

The state is `(arrivals_remaining, accepted_counts)` in sorted original customer-ID order. Reject keeps counts; accept increments one count if the resulting load is feasible. The terminal value is minus the optimal depot-tour cost. Backward recursion maximizes expected future revenue minus terminal travel cost. Integer-scaled Bellman values give exact rational expected profits. This implementation requires integral rewards, weights, box dimensions, and travel costs, as checked by the exact solver.

Packing feasibility is cached by physical box multiset and checked with the existing CP-SAT packing oracle (one worker, seed 0). Weight and volume are checked first. An UNKNOWN verdict stops that instance's benchmark at that horizon; it is never treated as infeasibility. A larger packing time limit can be used in a fresh run. Route costs for all distinct-location subsets are precomputed by Held-Karp dynamic programming. Repeated requests get distinct box identities inside the packing oracle.

Run with the project's virtual environment, for example:

```sh
.venv/bin/python stochastic_single_truck.py instances/TRP/E-n51-29-a.json --horizon 10 --packing-seconds 5 --output experiments/stochastic_a_h10.json
.venv/bin/python -m unittest test_stochastic_single_truck
```

Multiple instance paths can be passed. They run sequentially and share verified physical packing results. Each instance has independent customer probabilities, Bellman values, routing costs, and weight constraints. Its arrival count is guaranteed; this is not a global 50-customer arrival stream split among the five trucks.

Reported cumulative times cover horizons 1 through the reported horizon, including routing precomputation; incremental times show the additional time since the previous horizon. Later horizons reuse earlier value/packing caches. Later instances also reuse physical packing results, so their measured times are warm-cache times. The JSON records the physical cache size at each instance's start. These are machine-specific measurements, not complexity guarantees.

The Python API `SingleTruckDP.solve(k)` returns the exact fraction and counters. `SingleTruckDP.decision(k, counts, customer_id)` returns the optimal observed-request decision, with ties rejected. It computes missing states as needed. No GUI integration is included.

## Continuing until packing becomes unresolved

Use `--until-packing-timeout --packing-seconds 60 --packing-cache experiments/packing.sqlite` to increase the horizon until an oracle check is UNKNOWN at 60 seconds. Each instance stops separately. If every possible volume-admissible load has been explored, the run stops with PACKING_STATE_SPACE_EXHAUSTED instead: no later horizon can introduce another physical packing check.

The SQLite cache stores only certified feasible/infeasible results, keyed by container, rotation policy and physical box multiplicities. It is independent of request revenues, weights, locations and horizon; weight feasibility is checked separately. UNKNOWN is never cached as infeasible. Results commit every 100 checks and each horizon, so an interrupted run can reuse them. Use a fresh output filename for a rerun. Value-function caches remain in memory and are recomputed after restart.

A `.progress.json` sibling records the current horizon, counters and latest checked load. The final unresolved-horizon record includes its load and timing.
