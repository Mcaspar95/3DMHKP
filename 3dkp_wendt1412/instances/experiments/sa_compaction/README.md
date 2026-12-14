# MLX compaction versus Anchor SA pilot

2026-09-11. Three journal instances, seeds 1/2/3, 50 chains, 5 seconds of search per trial, cooperation every 10 transitions with probability 0.1. Method order rotates by seed. Metal/native kernels are warmed before trials. Search can exceed its budget by one block; raw CSV records actual search and total times.

All methods receive a wall-time geometric temperature schedule from 5% of total item profit to 1e-6 over the budget. Internal cooling is disabled. This is a controlled experiment, not the GUI's default schedule.

Biased MLX subtracts 3 coordinate units along one randomly chosen axis on half of proposals. Original Gaussian noise, selection toggles, overlap energy, initialization and cooperation remain in place. Zero bias preserves the previous kernel path. Both MLX variants still perform full pairwise overlap evaluation and use the existing feasible decoder at block boundaries. This is not a repair-free end-to-end solver.

| Instance | Anchor mean profit | MLX mean profit | Biased MLX mean profit |
|---|---:|---:|---:|
| ep3-20-C-C-50 | 65,308 | 65,308 | 65,308 |
| ep3-40-D-R-50 | 25,616 | 26,588 | 26,588 |
| ep3-60-L-R-90 | 71,738 | 103,865 | 103,865 |

All 27 returned solutions passed geometric/objective validation. Neither MLX variant improved its initial incumbent in any run. The initial incumbent includes the existing constructive quality floor, which differs from the current population score shown in callbacks. Anchor improved its own initial incumbent by 935 and 6,235 on the 60-box instance for seeds 2 and 3. Consequently, the larger MLX final profits are not evidence of better coordinate search. There is no demonstrated compaction benefit in this small, short-budget pilot. Initial populations differ between Anchor and MLX, so this compares complete solvers rather than isolating their transition kernels.

The code exposes `simulated_annealing(..., absolute_backend="mlx", absolute_relaxation_steps=1, mlx_compaction_bias=3.0)`. The default bias is zero; no GUI defaults change. The first experiment uses a constant bias, not a time-varying bias schedule or contact proposals.

From the project root, rerun with:

```sh
.venv/bin/python benchmark_compaction.py instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json instances/Pisinger_Egeblad_09/ep3-40-D-R-50.json instances/Pisinger_Egeblad_09/ep3-60-L-R-90.json --seconds 5 --seeds 1 2 3 --bias 3 --output instances/experiments/sa_compaction/results.csv
```

Validation: two new GPU checks (flat-objective directional drift at zero temperature/default-zero equivalence, invalid bias) and 30 existing regression tests passed against the staged code. The existing `test_e_n51_reference_routes_are_packable_and_cost_521` was excluded because it references `instances/E-n51-30.json`, which is absent (the file is now under `TRP`).

Next useful experiments: seed the searchable MLX state with the strong incumbent; compare longer budgets; try contact-directed moves and scheduled bias. Record gains over initialization before attributing final scores to SA.
