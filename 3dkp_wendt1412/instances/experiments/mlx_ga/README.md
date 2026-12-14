# Direct-coordinate MLX Genetic Algorithm

This is an experimental GPU GA, not a claim of state-of-the-art solution quality. It is separate from the historical C GA and the existing Python GA.

## Selection and constraints

The same feasibility-first comparison controls tournaments and protected elite selection:

1. Feasible beats infeasible.
2. Between feasible individuals, higher selected revenue wins.
3. Between infeasible individuals, lower total normalized constraint violation wins.
4. Exact ties in tournaments follow random contestant draw order. Elite ties use stable population index order.

This follows Deb's constraint-handling rules: https://www.sciencedirect.com/science/article/abs/pii/S0045782599003898

The total violation adds:

- Pairwise box intersection volume divided by the smaller box's volume, once per unordered pair on the same truck.
- Fraction of each selected box's volume outside its assigned container.
- Fractional weight-capacity excess per truck, when weights are present.

There is no tuned revenue-versus-penalty multiplier. Normalization prevents raw volume and weight units from dominating one another, though the choice of violation measure still influences search. Face contact is permitted. Unassigned boxes do not contribute revenue or violations. Feasibility means zero violation; no overlap tolerance is silently accepted.

## Representation and GPU execution

Chromosomes contain per-box integer coordinates, orientation and truck assignment. Truck 0 means excluded. Crossover keeps these fields together for each box. There is no insertion-order decoder in the evolution loop and no hidden repair when results are displayed.

The entire initial population is random, with a mixture of sparse and dense layouts. There are no constructive seeds and no explicitly inserted empty chromosome. Every generation evaluates actual coordinates, including invalid layouts.

The compiled MLX generation performs batched scoring, tournaments, crossover, mutation, elite survival and immigration. Data stays on the GPU between batches of up to 10 generations. Python checks time/Stop between those batches; display snapshots copy only the best member unless population playback is requested. GPU compilation follows MLX's compiled-function workflow: https://ml-explore.github.io/mlx/build/html/usage/compile.html

Selection and scoring accept an explicit array backend argument, and device operations are isolated in mlx_ga.py. A future CUDA implementation still needs a backend port; it is not currently supported automatically. Pairwise geometry uses O(population * boxes²) temporary storage; elite ranking uses O(population²). Very large instances/populations can exhaust GPU memory.

## Variation and diversity

- Elitism is optional and defaults to zero. An elite fraction of zero copies no individuals unchanged. If enabled, the number copied is floor(population size × elite fraction), with no mandatory minimum.
- Whole-box uniform crossover preserves position/orientation/assignment linkage.
- Gaussian coordinate moves use per-individual self-adaptive step scales, bounded between 0.2% and 25% of container dimensions.
- Orientation and assignment mutation make different choices when alternatives exist.
- Position swaps exchange two selected boxes' positions and truck assignments, preserving each box's orientation.
- One-for-one replacement removes a selected box and inserts an excluded box at its position and truck, keeping the incoming box's orientation. Replacement is skipped when truck 0 is disabled.
- Contact proposals move a coordinate to a wall or another box's far face. Resulting overlap and boundary violations are scored directly.
- Random immigrants replace a configurable population fraction.
- No historical fitness scaling, niche penalty or annealing/event-skip sampler is used.

The GUI's **Selected mutations** (`expected_mutations`, default 1) and **Excluded mutations** (`excluded_mutations`, default 0.25) are separate expected Gaussian-coordinate mutation counts per offspring. Each budget is divided by the number of boxes in its group after crossover, with per-box probability capped at 1. Empty groups consume no budget. Orientation and contact probabilities are half the group probability; assignment mutation uses the full probability. Actual displacement can round to zero, so these are target counts, not guarantees of movement.

**Position swap probability** and **Replacement probability** each default to 0.2 per offspring. They run independently after the single-box mutations. Swaps require two selected boxes; replacements require at least one selected and one excluded box. They do not apply to protected elites or random immigrants. Resulting collisions, boundary violations or capacity violations are left for the normal penalty evaluator; there is no repair. Probabilities and both mutation budgets may be set to zero for controlled experiments.

## GUI

Restart the GUI and select **MLX Genetic Algorithm**. Set **Travel multiplier = 0**. Multiple trucks are supported.

For knapsack subset selection, keep **Allow truck 0 (exclude boxes)** checked. If unchecked, every box must be assigned and placed: an overfull instance may have no feasible chromosome. In that case the final result is explicitly marked INFEASIBLE and retains all boxes rather than silently dropping them.

**Show all population members** displays raw layouts, including infeasible ones, with violation labels and the container outline. Each checkpoint ends on the current population best, which may decline. A separate GPU archive retains the best individual from every generation for the final result only; it never participates in selection or appears as the live best unless it is also in the current population. Stop remains responsive between GPU batches and during playback.

Defaults: population 128, tournament size 2, elites 0%, immigrants 5%, crossover 0.8, selected mutation budget 1, excluded budget 0.25, swap probability 0.2, replacement probability 0.2, initial coordinate step scale 0.05. Generations and Time limit both stop the run; increase generations for a longer time-limited run. Population playback adds rendering time and should be disabled for timing comparisons.

## Initial numeric scope

Routing-free orthogonal packing on an integer grid. Dimensions must be positive integers no larger than 1,000,000. Revenues and weights must be nonnegative integers with totals at most 2^24; a used weight capacity must be a positive integer at most 2^24. These checks protect exact feasibility and objective comparisons under float32 on Metal. Fractional data, larger numerical ranges and routing objectives need additional implementation; they are rejected explicitly.

## Reproduction

From the project root:

```sh
.venv/bin/python -B -m unittest test_mlx_ga
.venv/bin/python -B benchmark_mlx_ga.py instances/Pisinger_Egeblad_09/ep3-20-C-C-50.json instances/Pisinger_Egeblad_09/ep3-40-D-R-50.json instances/Pisinger_Egeblad_09/ep3-60-L-R-90.json --seconds 5 --seeds 1 2 3 --output instances/experiments/mlx_ga/results.csv
```

The pilot warms each shape with one generation and measures nine five-second runs without GUI rendering. The CSV records initial feasible revenue (if any) and final archived revenue separately, alongside actual generations and elapsed time. It is a progress/smoke experiment, not an equal-budget comparison against other solvers or a statistical performance claim.

## Earlier pilot results (constructive initialization, before its removal)

These results describe the previous implementation with constructive initialization and 5% elites, not the current random-only/default-zero-elite solver. All three seeds produced the same initial and final feasible revenue on each instance:

| Instance | Initial revenue | Final revenue | Generations in ~5 seconds |
|---|---:|---:|---:|
| ep3-20-C-C-50 | 65,308 | 65,308 | 10,180–10,230 |
| ep3-40-D-R-50 | 26,588 | 26,588 | 7,050–7,410 |
| ep3-60-L-R-90 | 103,865 | 103,865 | 5,840–6,100 |

No search gain over the constructive seeds was observed in these short runs. The initial best is present in the searchable population, so this is an actual lack of improvement, not an inaccessible external baseline. Longer runs and operator tuning require separate evidence before claiming better solution quality.

Validation included independent scalar-versus-GPU penalty calculations, tournament/ranking cases, reproducible evolution, protected elites, raw infeasible outputs, multiple trucks, capacity, Stop, and invalid arguments. Existing applicable solver regressions passed. The unrelated test referring to missing `instances/E-n51-30.json` was excluded. Actual hidden-window Tk checks verified parameter forwarding, infeasibility labels and visibility of out-of-container boxes.
