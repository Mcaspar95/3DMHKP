Five-second PPO: geometric112->28 prior versus random initialization

Same 60-U-R-90 instance with rotations, native kernel and5s wall budget.
20temperature actions at0,.25,...,4.75s. Prior zero residual gives exactly
T[k]=112*(28/112)^(k/19). Last temperature28 held for final.25s.
Scratch mapping has no time-dependent term; initial latent mean0,std1.8.
Prior residual initial std.35. This compares two starting strategies, not
an isolated one-factor prior ablation; exploration spread also differs.

Each arm: fresh128calibration episodes (96fit/32validation), two actor
initializations101/202 with128training episodes each. Same seeds across arms,
new from previous PPO training. Critic standardized and independently fitted
from each arm's own calibration; no old weights or normalization reused.
Terminal best profit reward only, gamma=lambda1; critic archive lower bound.
Separate critic fitting after actor updates, as in previous5s experiments.

Calibration seeds19000000..19000127. Training17000000+model_seed*10000+batch*8+lane.
Policy validation82001..82008. Test74001..74064: the same64seeds used to select
this prior in the schedule sweep. These are NOT fresh confirmation seeds;
results must be treated as an exploratory matched comparison.
Select initial/mid/final checkpoint and stochastic/deterministic mode using
validation only. Report best trained candidate and whether initial was preferred.

Five test methods per arm. Prior: native adaptiveSA, fixed112->28, untrained
noisy prior, two trainedPPOs. Scratch: native adaptiveSA, untrained random,
untrained constantT56.268, two trainedPPOs. Seed/core mapping fixed acrossarms.
Arms run sequentially on same eight physical cores. Test order randomized
within each8seed block. No network or solver changes during the experiment.

1600episodes total, about18minutes. Finalcomparison.json gives paired deltas
against baseline schedules and prior-based trained policies. All packings
independently audited. More accurate value estimates are not assumed to
improve search outcomes. Primary comparisons on64seeds; no pooled results.

Remote:/home/wendt/Projects/anchor_ppo5_geometric_pair_20261209
Pipeline:prior/bootstrap.py,prior/run.py,scratch/bootstrap.py,scratch/run.py,compare.py.
