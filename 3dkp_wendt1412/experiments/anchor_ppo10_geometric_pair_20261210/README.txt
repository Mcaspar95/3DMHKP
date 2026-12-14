Ten-second repeat of the geometric-prior versus scratch PPO comparison

Only horizon duration and decision interval change:10wall-clock seconds,
20actions at0,.5,...,9.5seconds. Prior112->28 geometrically across those
20actions;28 is held for final.5seconds. Same64comparison seeds74001..74064,
model seeds101/202, calibration19000000..19000127, training seed formula
17000000+model_seed*10000+batch*8+lane, validation82001..82008.
Same eight worker cores and learner configuration as the completed5s study.

Each arm calibrates a fresh critic on128new10second trajectories,96fit/32val.
No5second weights or normalizers reused. Each of two independent actors gets
128training episodes. Critic standardized/bounded by archived best, fitted
separately after actor PPO updates. Actor4epochs/batch, terminal reward only.
Gamma=lambda1. Prior residualstd.35; scratch absolute latentstd1.8.
Initial means zero; scratch deterministic action givesT56.268.

Checkpoint/mode selection uses8validation seeds, initial/mid/final candidates.
Final64seed test includes both trained policies, fixed112->28 and noisy-prior
controls in prior arm; random/constant controls in scratch arm; native adaptive
SA in both. Native cooling-time-scale10/900. Arms run sequentially on samecores.
1600episodes, approximately35minutes. All inference/IPC inside episode budgets.

These64test seeds were used for earlier schedule selection; comparisons are
exploratory. Same seeds permit paired descriptive5s/10s comparisons but are not
an independent confirmation. Old results preserved in previous experiment.

Remote:/home/wendt/Projects/anchor_ppo10_geometric_pair_20261210
Pipeline:check.py;launch.py startsdriver.py; results copied bycollect.py.
Output comparison.json plus per-arm training/validation/schedules/test evidence.
