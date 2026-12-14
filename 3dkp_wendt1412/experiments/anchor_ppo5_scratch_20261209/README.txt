No-prior five-second temperature learning, 60-U-R-90 with rotations

Same native solver, seeds, cores, 5-second budgets and 20 actions as prior pilot.
Action: T=exp(log(.1)+sigmoid(z)*(log(.05*total_profit)-log(.1))).
No reference_mu or time-dependent schedule enters this mapping. Initially
z~N(0,1.8^2), independently each decision; the mean head starts at zero.
Time remains an observation, allowing the policy to learn scheduling.
The wider std1.8 replaces the prior pilot's .35. This is a random-start
comparison, not a pure one-factor ablation of reference subtraction.

Critic calibration:128 random-temperature runs, same seeds as previous128
calibration runs;96 fit and32 validation. No reference trajectories, pretrained
weights or normalizers are reused. Actor training:2 seeds x128 five-second
runs. Same normalized bounded critic, separate fitting, reward and optimizer.
Calibration seeds9000000..9000127; train7000000+model_seed*10000+batch*8+lane;
validation72001..72008; test73001..73016. Prior experiment already used these
test seeds, so this is a paired exploratory comparison, not fresh confirmation.

Validation selects checkpoint and deterministic/stochastic evaluation mode.
Random baseline: untrained stochastic policy, not zero-noise constant temp.
Final test: random baseline, native adaptive SA, two scratch learners.
Reevaluate fixed schedule and both prior-based selected policies with their
ORIGINAL environment/action mapping, same16test seeds and same8worker cores.
An additional initial deterministic constant-temperature control distinguishes learning from simply removing exploration noise. All model choices are frozen before tests. Compare per-seed deltas and intervals.
No claim that differences are attributable solely to the schedule prior.

Run bootstrap.py,run.py,prior_recheck.py,compare.py in that order using the
previous PPO experiment's .venv. Remote /home/wendt/Projects/anchor_ppo5_scratch_20261209.
608 episodes total, about6-7minutes. Final paired report comparison.json;
individual training/validation/test data in suite/, prior reevaluations prior_test/.
