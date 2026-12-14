Normalized critic PPO experiment, 60-U-R-90 with rotations

No changes to the production solver or previous experiments.
Native search and actor architecture/settings are unchanged. The actor starts
at the fixed reference schedule. Only the baseline and its fitting change.

Critic: selected offline normalized-direct LSTM, seed 703, epoch 50.
Frozen training-derived per-decision feature normalization and target scaling.
Baseline = max(current archived best, predicted terminal profit), /10000.
All rewards remain zero except terminal best profit /10000, gamma=lambda=1.
The baseline is replayed causally BEFORE it sees the current batch outcomes.
Actor PPO then takes its usual four epochs. No critic loss enters actor PPO.
After actor updates, fit the external critic for up to 50 supervised steps.
Use the latest four batches (at most 32 episodes); six episodes per batch for
fitting, two for validation. Select among step 0,5,...,50 by validation MSE.
Both critic parameters and its Adam state roll back to the selected step.
Actor weights are asserted unchanged during the separate critic fitting.
Training loss uses the unbounded predictor; the baseline applies the known
archive lower bound. Original unused SB3 critic has zero value-loss weight.

Two learner initializations 101/202, 256 training episodes each, eight workers.
300 seconds, 60 actions (5-second intervals), unchanged inference accounting.
Training seeds: 4000000 + model_seed*10000 + batch*8 + lane.
Fresh validation seeds 62001..62008; fresh test seeds 63001..63016.
Offline pretraining used neither set. Best trained checkpoint and evaluation
mode selected on validation only; initial-policy fallback reported separately.

Final paired comparison: native adaptive SA, fixed reference, two new PPO
policies, previous PPO101 stochastic and previous PPO202 deterministic.
512 training + 96 validation + 96 test episodes = 704 episodes; about 7h20m.
Worker cores 0,1,9,15,16,17,18,23; controller core 22.

Preflight: causal trained-critic outputs, archive bound, save/load roundtrip,
native packing audits; then a complete short 60-decision pipeline exercise.
Fresh terminal reward and value metrics logged in suite/training.json.
Critic validation runs are not actor evaluation/selection runs. Earlier
behavior-policy returns can be imperfect calibration targets after policy
changes; the rolling recent-data window limits, but does not remove, this.
Improved value prediction is not assumed to imply improved search quality.

Run: /home/wendt/Projects/anchor_recurrent_ppo300_20261207/.venv/bin/python run.py
Remote: /home/wendt/Projects/anchor_ppo_normalized_20261209
Outputs: suite/status.json, manifest.json, training.json, validation.json,
selection.json, test_results.json, summary.json, comparison.png, convergence.png.
