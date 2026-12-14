Five-second PPO temperature schedule pilot

Instance: 60-U-R-90, rotations, unchanged native search, fresh initial states.
Five wall-clock seconds per run, 20 decisions every 250ms. Policy inference
and IPC inside the budget. Search throughput and overhead saved per episode.

Fresh calibration: 128 runs (alternating fixed reference and stochastic
reference). 96 whole runs fit the normalized direct LSTM; 32 select its
checkpoint. Per-decision input and target normalizers use only fitting runs.
No 300-second critic weights or normalizers are reused.

Two independent actor initializations, 128 training episodes each in 16
batches of eight. Separate critic fitting after actor updates: up to 50
supervised steps, recent four batches, six fit/two validation runs per batch.
The baseline used for actor updates has not fitted that batch's outcomes.
Terminal best profit /10000 is the only reward. Gamma=lambda=1; archive bound.

Validation: initial/mid/final policies, deterministic/stochastic, eight fresh
seeds 72001..72008. Final comparison: 16 fresh seeds 73001..73016, native
adaptive 5s SA (cooling-time-scale 5/900), fixed reference, two trained PPOs.
Training seeds 7000000+model_seed*10000+batch*8+lane; calibration starts9000000.
All seeds distinct between calibration, fitting, policy validation and tests.

128 calibration +256 training +96 validation +64 test =544 five-second runs.
Expected wall time about six minutes including initialization and critic fitting.
No extrapolation to 300-second quality is implied. Old 300s cohort stopped
by user; completed evidence remains in its original experiment directory.

Remote root: /home/wendt/Projects/anchor_ppo5_20261209
Python: /home/wendt/Projects/anchor_recurrent_ppo300_20261207/.venv/bin/python
Run bootstrap.py, then run.py. Outputs suite/summary.json and convergence.png.
