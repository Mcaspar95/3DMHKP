# Ten-second PPO: 1,024 training episodes per learner

Continue the completed `anchor_ppo10_geometric_pair_20261210` experiment from 128 to 1,024 training episodes per learner on 60-U-R-90 with rotations. Two independent model seeds (101, 202) are retained for each initialization: geometric cooling from 112 to 28 as a prior, and learning from scratch with random temperatures.

Each SA episode retains its 10-second budget and 20 temperature decisions at 0.5-second intervals. Actor and critic weights, both optimizer states, and the recent four training batches used by the critic are restored from checkpoint 16. `resume_check.py` verifies exact restoration against the saved checkpoint data before launch. The extension fixes checkpoint loading to preserve the saved recent-batch buffer.

Each learner receives 896 additional training episodes, continuing the existing seed formula. Validation checkpoints occur at 256, 512, 768, and 1,024 total episodes, using the original eight validation seeds and both deterministic and stochastic actions. Previously validated checkpoints remain eligible for selection.

Both the validation-selected policy and the final 1,024-episode policy are compared on the same 64 seeds (74001–74064). The final policy's deterministic/stochastic mode is selected using validation only. Controls are rerun: geometric cooling, noisy geometric prior, constant temperature, random temperatures, and native SA. These 64 seeds previously informed prior selection, so their comparison remains exploratory rather than an untouched test set.

The continuation comprises 3,584 training episodes, 256 validation episodes, and 896 comparison episodes: 4,736 new SA runs with feasibility and decoder audits. Earlier training and validation summaries are retained in the learning history. No new critic calibration is performed.

The two initialization arms run sequentially, with eight pinned SA workers per batch. Expected total duration is approximately 1 hour 45 minutes including learning and evaluation. `driver.py` runs the protocol, `compare.py` checks all audits and produces paired comparisons, and `schedules.py` plots actual deterministic temperature trajectories over training. `collect.py` retrieves final artifacts automatically.
