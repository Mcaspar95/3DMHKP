Recurrent PPO temperature control for native Anchor-Repair SA
===========================================================

Scope: ep3-60-U-R-90, rotations, fresh original initial states, 300 wall-clock
seconds per episode. No incumbent/BKS seeding. An isolated experiment; the GUI,
production solver and ongoing 12-hour reheating experiment are unchanged.

Literature and implementation
-----------------------------
COOL: Mills, Ronagh and Tamblyn, Finding the ground state of spin Hamiltonians
with reinforcement learning, https://arxiv.org/abs/2003.00011 .
Recurrent PPO implementation: SB3-Contrib 2.9.2,
https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html .

This is a packing adaptation, not a reproduction of the paper's Ising model:
18 normalized search/time features replace spin-image CNN observations; each
policy controls one independent SA chain, not a population of spin replicas.
Separate 64-unit LSTMs feed actor and critic, each with a 64-unit hidden MLP.
The actor learns a Gaussian mean and a global log standard deviation. The
critic learns expected terminal best-packing profit. Hidden states reset at
each episode. No replay buffer or shared solutions between chains.

An action arrives every 5 seconds (60 decisions). It is a Gaussian residual
around the previous pilot's fixed log-temperature reference. A zero residual
reproduces that reference. A sigmoid maps the residual-plus-reference latent
to log temperatures between log(0.1) and log(0.05 * total item profit). The
latent action space is [-20,20]; standard PPO clips actions at that boundary.
The mapping permits cooling and reheating. The initial Gaussian std is .35;
its scalar log std is trainable. The reference cools toward T=5, with the same
2%-98% latent-reference clipping as the previous pilot.

Reward is zero for decisions 1-59, then best-ever feasible packing profit /
10000 at termination. This is a fixed positive scaling, with no subtraction
of starting profit, no intermediate reward and no discounting. Gamma=1 and
GAE lambda=1 give Monte Carlo terminal returns minus the learned value
baseline. A finite horizon is termination, never bootstrapped truncation.
The value head starts at 57 (570000 profit, a coarse prior on the established
scale) and is trained thereafter; this does not change the reward objective.

PPO: learning rate .0003, 4 epochs per batch, clipping .1, target KL .015,
value-loss coefficient .5, entropy coefficient .001, gradient norm cap .5.
A rollout contains eight complete 60-step episodes (480 transitions).
SB3's recurrent buffer preserves hidden states, sequence boundaries and masks.

Protocol
--------
Two independent training initializations: 101 and 202. Each gets 32 batches of
8 episodes = 256 episodes (512 total). Training order alternates by batch.
Solver seeds: 1000000 + model_seed*10000 + batch*8 + worker_lane.

Checkpoints at episodes 0,128,256 per model. After training, evaluate every
checkpoint in deterministic and stochastic modes on validation seeds
52001..52008. Each model's trained checkpoint/mode is selected by validation
mean only. Also record whether the initial policy would have been preferred;
never label the initial policy a learned improvement.

Final untouched test seeds 53001..53016 compare four methods:
  * Native adaptive 300-second SA (cooling-time-scale 300/900).
  * Initial deterministic fixed-reference schedule.
  * Best validation-selected trained policy from initialization 101.
  * Best validation-selected trained policy from initialization 202.
Paired solver seed/core mapping, shuffled method order per eight-seed block.
The full/half/quarter staged-reheating schedules share the native first
300 seconds, so separate 300-second runs would duplicate that baseline.
No compression of a 12-hour reheating schedule into 300 seconds is implied.

Total: 512 training + 96 validation + 64 test = 672 packing episodes,
56 CPU-hours, about 7 hours elapsed using eight physical SA cores. Controller
and learning use one additional CPU core; tiny networks do not need a GPU.
Workers: cores 0,1,9,15,16,17,18,23. Controller: core 22.
These are separate from the ongoing quarter-reheat run's assigned cores;
shared-machine overlap is recorded explicitly. Compare wall-clock throughput
with that caveat; held-out methods run with the same worker configuration.

All native work, policy inference and IPC after native startup count inside
the 300-second deadline. PPO updates, checkpoint IO and post-run independent
packing audits are outside that deadline. An exhausted vector environment's
automatic reset is inert: no next solver runs while PPO is training.

Verification and outputs
------------------------
preflight.py checks native trace identity for 3 seeds x 2000 proposals,
timed runs, terminal reward/no bootstrap, exact stored recurrent likelihood
replay, actual critic updates, hidden-state resets and checkpoint roundtrip.
A separate delayed-cue task checks that recurrent PPO learns usable memory.
run.py --budget 2 --interval .5 --batches 2 --suite pipeline_smoke exercises
the complete protocol, including selection, native baseline and report.

Each episode preserves actions, observations, packing, state and search
history. Independent Python decoding verifies both final and best states,
rotation geometry, bounds, overlap and profit. Native kernels also audit.

suite/manifest.json: parameters, versions, seeds and source SHA256 hashes.
suite/status.json: current phase and failures.
suite/training.json: batch profits, PPO losses/KL/value explained variance.
suite/validation.json, selection.json: all validation candidates and choices.
suite/test_results.json, summary.json, comparison.png: final held-out results,
paired win/tie/loss counts and exploratory paired bootstrap intervals.

The first training batch is not evidence that learning improves packing.
Assess trained policies against both baselines on untouched test seeds.
This is a small single-instance pilot, far below COOL's published training
episode count; failure here would not establish that recurrent PPO cannot
learn a packing temperature controller.

Run on bisorossus from /home/wendt/Projects/anchor_recurrent_ppo300_20261207:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 22 .venv/bin/python run.py
Dependencies are isolated in .venv and pinned in requirements.lock.txt.
