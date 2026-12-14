"""Fail-fast checks of solver identity, PPO recurrence, terminal rewards and learning."""
import json, subprocess, time
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO
from environment import ROOT, INPUT, AnchorEnv
from controller_utils import save
from ppo import create_model, vector_env, configure_batch

class RolloutAudit(BaseCallback):
    def _on_step(self):
        return True
    def _on_rollout_end(self):
        b = self.model.rollout_buffer
        assert np.all(b.rewards[:-1] == 0)
        assert np.all(b.rewards[-1] > 0)
        assert np.all(b.episode_starts[0] == 1)
        assert np.all(b.episode_starts[1:] == 0)
        assert np.allclose(b.returns, b.rewards[-1][None, :], atol=1e-5)
        # Replay the stored recurrent sequences before any optimization. This
        # checks action likelihoods against the rollout's exact hidden states.
        for sample in b.get():
            with torch.no_grad():
                _, logp, _ = self.model.policy.evaluate_actions(sample.observations,
                    sample.actions, sample.lstm_states, sample.episode_starts)
            mask = sample.mask > 1e-8
            assert torch.allclose(logp[mask], sample.old_log_prob[mask], atol=1e-5)

class RememberCue(gym.Env):
    """Only the first observation reveals the sign rewarded four steps later."""
    def __init__(self):
        self.observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.action_space = gym.spaces.Box(-20., 20., (1,), np.float32)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.cue = float(self.np_random.choice([-1, 1]))
        self.tick = 0
        return np.array([self.cue, 0], np.float32), {}
    def step(self, action):
        self.tick += 1
        done = self.tick == 4
        return np.array([0, self.tick/4], np.float32), float(done and action[0]*self.cue > 0), done, False, {}

def memory_accuracy(model, reset_memory=False):
    env = RememberCue()
    hits = []
    for seed in range(1000, 1100):
        obs, _ = env.reset(seed=seed)
        state = None
        for t in range(4):
            action, state = model.predict(obs, state=None if reset_memory else state,
                episode_start=np.array([t == 0 or reset_memory]), deterministic=True)
            obs, reward, done, _trunc, _info = env.step(action)
        hits.append(reward)
    return float(np.mean(hits))

def main():
    torch.set_num_threads(1)
    out = ROOT/'preflight'
    out.mkdir()
    for binary, source in [('anchor_sa','anchor_sa.c'), ('rl_env','rl_env.c')]:
        subprocess.run(['cc','-O3','-std=c11','-Wall','-Wextra','-Werror','-I',str(ROOT/'src'),
                        str(ROOT/'src'/source),'-lm','-o',str(ROOT/binary)], check=True)
    for seed in (1, 2, 3):
        native, controlled = out/f'native{seed}', out/f'controlled{seed}'
        subprocess.run([str(ROOT/'anchor_sa'),'--input',str(INPUT),'--output',str(native),
            '--seed',str(seed),'--iterations','2000','--temperature','1000','--cooling-rate','1','--trace'],
            check=True, stdout=subprocess.DEVNULL)
        env = AnchorEnv(budget=2, interval=1, fixed=1000)
        env.configure(controlled, seed, constant=1000, trace=True)
        env.reset()
        for _ in range(2):
            _, _, done, truncated, _ = env.step([0])
            assert not truncated
        assert done
        assert (native/'trace.jsonl').read_bytes() == (controlled/'trace.jsonl').read_bytes()
    for seed in (4, 5):
        env = AnchorEnv(budget=2, interval=.25)
        env.configure(out/f'timed{seed}', seed)
        env.reset()
        for _ in range(8):
            env.step([0])
        env.reset()
        assert env.process is None  # Auto-reset must not spend any solver budget.
        try:
            env.step([0])
            raise AssertionError('Inactive episode accepted an action')
        except RuntimeError:
            pass
    vec = vector_env(budget=4, interval=1, fixed=40, cores=[0, 1])
    try:
        model = create_model(vec, 777, horizon=4)
        initial_critic = model.policy.value_net.weight.detach().clone()
        for batch in range(2):
            configure_batch(vec, out/f'ppo{batch}', [10+batch*2, 11+batch*2])
            model.set_env(vec, force_reset=True)
            model.learn(8, reset_num_timesteps=False, callback=RolloutAudit())
        assert not torch.equal(initial_critic, model.policy.value_net.weight)
        assert all(torch.isfinite(p).all() for p in model.policy.parameters())
        probe = np.zeros((2,18),np.float32)
        a, state = model.predict(probe, episode_start=np.ones(2,bool), deterministic=True)
        b, _ = model.predict(probe, state=state, episode_start=np.ones(2,bool), deterministic=True)
        assert np.array_equal(a,b)
        model.save(out/'roundtrip')
        restored = RecurrentPPO.load(out/'roundtrip', device='cpu')
        c, _ = restored.predict(probe, episode_start=np.ones(2,bool), deterministic=True)
        assert np.array_equal(a,c)
    finally:
        vec.close()
    mem = DummyVecEnv([RememberCue for _ in range(8)])
    model = RecurrentPPO('MlpLstmPolicy', mem, seed=991, device='cpu', n_steps=32,
        batch_size=256, n_epochs=4, learning_rate=.001, gamma=1, gae_lambda=1,
        policy_kwargs=dict(lstm_hidden_size=16, net_arch=dict(pi=[16],vf=[16]),
                           log_std_init=-.7, enable_critic_lstm=True))
    before = memory_accuracy(model)
    model.learn(32768)
    after = memory_accuracy(model)
    without_memory = memory_accuracy(model, reset_memory=True)
    assert after >= .9 and after - without_memory >= .3, (before,after,without_memory)
    save(out/'passed.json', dict(status='passed', native_trace_identity_seeds=[1,2,3],
        proposals_per_trace=2000, terminal_returns_and_no_bootstrap=True,
        stored_recurrent_logprob_replay=True, critic_updated=True, episode_hidden_state_reset=True,
        checkpoint_roundtrip=True, native_timed_runs=2, no_solver_running_during_updates=True,
        delayed_memory_task=dict(before=before, after=after, reset_memory=without_memory)))
    print((out/'passed.json').read_text(), flush=True)

if __name__ == '__main__':
    main()
