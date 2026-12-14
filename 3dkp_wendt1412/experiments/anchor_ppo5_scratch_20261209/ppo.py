"""COOL-inspired recurrent PPO, using SB3-Contrib's sequence-aware PPO buffer."""
import math
import numpy as np
import torch
from improved_ppo import ImprovedPPO as RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from environment import AnchorEnv, CORES

def vector_env(budget=300., interval=5., fixed=0, cores=CORES):
    return SubprocVecEnv([lambda core=c: AnchorEnv(core, budget, interval, fixed)
                         for c in cores], start_method='spawn')

def configure_batch(vec, directory, seeds):
    for i, seed in enumerate(seeds):
        vec.env_method('configure', str(directory / f'seed{seed}'), seed, indices=i)

def create_model(vec, seed, horizon=60):
    torch.set_num_threads(1)
    model = RecurrentPPO('MlpLstmPolicy', vec, seed=seed, device='cpu',
        learning_rate=3e-4, n_steps=horizon, batch_size=horizon * vec.num_envs,
        n_epochs=4, gamma=1., gae_lambda=1., clip_range=.1, target_kl=.015,
        ent_coef=.001, vf_coef=0., max_grad_norm=.5, verbose=0,
        policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1,
            shared_lstm=False, enable_critic_lstm=True,
            net_arch=dict(pi=[64], vf=[64]), log_std_init=math.log(1.8)))
    with torch.no_grad():
        # Zero mean starts at a constant log-temperature center, independent of time.
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()
        # A prior value of 570000 profit is on the observed scale, and is learned
        # thereafter. Rewards themselves are neither centered nor shaped.
        model.policy.value_net.weight.zero_()
        model.policy.value_net.bias.fill_(57.)
    return model

def evaluate_batch(model, vec, directory, seeds, deterministic, policy_seed):
    torch.manual_seed(policy_seed)
    configure_batch(vec, directory, seeds)
    obs = vec.reset()
    starts = np.ones(vec.num_envs, dtype=bool)
    state = None
    infos_final = []
    for _ in range(model.n_steps):
        action, state = model.predict(obs, state=state, episode_start=starts,
                                      deterministic=deterministic)
        obs, rewards, dones, infos = vec.step(action)
        starts = dones
        if dones.any():
            assert dones.all()
            infos_final = infos
    assert len(infos_final) == vec.num_envs
    return [int(i['profit']) for i in infos_final]
