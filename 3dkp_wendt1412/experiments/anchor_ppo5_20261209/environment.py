"""Gymnasium interface to the unchanged, persistent native Anchor-Repair kernel."""
import json, math, os, selectors, subprocess, time
from pathlib import Path
import gymnasium as gym
import numpy as np
from audit import load_input, audit_packing, decode_state
from controller_utils import features, reference_mu, temperature, save

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'inputs/ep3-60-U-R-90.txt'
CORES = [0, 1, 9, 15, 16, 17, 18, 23]

def audit(folder, budget, controlled=True, fixed=False):
    folder = Path(folder)
    result = json.loads((folder / 'result.json').read_text())
    data = load_input(INPUT)
    audit_packing(data, result['packing'], result['revenue'])
    for key, score in [('best_state', 'revenue'), ('current_state', 'current_revenue')]:
        boxes, profit = decode_state(data, result[key])
        assert profit == result[score]
        audit_packing(data, boxes, profit)
        if key == 'best_state':
            assert boxes == result['packing']
    history = [json.loads(x) for x in (folder / 'history.jsonl').read_text().splitlines()]
    assert all(a['best'] <= b['best'] for a, b in zip(history, history[1:]))
    assert history[-1]['best'] == result['revenue']
    if not fixed:
        assert budget <= result['elapsed_seconds'] < budget + .25
    if controlled:
        trajectory = json.loads((folder / 'trajectory.json').read_text())
        transitions = trajectory['transitions']
        actions = [json.loads(x) for x in (folder / 'actions.jsonl').read_text().splitlines()]
        assert len(actions) == len(transitions) == result['decisions'] == trajectory['horizon']
        assert all(t['reward'] == 0 for t in transitions[:-1])
        assert math.isclose(transitions[-1]['reward'], result['revenue'] / 10000)
        for a, t in zip(actions, transitions):
            assert math.isclose(a['temperature'], t['temperature'], rel_tol=1e-12)
            assert .1 <= a['temperature'] <= .05 * sum(i['profit'] for i in data['items'].values()) + 1e-7
        if not fixed:
            assert all(a['seconds'] < (a['tick'] + 1) * trajectory['interval'] for a in actions)
    summary = dict(status='passed', profit=result['revenue'], steps=result['steps'])
    save(folder / 'audit.json', summary)
    return result

class AnchorEnv(gym.Env):
    """One configured episode, followed by an inert automatic vector reset.

    Reconfigure between PPO rollouts. No solver is running during PPO updates,
    checkpoint validation, or the next episode's setup. Auto-reset returns zeros;
    another step without configure() is an error, not a hidden extra episode.
    """
    metadata = {}
    def __init__(self, core=None, budget=300., interval=5., fixed=0):
        super().__init__()
        self.core, self.budget, self.interval, self.fixed = core, budget, interval, fixed
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (18,), np.float32)
        self.action_space = gym.spaces.Box(-20., 20., (1,), np.float32)
        self.process = None
        self.pending = None
        self.stderr = None

    def configure(self, folder, solver_seed, constant=None, trace=False):
        self.close()
        self.pending = (Path(folder), int(solver_seed), constant, trace)

    def _read(self):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.budget + 30):
                raise TimeoutError('Native SA stopped responding')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Native SA disconnected: {self.folder}')
        return json.loads(line)

    def _features(self):
        f, gain = features(self.obs, self.previous_best, self.previous_gain)
        self.previous_best, self.previous_gain = self.obs['best'], gain
        return np.asarray(f, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.pending is None:
            return np.zeros(18, dtype=np.float32), {'inactive': True}
        self.folder, self.solver_seed, self.constant, trace = self.pending
        self.pending = None
        self.folder.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(ROOT / 'rl_env'), '--input', str(INPUT), '--output', str(self.folder),
               '--seed', str(self.solver_seed), '--seconds', str(self.budget), '--interval', str(self.interval)]
        if self.fixed:
            cmd += ['--fixed-steps-per-action', str(self.fixed)]
        if trace:
            cmd += ['--trace']
        if self.core is not None:
            cmd = ['taskset', '-c', str(self.core), *cmd]
        self.stderr = self.folder.with_suffix('.stderr').open('w')
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.stderr, text=True, bufsize=1)
        self.obs = self._read()
        self.previous_best, self.previous_gain = None, 0
        self.transitions, self.observations = [], [self.obs]
        return self._features(), {'solver_seed': self.solver_seed}

    def step(self, action):
        if self.process is None:
            raise RuntimeError('Configure a fresh episode before stepping this environment')
        latent = float(np.asarray(action).reshape(-1)[0])
        assert math.isfinite(latent)
        temp = temperature(reference_mu(self.obs) + latent, self.obs['total_profit'])
        if self.constant is not None:
            temp = self.constant
        transition = dict(latent_residual=latent, temperature=temp, seconds=self.obs['seconds'], reward=0.)
        self.process.stdin.write(format(temp, '.17g') + '\n')
        self.process.stdin.flush()
        self.obs = self._read()
        self.observations.append(self.obs)
        done = self.obs['done']
        reward = self.obs['best'] / 10000. if done else 0.
        transition['reward'] = reward
        self.transitions.append(transition)
        obs = self._features()
        info = {}
        if done:
            assert self.process.wait(timeout=10) == 0
            save(self.folder / 'trajectory.json', dict(solver_seed=self.solver_seed,
                 interval=self.interval, horizon=round(self.budget / self.interval),
                 transitions=self.transitions, observations=self.observations,
                 reward_definition='terminal best profit / 10000; zero otherwise'))
            result = audit(self.folder, self.budget, fixed=bool(self.fixed))
            info = dict(profit=result['revenue'], folder=str(self.folder),
                        episode={'r': reward, 'l': len(self.transitions)})
            self.close()
        # A finite horizon is termination, not a time-limit truncation: no bootstrap.
        return obs, reward, bool(done), False, info

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=10)
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None
        if self.stderr is not None:
            self.stderr.close()
            self.stderr = None
