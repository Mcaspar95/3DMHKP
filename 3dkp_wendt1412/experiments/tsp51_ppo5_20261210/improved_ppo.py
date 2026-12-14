"""Frozen-before-rollout critic baseline, followed by separate supervised fitting."""
import copy,os
from pathlib import Path
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from offline_critic import Critic

ROOT=Path(__file__).resolve().parent
TOTAL=1000.

class ImprovedPPO(RecurrentPPO):
    def _setup_model(self):
        recent = getattr(self, "recent_episodes", [])
        super()._setup_model()
        stats=dict(np.load(ROOT/os.environ['TSP_ARM']/'assets/normalization.npz'))
        self.external_critic=Critic('normalized_direct',stats).to(self.device)
        checkpoint=torch.load(ROOT/os.environ['TSP_ARM']/'assets/selected.pt',map_location=self.device,weights_only=True)
        self.external_critic.load_state_dict(checkpoint['state'])
        self.critic_optimizer=torch.optim.Adam(self.external_critic.parameters(),lr=3e-4,eps=1e-5)
        self.recent_episodes=recent

    def _get_torch_save_params(self):
        state,variables=super()._get_torch_save_params()
        return state+['external_critic','critic_optimizer'],variables

    def train(self):
        b=self.rollout_buffer
        assert b.observations.shape[:2]==(self.n_steps,self.n_envs)
        assert np.all(b.episode_starts[0]) and not np.any(b.episode_starts[1:])
        assert np.all(b.rewards[:-1]==0)
        x=torch.tensor(b.observations.transpose(1,0,2),device=self.device)
        # Calibration and PPO both use 20 decisions over five seconds.
        assert self.n_steps==20
        best=x[:,:,8]*TOTAL
        target=torch.tensor(b.rewards[-1]*100.,device=self.device)
        self.external_critic.eval()
        with torch.no_grad():
            raw=self.external_critic(x,best)
            pred=torch.maximum(raw,best)
        values=pred.cpu().numpy().T/100.
        returns=np.broadcast_to(b.rewards[-1],values.shape).copy()
        b.values=values.copy();b.returns=returns;b.advantages=returns-values
        self.logger.record('critic/preupdate_rmse',float(((pred-target[:,None])**2).mean().sqrt()))
        self.logger.record('critic/preupdate_late_rmse',float(((pred[:,16:]-target[:,None])**2).mean().sqrt()))
        self.logger.record('critic/preupdate_ev',float(1-torch.var(pred-target[:,None],unbiased=False)/torch.var(target,unbiased=False).clamp_min(1e-12)))
        # The critic used for these advantages has never fitted these outcomes.
        # PPO's original critic has zero loss weight; actor updates stay at four.
        actor_before={k:v.detach().clone() for k,v in self.policy.state_dict().items()}
        super().train()
        actor_after={k:v.detach().clone() for k,v in self.policy.state_dict().items()}
        self.recent_episodes.append((x.detach().cpu(),best.detach().cpu(),target.detach().cpu()))
        self.recent_episodes=self.recent_episodes[-4:]
        xx=torch.cat([r[0] for r in self.recent_episodes]).to(self.device)
        bb=torch.cat([r[1] for r in self.recent_episodes]).to(self.device)
        yy=torch.cat([r[2] for r in self.recent_episodes]).to(self.device)
        ids=torch.arange(len(xx),device=self.device)
        # Two complete runs per batch are validation-only for critic fitting.
        val=ids[ids%8>=6];fit=ids[ids%8<6]
        with torch.no_grad():
            best_loss=float(((self.external_critic(xx[val],bb[val])-yy[val,None])**2).mean())
        selected=copy.deepcopy(self.external_critic.state_dict())
        selected_optimizer=copy.deepcopy(self.critic_optimizer.state_dict())
        selected_step=0
        for step in range(1,51):
            self.external_critic.train()
            loss=(((self.external_critic(xx[fit],bb[fit])-yy[fit,None])/self.external_critic.y_sd)**2).mean()
            assert torch.isfinite(loss)
            self.critic_optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(self.external_critic.parameters(),.5)
            self.critic_optimizer.step()
            if step%5==0:
                self.external_critic.eval()
                with torch.no_grad():
                    error=float(((self.external_critic(xx[val],bb[val])-yy[val,None])**2).mean())
                if error<best_loss:
                    best_loss=error;selected_step=step
                    selected=copy.deepcopy(self.external_critic.state_dict())
                    selected_optimizer=copy.deepcopy(self.critic_optimizer.state_dict())
        self.external_critic.load_state_dict(selected)
        self.critic_optimizer.load_state_dict(selected_optimizer)
        assert all(torch.equal(v,self.policy.state_dict()[k]) for k,v in actor_after.items())
        self.logger.record('critic/selected_fit_steps',selected_step)
        self.logger.record('critic/validation_rmse',best_loss**.5)
        self.logger.record('critic/actor_changed',int(any(not torch.equal(v,actor_after[k]) for k,v in actor_before.items())))
