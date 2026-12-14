"""Verify continuation restores all learned states, including recent critic data."""
import subprocess,sys,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
code='''
import torch,numpy as np
from pathlib import Path
from stable_baselines3.common.save_util import load_from_zip_file
from improved_ppo import ImprovedPPO,ROOT
torch.set_num_threads(1)
def same(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
 if isinstance(a,np.ndarray):return np.array_equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
 if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
 return a==b
for seed in [101,202]:
 path=ROOT.parent.parent/'anchor_ppo10_geometric_pair_20261210'/ROOT.name/'suite'/f'model{seed}'/'checkpoint16.zip'
 data,params,_=load_from_zip_file(path,device='cpu')
 m=ImprovedPPO.load(path,device='cpu')
 assert m.num_timesteps==2560 and len(m.recent_episodes)==4
 assert same(data['recent_episodes'],m.recent_episodes)
 for name,state in [('policy',m.policy.state_dict()),('policy.optimizer',m.policy.optimizer.state_dict()),('external_critic',m.external_critic.state_dict()),('critic_optimizer',m.critic_optimizer.state_dict())]:
  assert same(params[name],state),name
 assert m.n_steps==20 and m.n_epochs==4 and m.gamma==1 and m.gae_lambda==1
 print(ROOT.name,seed,'all learned states restored exactly',flush=True)
'''
if __name__=='__main__':
    for arm in ['prior','scratch']:
        subprocess.run([sys.executable,'-c',code],cwd=R/arm,check=True)
    files=[R.parent/'anchor_ppo10_geometric_pair_20261210'/a/'suite'/f'model{s}'/'checkpoint16.zip' for a in ['prior','scratch'] for s in [101,202]]
    (R/'preflight.json').write_text(json.dumps(dict(status='passed',models=4,actor_and_critic_exact=True,
        both_optimizers_exact=True,recent_critic_buffer_exact=True,previous_episodes_per_model=128,
        source_checkpoint_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2))
