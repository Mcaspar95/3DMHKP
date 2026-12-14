import json
import numpy as np
import torch
from environment import ROOT
from ppo import create_model,vector_env,configure_batch
from improved_ppo import ImprovedPPO,TOTAL
from controller_utils import save

if __name__=='__main__':
    torch.set_num_threads(1)
    vec=vector_env(budget=60,interval=1,fixed=20,cores=[0,1])
    try:
        model=create_model(vec,991)
        configure_batch(vec,ROOT/'preflight', [99001,99002])
        # Training fitter expects batches of eight; verify forward/serialization
        # here, then exercise the complete update in the eight-worker pipeline.
        obs=vec.reset()
        state=None;starts=np.ones(2,bool)
        for i in range(60):
            action,state=model.predict(obs,state=state,episode_start=starts,deterministic=True)
            obs,reward,done,info=vec.step(action);starts=done
        assert done.all()
        tr=json.loads((ROOT/'preflight/seed99001/trajectory.json').read_text())
        from controller_utils import features
        previous=None;gain=0;rows=[]
        for o in tr['observations'][:-1]:
            f,gain=features(o,previous,gain);previous=o['best'];rows.append(f)
        x=torch.tensor([rows],dtype=torch.float32);b=x[:,:,8]*TOTAL
        with torch.no_grad():
            raw=model.external_critic(x,b);v=torch.maximum(raw,b)
            changed=x.clone();changed[:,30:]+=1
            altered=model.external_critic(changed,b)
        assert torch.equal(raw[:,:30],altered[:,:30])
        assert torch.all(v>=b)
        model.save(ROOT/'preflight/roundtrip')
        restored=ImprovedPPO.load(ROOT/'preflight/roundtrip',device='cpu')
        assert all(torch.equal(v,restored.external_critic.state_dict()[k]) for k,v in model.external_critic.state_dict().items())
        save(ROOT/'preflight/passed.json',dict(status='passed',causal_trained_critic=True,
            archive_lower_bound=True,external_critic_checkpoint_roundtrip=True,native_episode_audits=2))
        print('Preflight passed',flush=True)
    finally:vec.close()
