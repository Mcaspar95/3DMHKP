"""Calibrate the critic on five-second data, without any test-seed exposure."""
import copy,json,time
import numpy as np
import torch
from environment import ROOT
from ppo import vector_env,configure_batch
from controller_utils import features,save
from offline_critic import Critic

if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(703)
    root=ROOT/'calibration';root.mkdir()
    vec=vector_env(budget=5,interval=.25)
    rng=np.random.default_rng(9001)
    rows=[];best=[];targets=[]
    try:
        for batch in range(16):
            seeds=[19000000+batch*8+i for i in range(8)]
            configure_batch(vec,root/f'batch{batch}',seeds)
            vec.reset()
            for tick in range(20):
                action=np.zeros((8,1),np.float32) if batch%2==0 else rng.normal(0,.35,(8,1)).astype(np.float32)
                _obs,_reward,done,_info=vec.step(action)
            assert done.all()
            for seed in seeds:
                tr=json.loads((root/f'batch{batch}'/f'seed{seed}'/'trajectory.json').read_text())
                assert len(tr['observations'])==21
                prev=None;gain=0;xx=[]
                for o in tr['observations'][:-1]:
                    f,gain=features(o,prev,gain);prev=o['best'];xx.append(f)
                rows.append(xx);best.append([o['best'] for o in tr['observations'][:-1]]);targets.append(tr['observations'][-1]['best'])
            print(json.dumps(dict(calibration_batch=batch+1,of=16)),flush=True)
    finally:vec.close()
    x=np.array(rows,np.float32);b=np.array(best,np.float32);y=np.array(targets,np.float32)
    ids=np.arange(128);train=ids[ids%8<6];val=ids[ids%8>=6]
    xm=x[train].mean(axis=0);xs=x[train].std(axis=0)
    for col in [0,1,2,3,4,5,6,17]:xm[:,col]=0;xs[:,col]=1
    gain=y[train,None]-b[train]
    stats=dict(x_mean=xm,x_sd=np.maximum(xs,.0001),y_mean=np.asarray(y[train].mean()),
        y_sd=np.asarray(y[train].std()),gain_mean=gain.mean(axis=0),gain_sd=np.maximum(gain.std(axis=0),100.))
    assets=ROOT/'assets';assets.mkdir();np.savez(assets/'normalization.npz',**stats)
    np.savez_compressed(root/'dataset.npz',x=x,best=b,y=y,train=train,validation=val)
    x=torch.tensor(x);b=torch.tensor(b);y=torch.tensor(y)
    model=Critic('normalized_direct',stats)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5)
    best_loss=float('inf');history=[]
    for epoch in range(201):
        if epoch:
            for ids in torch.tensor(train)[torch.randperm(len(train))].split(32):
                loss=(((model(x[ids],b[ids])-y[ids,None])/model.y_sd)**2).mean()
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        if epoch%5==0:
            with torch.no_grad():error=float(((model(x[val],b[val])-y[val,None])**2).mean())
            history.append(dict(epoch=epoch,validation_rmse=error**.5))
            if error<best_loss:
                best_loss=error
                torch.save(dict(state=copy.deepcopy(model.state_dict()),epoch=epoch,seed=703),assets/'selected.pt')
    save(root/'fit.json',dict(history=history,selected_validation_rmse=best_loss**.5,
        calibration_runs=128,training_runs=96,validation_runs=32,budget=5,decisions=20))
    print('Five-second critic calibration complete',flush=True)
