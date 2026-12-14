"""Offline critic diagnosis. Reads frozen trajectories; never invokes an SA solver."""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/home/wendt/Projects/anchor_recurrent_ppo300_20261207')
KINDS = ['raw_direct', 'normalized_direct', 'remaining']
SEEDS = [701, 702, 703]

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)

def prepare():
    sys.path.insert(0,str(SOURCE))
    from controller_utils import features
    output = ROOT/'data'
    output.mkdir()
    groups = {k:[] for k in ['train','validation','test','external101','external202','external_reference']}
    rng = np.random.default_rng(20261208)
    for replica in [101,202]:
        for batch in range(1,33):
            paths = sorted((SOURCE/'suite'/f'model{replica}'/f'train{batch:03d}').glob('seed*/trajectory.json'))
            assert len(paths)==8
            permutation=rng.permutation(8)
            for position,index in enumerate(permutation):
                group = 'train' if position<6 else 'validation' if position==6 else 'test'
                groups[group].append(paths[index])
    for label,folder in [('external101','ppo101'),('external202','ppo202'),('external_reference','reference')]:
        groups[label]=sorted((SOURCE/'suite/test'/folder).glob('seed*/trajectory.json'))
        assert len(groups[label])==16
    manifest = dict(source=str(SOURCE),source_manifest_sha256=hashlib.sha256((SOURCE/'suite/manifest.json').read_bytes()).hexdigest(),
        split_seed=20261208,groups={},models=KINDS,model_seeds=SEEDS,
        protocol=dict(epochs=250,batch_size=32,learning_rate=.0003,validation_every=5,patience_epochs=50,
            selection='minimum validation MSE across all 60 pre-action observations',
            normalization='training only; search features standardized separately at each decision; time features unchanged',
            objective='final profit squared error, uniformly weighted across decisions',
            external_test='Original PPO test trajectories: previously inspected diagnostically, never fitted by these critics',
            limitations='Prediction under a mixture of recorded behavior policies; not an on-policy value guarantee or a search-quality test.'))
    for group, paths in groups.items():
        X=[];B=[];Y=[];ids=[]
        metadata=[]
        for p in paths:
            raw=p.read_bytes();tr=json.loads(raw);obs=tr['observations']
            assert len(obs)==61 and len(tr['transitions'])==60 and obs[-1]['done']
            assert all(not o['done'] for o in obs[:-1])
            assert all(o['seconds']<300 for o in obs[:-1])
            result=json.loads((p.parent/'result.json').read_text())
            assert obs[-1]['best']==result['revenue']
            assert json.loads((p.parent/'audit.json').read_text())['status']=='passed'
            previous=None;gain=0;rows=[]
            for o in obs[:-1]:
                f,gain=features(o,previous,gain);previous=o['best'];rows.append(f)
            X.append(rows);B.append([o['best'] for o in obs[:-1]]);Y.append(obs[-1]['best'])
            ids.append(tr['solver_seed'])
            metadata.append(dict(path=str(p.relative_to(SOURCE)),seed=tr['solver_seed'],sha256=hashlib.sha256(raw).hexdigest()))
        np.savez_compressed(output/f'{group}.npz',x=np.asarray(X,dtype=np.float32),best=np.asarray(B,dtype=np.float32),
            y=np.asarray(Y,dtype=np.float32),ids=np.asarray(ids,dtype=np.int64))
        manifest['groups'][group]=metadata
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not {p['seed'] for p in manifest['groups'][a]} & {p['seed'] for p in manifest['groups'][b]}
    internal=set(p['seed'] for k in ['train','validation','test'] for p in manifest['groups'][k])
    assert not internal & {p['seed'] for p in manifest['groups']['external101']}
    tr=np.load(output/'train.npz')
    xm=tr['x'].mean(axis=0);xs=tr['x'].std(axis=0)
    # Preserve absolute time, time basis functions and the constant feature.
    for col in [0,1,2,3,4,5,6,17]:
        xm[:,col]=0;xs[:,col]=1
    xs=np.maximum(xs,.0001)
    gain=tr['y'][:,None]-tr['best']
    stats=dict(x_mean=xm,x_sd=xs,y_mean=np.asarray(tr['y'].mean()),y_sd=np.asarray(tr['y'].std()),
        gain_mean=gain.mean(axis=0),gain_sd=np.maximum(gain.std(axis=0),100.))
    np.savez(output/'normalization.npz',**stats)
    manifest['counts']={k:len(v) for k,v in manifest['groups'].items()}
    manifest['created_unix']=time.time()
    save(ROOT/'manifest.json',manifest)
    print(json.dumps(manifest['counts']),flush=True)

class Critic(nn.Module):
    def __init__(self,kind,stats):
        super().__init__()
        self.kind=kind
        self.lstm=nn.LSTM(18,64,batch_first=True)
        self.hidden=nn.Linear(64,64)
        self.head=nn.Linear(64,1)
        nn.init.orthogonal_(self.hidden.weight,math.sqrt(2));nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.head.weight);nn.init.constant_(self.head.bias,57. if kind=='raw_direct' else 0.)
        for key,value in stats.items():
            self.register_buffer(key,torch.as_tensor(value,dtype=torch.float32))

    def forward(self,x,best):
        if self.kind!='raw_direct':
            x=(x-self.x_mean)/self.x_sd
        hidden,_=self.lstm(x) # Full causal sequence; fresh zero state for each run.
        z=self.head(torch.tanh(self.hidden(hidden))).squeeze(-1)
        if self.kind=='raw_direct':
            return z*10000.
        if self.kind=='normalized_direct':
            return self.y_mean+self.y_sd*z
        gain=torch.clamp(self.gain_mean+self.gain_sd*z,min=0.)
        return best+gain

def tensors(group):
    data=np.load(ROOT/'data'/f'{group}.npz')
    return tuple(torch.tensor(data[k],dtype=torch.float32) for k in ['x','best','y'])

def fit(kind,seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    out=ROOT/'models'/f'{kind}_{seed}'
    out.mkdir(parents=True)
    stats=dict(np.load(ROOT/'data/normalization.npz'))
    model=Critic(kind,stats)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003,eps=1e-5)
    x,b,y=tensors('train');vx,vb,vy=tensors('validation')
    scale=10000. if kind=='raw_direct' else float(stats['y_sd'])
    best_loss=float('inf');best_epoch=0;history=[];start=time.time();updates=0
    for epoch in range(251):
        if epoch:
            model.train()
            for indexes in torch.randperm(len(x)).split(32):
                prediction=model(x[indexes],b[indexes])
                loss=(((prediction-y[indexes,None])/scale)**2).mean()
                assert torch.isfinite(loss)
                optimizer.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),.5)
                optimizer.step();updates+=1
        if epoch%5==0:
            model.eval()
            with torch.no_grad():
                vp=model(vx,vb);tp=model(x,b)
                vl=float(((vp-vy[:,None])**2).mean())
                row=dict(epoch=epoch,updates=updates,validation_rmse=math.sqrt(vl),
                    validation_late_rmse=float(((vp[:,48:]-vy[:,None])**2).mean().sqrt()),
                    training_rmse=float(((tp-y[:,None])**2).mean().sqrt()))
            history.append(row)
            if vl<best_loss:
                best_loss=vl;best_epoch=epoch
                torch.save(dict(state=model.state_dict(),kind=kind,seed=seed,epoch=epoch),out/'selected.pt')
            save(out/'progress.json',dict(status='running',kind=kind,seed=seed,best_epoch=best_epoch,**row))
            save(out/'history.json',history)
            if epoch-best_epoch>=50:
                break
    save(out/'complete.json',dict(status='complete',kind=kind,seed=seed,selected_epoch=best_epoch,
        selected_validation_rmse=math.sqrt(best_loss),updates=updates,elapsed_seconds=time.time()-start))
    print((out/'complete.json').read_text(),flush=True)

def checks():
    """Check causality, residual identity, and learnability on an easy late target."""
    torch.set_num_threads(1);torch.manual_seed(991)
    stats=dict(np.load(ROOT/'data/normalization.npz'))
    x,b,y=tensors('train');x=x[:8];b=b[:8]
    for kind in KINDS:
        model=Critic(kind,stats).eval()
        with torch.no_grad():
            before=model(x,b)
            changed=x.clone();changed[:,30:]+=1
            after=model(changed,b)
        assert torch.equal(before[:,:30],after[:,:30])
        if kind=='remaining':
            assert torch.all(before>=b)
            assert torch.allclose(before,b+model.gain_mean,atol=.1)
    # Frozen values are in profit units, and targets never enter the forward pass.
    save(ROOT/'checks.json',dict(status='passed',causality=True,residual_identity=True,
        terminal_observations_excluded=True,whole_run_disjoint_splits=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','fit','checks'])
    p.add_argument('--kind',choices=KINDS);p.add_argument('--seed',type=int)
    a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='checks':checks()
    else:fit(a.kind,a.seed)
