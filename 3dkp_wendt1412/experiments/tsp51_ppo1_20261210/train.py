"""One-second terminal-best-tour recurrent PPO, with frozen rollout critic."""
import copy,json,math,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure as logger
from environment import ROOT,CORES,TSPEnv,save
from offline_critic import Critic
from improved_ppo import ImprovedPPO

def batch(vec,folder,seeds,schedule=None):
    for i,seed in enumerate(seeds):vec.env_method('configure',str(folder/f'seed{seed}'),seed,schedule,indices=i)

def evaluate(vec,folder,seeds,model=None,deterministic=True,schedule=None,noise=0.):
    torch.manual_seed(990001);rng=np.random.default_rng(990001)
    batch(vec,folder,seeds,schedule);obs=vec.reset();state=None;starts=np.ones(8,bool)
    for _ in range(20):
        if model is not None:action,state=model.predict(obs,state=state,episode_start=starts,deterministic=deterministic)
        else:action=rng.normal(0,noise,(8,1)).astype(np.float32)
        obs,_,done,info=vec.step(action);starts=done
    assert done.all();return [i['length'] for i in info]

def calibrate(vec,arm):
    out=ROOT/arm;rows=[];best=[];targets=[]
    for block in range(16):
        seeds=list(range(19000000+8*block,19000008+8*block));folder=out/'calibration'/f'batch{block}'
        evaluate(vec,folder,seeds,noise=0. if block%2==0 else (.35 if arm=='prior' else 1.8))
        for seed in seeds:
            tr=json.loads((folder/f'seed{seed}'/'trajectory.json').read_text())
            x=tr['observations'][:-1];rows.append(x);best.append([p[8]*1000 for p in x]);targets.append(-tr['history'][-1]['best'])
        print(json.dumps(dict(arm=arm,phase='calibration',episodes=(block+1)*8)),flush=True)
    x=np.array(rows,np.float32);b=np.array(best,np.float32);y=np.array(targets,np.float32)
    ids=np.arange(128);fit=ids[ids%8<6];val=ids[ids%8>=6]
    xm=x[fit].mean(axis=0);xs=x[fit].std(axis=0)
    for col in [0,1,2,3,4,5,6,17]:xm[:,col]=0;xs[:,col]=1
    stats=dict(x_mean=xm,x_sd=np.maximum(xs,.0001),y_mean=np.asarray(y[fit].mean()),y_sd=np.asarray(max(.1,y[fit].std())))
    assets=out/'assets';assets.mkdir(parents=True);np.savez(assets/'normalization.npz',**stats)
    np.savez_compressed(out/'calibration/dataset.npz',x=x,best=b,y=y,fit=fit,validation=val)
    torch.manual_seed(703);model=Critic('normalized_direct',stats);optim=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5)
    x=torch.tensor(x);b=torch.tensor(b);y=torch.tensor(y);best_loss=float('inf');history=[]
    for epoch in range(201):
        if epoch:
            for ids in torch.tensor(fit)[torch.randperm(len(fit))].split(32):
                loss=(((model(x[ids],b[ids])-y[ids,None])/model.y_sd)**2).mean()
                optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optim.step()
        if epoch%5==0:
            with torch.no_grad():error=float(((model(x[val],b[val])-y[val,None])**2).mean())
            history.append(dict(epoch=epoch,validation_rmse=error**.5))
            if error<best_loss:
                best_loss=error;torch.save(dict(state=copy.deepcopy(model.state_dict()),epoch=epoch),assets/'selected.pt')
    save(out/'calibration/fit.json',dict(history=history,validation_rmse=best_loss**.5))

def model_new(vec,seed,arm):
    model=ImprovedPPO('MlpLstmPolicy',vec,seed=seed,device='cpu',learning_rate=3e-4,n_steps=20,batch_size=160,n_epochs=4,
      gamma=1.,gae_lambda=1.,clip_range=.1,target_kl=.015,ent_coef=.001,vf_coef=0.,max_grad_norm=.5,verbose=0,
      policy_kwargs=dict(lstm_hidden_size=64,n_lstm_layers=1,shared_lstm=False,enable_critic_lstm=True,
        net_arch=dict(pi=[64],vf=[64]),log_std_init=math.log(.35 if arm=='prior' else 1.8)))
    with torch.no_grad():
        model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_()
        model.policy.value_net.weight.zero_();model.policy.value_net.bias.fill_(-5.)
    return model

def main(arm):
    os.environ['TSP_ARM']=arm;torch.set_num_threads(1)
    prior=tuple(json.loads((ROOT/'prior.json').read_text())['schedule'])
    out=ROOT/arm;out.mkdir(exist_ok=True)
    vec=SubprocVecEnv([lambda c=c:TSPEnv(c,arm=arm,prior=prior) for c in CORES],start_method='spawn')
    validation=[];training=[];validation_seeds=list(range(82001,82009));checkpoints=[0,16,32,64,96,128]
    opt=json.loads((ROOT/'optimum.json').read_text())['length']
    def update(**kw):
        record=dict(arm=arm,updated_unix=time.time(),**kw);save(ROOT/'status.json',record);print(json.dumps(record),flush=True)
    def validate(model,seed,cp):
        for det in [True,False]:
            update(phase='validation',model_seed=seed,episodes=cp*8,deterministic=det)
            vals=evaluate(vec,out/'validation'/f'model{seed}_c{cp}_{det}',validation_seeds,model,det)
            validation.append(dict(model_seed=seed,checkpoint=cp,deterministic=det,lengths=vals,mean=float(np.mean(vals)),hits=sum(abs(x-opt)<1e-6 for x in vals)))
            save(out/'validation.json',validation)
    try:
        update(phase='calibration');calibrate(vec,arm)
        models={seed:model_new(vec,seed,arm) for seed in [101,202]}
        for seed,model in models.items():
            model.set_logger(logger(str(out/f'model{seed}/logs'),['csv','json']));model.save(out/f'model{seed}/checkpoint0');validate(model,seed,0)
        for block in range(1,129):
            for seed in [101,202][::1 if block%2 else -1]:
                model=models[seed];seeds=[17000000+seed*10000+block*8+i for i in range(8)]
                torch.manual_seed(seed*100000+block);np.random.seed(seed*100000+block)
                folder=out/f'model{seed}'/f'train{block:03d}';batch(vec,folder,seeds);model.set_env(vec,force_reset=True)
                update(phase='training',model_seed=seed,episodes=(block-1)*8)
                model.learn(160,reset_num_timesteps=False)
                vals=[json.loads((folder/f'seed{s}/result.json').read_text())['best'] for s in seeds]
                # Explained variance is undefined when every run has the same
                # terminal return (notably when all runs reach the optimum).
                metrics={k:(float(v) if np.isfinite(v) else None) for k,v in model.logger.name_to_value.items() if np.isscalar(v) and not isinstance(v,str)}
                model.logger.dump(model.num_timesteps)
                training.append(dict(model_seed=seed,episodes=block*8,lengths=vals,mean=float(np.mean(vals)),hits=sum(abs(x-opt)<1e-6 for x in vals),policy_std=float(model.policy.log_std.exp().item()),metrics=metrics))
                save(out/'training.json',training);model.save(out/f'model{seed}/latest')
                if block in checkpoints:
                    model.save(out/f'model{seed}/checkpoint{block}');validate(model,seed,block)
        selections={};test_models={};modes={}
        for seed in [101,202]:
            candidates=[v for v in validation if v['model_seed']==seed]
            selected=min([v for v in candidates if v['checkpoint']>0],key=lambda v:v['mean'])
            final=min([v for v in candidates if v['checkpoint']==128],key=lambda v:v['mean'])
            selections[str(seed)]=dict(selected=selected,final=final,including_initial=min(candidates,key=lambda v:v['mean']))
            for name,pick in [(f'ppo{seed}',selected),(f'final{seed}',final)]:
                test_models[name]=ImprovedPPO.load(out/f'model{seed}'/f"checkpoint{pick['checkpoint']}",device='cpu');modes[name]=pick['deterministic']
        save(out/'selection.json',selections)
        results={name:[] for name in ['geometric','constant1','constant2','random','greedy',*test_models]}
        for block in range(8):
            seeds=list(range(74001+8*block,74009+8*block));order=list(results);random.Random(2718+block).shuffle(order)
            for name in order:
                update(phase='comparison',method=name,block=block)
                schedule={'geometric':prior,'constant1':(1.,1.),'constant2':(2.,2.),'greedy':(0.,0.)}.get(name)
                if name=='random':
                    # Override the arm so both random controls are absolute log temperatures centered at T=1.
                    vec.set_attr('arm','scratch')
                vals=evaluate(vec,out/'test'/name,seeds,test_models.get(name),modes.get(name,True),schedule,noise=1.8 if name=='random' else 0.)
                vec.set_attr('arm',arm);results[name].extend(vals);save(out/'test_results.json',results)
        update(phase='arm_complete')
    finally:vec.close()
if __name__=='__main__':main(sys.argv[1])
