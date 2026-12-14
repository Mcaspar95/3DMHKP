"""Evaluate frozen, validation-selected predictors; test data cannot influence fitting."""
import json, math, sys
from pathlib import Path
import numpy as np
import torch
from experiment import ROOT,SOURCE,KINDS,SEEDS,Critic,save

def load(group):
    return dict(np.load(ROOT/'data'/f'{group}.npz'))

def metrics(pred,data):
    y=data['y'][:,None].astype(float);err=pred-y
    result=dict(rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),
        early_rmse=float(np.sqrt(np.mean(err[:,:30]**2))),
        late_rmse=float(np.sqrt(np.mean(err[:,48:]**2))),
        at295_rmse=float(np.sqrt(np.mean(err[:,-1]**2))),
        at295_prediction_sd=float(pred[:,-1].std()),at295_target_sd=float(y.std()),
        rmse_by_time=np.sqrt(np.mean(err**2,axis=0)).tolist(),
        explained_variance_by_time=(1-np.var(err,axis=0)/np.var(y)).tolist(),
        bias_by_time=err.mean(axis=0).tolist())
    return result

def predict(model,data):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(data['x']),torch.tensor(data['best'])).numpy().astype(float)

def frozen_ppo(replica,data):
    from sb3_contrib import RecurrentPPO
    model=RecurrentPPO.load(SOURCE/'suite'/f'model{replica}'/'checkpoint32',device='cpu')
    policy=model.policy
    policy.set_training_mode(False)
    x=torch.tensor(data['x']).transpose(0,1)
    with torch.no_grad():
        h,_=policy.lstm_critic(x)
        v=policy.value_net(policy.mlp_extractor.forward_critic(h))
    return v.squeeze(-1).transpose(0,1).numpy().astype(float)*10000

def paired_ci(a,b,data,start=0):
    # Resample whole solver seeds, keeping both policies paired in external_PPO.
    unique=np.unique(data['ids'])
    se_a=np.mean((a[:,start:]-data['y'][:,None])**2,axis=1)
    se_b=np.mean((b[:,start:]-data['y'][:,None])**2,axis=1)
    aa=np.array([se_a[data['ids']==s].mean() for s in unique])
    bb=np.array([se_b[data['ids']==s].mean() for s in unique])
    indexes=np.random.default_rng(20261208).integers(0,len(unique),(10000,len(unique)))
    delta=np.sqrt(aa[indexes].mean(axis=1))-np.sqrt(bb[indexes].mean(axis=1))
    return dict(rmse_difference=float(np.sqrt(se_a.mean())-np.sqrt(se_b.mean())),
        bootstrap_95ci=np.percentile(delta,[2.5,97.5]).tolist(),clusters=len(unique))

def main():
    torch.set_num_threads(1)
    stats=dict(np.load(ROOT/'data/normalization.npz'))
    tr=load('train');val=load('validation')
    selected={};models={};all_models={}
    for kind in KINDS:
        records=[]
        for seed in SEEDS:
            folder=ROOT/'models'/f'{kind}_{seed}'
            record=json.loads((folder/'complete.json').read_text())
            assert record['status']=='complete'
            checkpoint=torch.load(folder/'selected.pt',weights_only=True)
            model=Critic(kind,stats);model.load_state_dict(checkpoint['state']);model.eval()
            measured=metrics(predict(model,val),val)['rmse']
            assert abs(measured-record['selected_validation_rmse'])<.1
            all_models[f'{kind}_{seed}']=model
            records.append(record)
        chosen=min(records,key=lambda r:r['selected_validation_rmse'])
        selected[kind]=dict(chosen=chosen,all_seeds=records)
        models[kind]=all_models[f"{kind}_{chosen['seed']}"]
    # Per-decision ridge is a small nonrecurrent baseline. Tune only on validation.
    tx=(tr['x']-stats['x_mean'])/stats['x_sd']
    vx=(val['x']-stats['x_mean'])/stats['x_sd']
    tx=np.concatenate([np.ones((*tx.shape[:2],1)),tx],axis=2).astype(float)
    vx=np.concatenate([np.ones((*vx.shape[:2],1)),vx],axis=2).astype(float)
    target=(tr['y']-stats['y_mean'])/stats['y_sd']
    ridge=[]
    for regularization in [.001,.1,1.,10.,100.,1000.]:
        penalty=np.eye(19)*regularization;penalty[0,0]=0
        weights=np.stack([np.linalg.solve(tx[:,t].T@tx[:,t]+penalty,tx[:,t].T@target) for t in range(60)])
        pred=stats['y_mean']+stats['y_sd']*np.einsum('ntf,tf->nt',vx,weights)
        pred=np.maximum(pred,val['best'])
        ridge.append((metrics(pred,val)['rmse'],regularization,weights))
    ridge_best=min(ridge,key=lambda r:r[0])
    selected['ridge']=dict(regularization=ridge_best[1],validation_rmse=ridge_best[0])
    # Freeze all choices before opening any held-out features or targets.
    save(ROOT/'selection.json',selected)
    np.save(ROOT/'ridge_weights.npy',ridge_best[2])
    data={name:load(name) for name in ['test','external101','external202','external_reference']}
    data['external_PPO']={k:np.concatenate([data['external101'][k],data['external202'][k]]) for k in data['test']}
    results={};predictions={};seed_results={}
    for group,d in data.items():
        x=(d['x']-stats['x_mean'])/stats['x_sd']
        x=np.concatenate([np.ones((*x.shape[:2],1)),x],axis=2)
        preds=dict(constant=np.full(d['best'].shape,float(stats['y_mean'])),best_so_far=d['best'].astype(float),
            best_plus_time_mean=d['best']+stats['gain_mean'],
            ridge_bounded=np.maximum(d['best'],stats['y_mean']+stats['y_sd']*np.einsum('ntf,tf->nt',x,ridge_best[2])))
        for kind,model in models.items():
            preds[kind]=predict(model,d)
        preds['normalized_direct_bounded']=np.maximum(preds['normalized_direct'],d['best'])
        if group in ['external101','external202']:
            preds['original_PPO']=frozen_ppo(int(group[-3:]),d)
        elif group=='external_PPO':
            preds['original_PPO']=np.concatenate([predictions['external101']['original_PPO'],predictions['external202']['original_PPO']])
        results[group]={name:metrics(p,d) for name,p in preds.items()}
        results[group]['comparisons']={}
        for method in ['raw_direct','normalized_direct','normalized_direct_bounded','remaining','ridge_bounded']:
            results[group]['comparisons'][method]={}
            for baseline in ['constant','best_so_far','raw_direct']:
                results[group]['comparisons'][method][baseline]={
                    'all':paired_ci(preds[method],preds[baseline],d),
                    'late':paired_ci(preds[method],preds[baseline],d,48),
                    'at295':paired_ci(preds[method],preds[baseline],d,59)}
        seed_results[group]={name:metrics(predict(m,d),d) for name,m in all_models.items()}
        predictions[group]=preds
        np.savez_compressed(ROOT/f'predictions_{group}.npz',**preds,targets=d['y'],ids=d['ids'])
    save(ROOT/'results.json',dict(selected=selected,groups=results,all_initializations=seed_results))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    labels=dict(constant='Training mean',best_so_far='Current best',raw_direct='Raw direct, offline',
        normalized_direct='Normalized direct',normalized_direct_bounded='Normalized direct, bounded',
        remaining='Best + learned remaining',ridge_bounded='Per-time ridge, bounded',original_PPO='Original PPO critic')
    for ax,group,title in zip(axes,['test','external_PPO'],['64 held-out training-mixture runs','32 previous final-policy test runs']):
        for name in ['constant','original_PPO','raw_direct','normalized_direct','remaining','ridge_bounded']:
            if name in results[group]:
                ax.plot(np.arange(60)*5,results[group][name]['rmse_by_time'],label=labels[name])
        ax.set(xlabel='Observation time (seconds)',ylabel='Final-profit prediction RMSE',title=title)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'prediction_accuracy.png',dpi=180);plt.close(fig)
    compact={group:{name:{k:r[k] for k in ['rmse','late_rmse','at295_rmse']} for name,r in rows.items() if name!='comparisons'} for group,rows in results.items()}
    save(ROOT/'summary.json',compact)
    print(json.dumps({g:compact[g] for g in ['test','external_PPO']},indent=2),flush=True)

if __name__=='__main__':main()
