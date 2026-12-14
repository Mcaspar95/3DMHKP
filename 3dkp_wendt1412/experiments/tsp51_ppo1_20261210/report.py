import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from environment import ROOT,save
def main():
    opt=json.loads((ROOT/'optimum.json').read_text())['length'];rng=np.random.default_rng(20261210)
    indices=rng.integers(0,64,(30000,64));report={};fig,ax=plt.subplots(2,2,figsize=(12,8));sfig,sax=plt.subplots(2,2,figsize=(12,8))
    for row,arm in enumerate(['prior','scratch']):
        r=ROOT/arm;training=json.loads((r/'training.json').read_text());validation=json.loads((r/'validation.json').read_text());results=json.loads((r/'test_results.json').read_text())
        baseline=np.asarray(results['geometric']);summary={}
        for name,vals in results.items():
            v=np.asarray(vals);assert len(v)==64;delta=v-baseline;times=[];histories=[]
            for seed in range(74001,74065):
                tr=json.loads((r/'test'/name/f'seed{seed}/trajectory.json').read_text());h=tr['history'];histories.append([s['best'] for s in h])
                result=json.loads((r/'test'/name/f'seed{seed}/result.json').read_text())
                if abs(result['best']-opt)<1e-6:times.append(result['best_time'])
            summary[name]=dict(mean=float(v.mean()),mean_gap_percent=float((v.mean()/opt-1)*100),hits=int((abs(v-opt)<1e-6).sum()),
                worst=float(v.max()),mean_difference_vs_geometric=float(delta.mean()),paired_ci95=np.percentile(delta[indices].mean(axis=1),[2.5,97.5]).tolist(),
                wins=int((delta<-1e-6).sum()),ties=int((abs(delta)<1e-6).sum()),losses=int((delta>1e-6).sum()),
                median_time_to_optimum_on_successes=float(np.median(times)) if times else None)
            if name in ['geometric','constant1','constant2','random','ppo101','ppo202','final101','final202']:
                ax[row,1].plot(np.arange(21)*.05,np.asarray(histories).mean(axis=0)-opt,label=name)
        for seed in [101,202]:
            for det in [True,False]:
                v=[x for x in validation if x['model_seed']==seed and x['deterministic']==det]
                ax[row,0].plot([x['checkpoint']*8 for x in v],[x['mean']-opt for x in v],'.-',label=f'{seed}, '+('det.' if det else 'sampled'))
            for cp in [0,16,32,64,96,128]:
                paths=list((r/'validation'/f'model{seed}_c{cp}_True').glob('seed*/trajectory.json'));assert len(paths)==8
                temperatures=np.asarray([[t['temperature'] for t in json.loads(p.read_text())['transitions']] for p in paths])
                sax[row,0 if seed==101 else 1].plot(np.arange(20)*.05,np.exp(np.log(temperatures).mean(axis=0)),label=f'{cp*8} episodes')
        ax[row,0].set(title=f'{arm}: validation learning curve',xlabel='Training episodes per learner',ylabel='Mean excess tour length')
        ax[row,1].set(title=f'{arm}: 64-seed search progress',xlabel='Elapsed seconds',ylabel='Mean excess tour length')
        ax[row,1].set_yscale('symlog',linthresh=.01)
        for col in [0,1]:
            sax[row,col].set(title=f'{arm}: learner {[101,202][col]}',xlabel='Seconds',ylabel='Temperature');sax[row,col].set_yscale('log')
        report[arm]=dict(methods=summary,selection=json.loads((r/'selection.json').read_text()))
    audits=[json.loads(p.read_text()) for arm in ['prior','scratch'] for p in (ROOT/arm).rglob('audit.json')]
    assert len(audits)==5888 and all(a['status']=='passed' for a in audits)
    for f in [fig,sfig]:
        for a in f.axes:a.grid(alpha=.2);a.legend(fontsize=7)
        f.tight_layout()
    fig.savefig(ROOT/'learning.png',dpi=180);sfig.savefig(ROOT/'temperatures.png',dpi=180)
    save(ROOT/'comparison.json',dict(optimum=opt,arms=report,audits_passed=len(audits),test_seeds=list(range(74001,74065)),
        limitation='Single fixed instance, two training replicates per initialization. One-second terminal quality may saturate; time-to-optimum is diagnostic only and is not the training reward.'))
    save(ROOT/'final_status.json',dict(status='complete',audits=len(audits)))
if __name__=='__main__':main()
