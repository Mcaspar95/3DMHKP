import json,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def save(name,data):(ROOT/name).write_text(json.dumps(data,indent=2))
if __name__=='__main__':
    arms={arm:json.loads((ROOT/arm/'suite/test_results.json').read_text()) for arm in ['prior','scratch']}
    data={f'{arm}_{name}':profits for arm,methods in arms.items() for name,profits in methods.items()}
    assert all(len(p)==64 for p in data.values())
    rows=[];rng=np.random.default_rng(20261212);indices=rng.integers(0,64,(50000,64))
    for name,p in data.items():
        row=dict(method=name,mean=statistics.mean(p),median=statistics.median(p),best=max(p),paired={})
        for baseline in ['prior_reference','prior_noisy_prior','scratch_constant','scratch_random','prior_ppo101','prior_ppo202']:
            if baseline==name:continue
            delta=np.array(p)-np.array(data[baseline]);draws=delta[indices].mean(axis=1)
            row['paired'][baseline]=dict(mean_difference=float(delta.mean()),wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()),
                ci95=np.percentile(draws,[2.5,97.5]).tolist())
        rows.append(row)
    rows.sort(key=lambda r:r['mean'],reverse=True)
    audits=[json.loads(p.read_text()) for arm in ['prior','scratch'] for p in (ROOT/arm).rglob('audit.json')]
    assert len(audits)==4736 and all(a['status']=='passed' for a in audits)
    save('comparison.json',dict(ranking=rows,selections={a:json.loads((ROOT/a/'suite/selection.json').read_text()) for a in arms},
        seeds=list(range(74001,74065)),audits=len(audits),all_passed=True,
        limitation='Resumed after128episodes to1024. Prior chosen on these64seeds earlier; comparison is exploratory. Initialization std differs (.35 prior,1.8 scratch).'))
    save('final_status.json',dict(status='complete',runs=4736))
