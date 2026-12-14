import json,statistics
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
if __name__=='__main__':
    # Match the evaluation mode too: deterministic learned policies must also
    # beat the untrained deterministic constant-temperature policy.
    import torch
    from improved_ppo import ImprovedPPO
    from ppo import vector_env,evaluate_batch
    torch.set_num_threads(1)
    model=ImprovedPPO.load(R/'suite/model101/checkpoint0',device='cpu')
    vec=vector_env(budget=5,interval=.25)
    constant=[]
    try:
        for block in range(2):
            constant+=evaluate_batch(model,vec,R/'constant_test',list(range(73001+8*block,73009+8*block)),True,990001+block)
    finally:vec.close()
    data=json.loads((R/'suite/test_results.json').read_text())
    data.update(json.loads((R/'prior_results.json').read_text()))
    data['initial_constant']=constant
    rows={}
    for name,p in data.items():
        rows[name]=dict(mean=statistics.mean(p),best=max(p),profits=p,paired={})
        for baseline in ['fixed','prior101','prior202','random','initial_constant']:
            if baseline==name:continue
            delta=np.array(p)-np.array(data[baseline]);rng=np.random.default_rng(20261209)
            ci=np.percentile(rng.choice(delta,(10000,16)).mean(axis=1),[2.5,97.5])
            rows[name]['paired'][baseline]=dict(mean_delta=float(delta.mean()),wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()),ci95=ci.tolist())
    (R/'comparison.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2))
