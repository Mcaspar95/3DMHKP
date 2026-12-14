"""Frozen prior-based comparators, evaluated through their ORIGINAL action mapping."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'anchor_ppo5_20261209'
sys.path.insert(0,str(OLD))
import torch
from improved_ppo import ImprovedPPO
from ppo import vector_env,evaluate_batch
from controller_utils import save

if __name__=='__main__':
    torch.set_num_threads(1)
    selections=json.loads((OLD/'suite/selection.json').read_text())
    vec=vector_env(budget=5,interval=.25)
    result={}
    try:
        for name,replica in [('fixed',101),('prior101',101),('prior202',202)]:
            pick=selections[str(replica)]['trained']
            checkpoint=0 if name=='fixed' else pick['checkpoint']
            model=ImprovedPPO.load(OLD/'suite'/f'model{replica}'/f'checkpoint{checkpoint}',device='cpu')
            result[name]=[]
            for block in range(2):
                result[name]+=evaluate_batch(model,vec,HERE/'prior_test'/name,
                    list(range(73001+8*block,73009+8*block)),True if name=='fixed' else pick['deterministic'],990001+block)
            save(HERE/'prior_results.json',result)
    finally:vec.close()
    print(json.dumps(result),flush=True)
