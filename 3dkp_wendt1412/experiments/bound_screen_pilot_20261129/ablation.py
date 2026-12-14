"""Deployed-profile check, plus equal-round controls for apparent marginal gains."""
import json
import sys
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from screen import load,write,HERE,ROOT
from packing_bounds import prepare_instance
from packing_bound_candidates import strengthen,DEFAULT_FAMILIES

records=[]
for path in sorted((HERE/'screen').glob('*/result.json')):
    case=json.loads(path.read_text());data,_=load(case['name'],case['rotations']);payload=prepare_instance(data)
    v=np.load(path.parent/'vectors.npz');full=load_npz(path.parent/'A.npz')
    count=case['initial_rows'];A=full[:count];b=v['b'][:count]
    dest=HERE/'profile_check'/path.parent.name;dest.mkdir(parents=True,exist_ok=True)
    for label,families in [('selected',DEFAULT_FAMILIES)]:
        target=dest/f'{label}.json'
        if target.exists():record=json.loads(target.read_text())
        else:
            _,_,meta=strengthen(payload['container'],payload['items'],v['owners'],v['dims'],v['p'],A,b,families=families)
            record=dict(name=case['name'],rotations=case['rotations'],profile=label,metadata=meta,
                        upper=min(case['volume_ub'],int(Fraction(*meta['exact_lp_upper']))))
            write(target,record)
        records.append(record)
    # A control consumes the same two separation rounds, without adding that family.
    selected=record
    for family in ('fs40','lifting','covers','phi_composed'):
        stages=selected['metadata']['stages'];i=next(i for i,s in enumerate(stages) if s['family']==family)
        before=selected['metadata']['baseline'] if i==0 else stages[i-1]
        if int(Fraction(*stages[i]['exact_lp_upper']))>=int(Fraction(*before['exact_lp_upper'])):continue
        target=dest/f'without_{family}.json'
        if target.exists():record=json.loads(target.read_text())
        else:
            _,_,meta=strengthen(payload['container'],payload['items'],v['owners'],v['dims'],v['p'],A,b,
                               families=tuple('continue' if f==family else f for f in DEFAULT_FAMILIES))
            record=dict(name=case['name'],rotations=case['rotations'],profile=f'without_{family}',metadata=meta,
                        upper=min(case['volume_ub'],int(Fraction(*meta['exact_lp_upper']))))
            write(target,record)
        records.append(record)
    print(case['name'],case['rotations'],'selected',selected['upper'],flush=True)
write(HERE/'profile_checks.json',records)
print('COMPLETE',len(records),flush=True)
