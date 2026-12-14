"""Independent certificate checks on saved screen matrices and prior packings."""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
known={r['name']:r for r in json.loads((ROOT/'experiments/minim4_rotations_20_collected_20261129/results.json').read_text())}
count=packing_checks=0;summary={False:{},True:{}}
for path in sorted((HERE/'screen').glob('*/result.json')):
    result=json.loads(path.read_text());folder=path.parent
    A=load_npz(folder/'A.npz');v=np.load(folder/'vectors.npz');b=v['b'];p=v['p']
    for stage in [result['metadata']['baseline'],*result['metadata']['stages']]:
        cert=stage['certificate'];res=[Fraction(float(q)) for q in p];bound=Fraction(0)
        for r,num,den in cert['multipliers']:
            assert 0<=r<stage['rows'];lam=Fraction(num,den);assert lam>=0;bound+=lam
            lo,hi=A.indptr[r:r+2]
            for j,a in zip(A.indices[lo:hi],A.data[lo:hi]):res[int(j)]-=lam*int(a)/int(b[r])
        bound+=sum(max(Fraction(0),q) for q in res)
        assert [bound.numerator,bound.denominator]==cert['exact_bound']==stage['exact_lp_upper']
        count+=1
    prev=min(result['volume_ub'],int(Fraction(*result['metadata']['baseline']['exact_lp_upper'])))
    for stage in result['metadata']['stages']:
        ub=min(result['volume_ub'],int(Fraction(*stage['exact_lp_upper'])))
        assert ub<=prev
        record=summary[result['rotations']].setdefault(stage['family'],dict(improved_cases=0,total_improvement=0,seconds=0.,added_rows=0))
        record['improved_cases']+=int(ub<prev);record['total_improvement']+=prev-ub
        record['seconds']+=stage['seconds'];record['added_rows']+=stage['added_rows'];prev=ub
    if result['rotations'] and result['name'] in known:
        for field in ('initial_packing','packing'):
            cols=[]
            for placement in known[result['name']][field]:
                cols.append(next(j for j,(owner,d) in enumerate(zip(v['owners'],v['dims']))
                                 if owner==placement['item'] and tuple(d)==tuple(placement['dimensions'])))
            for r in range(A.shape[0]):
                lo,hi=A.indptr[r:r+2]
                assert sum(int(a) for j,a in zip(A.indices[lo:hi],A.data[lo:hi]) if j in cols)<=int(b[r])
            assert prev>=known[result['name']]['lower_bound'];packing_checks+=1
files=list((HERE/'screen').glob('*/result.json'))
cube={}
for path in files:
    r=json.loads(path.read_text())
    if '-C-C-' in r['name']:
        values=[s['exact_lp_upper'] for s in r['metadata']['stages']]
        if r['name'] in cube:assert cube[r['name']]==values
        cube[r['name']]=values
out=dict(passed=True,cases=len(files),exact_certificates=count,known_packing_checks=packing_checks,
         cube_controls=len(cube),family_summary=summary)
(HERE/'screen_verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
