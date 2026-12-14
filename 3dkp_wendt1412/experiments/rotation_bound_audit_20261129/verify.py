"""Recheck exported exact LP certificates and axis inequalities independently."""
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np
from bounds import ROOT, load, group_dp

HERE=Path(__file__).resolve().parent

def main():
    checked_rows=0; checked_certificates=0; checked_axis=0; cases=0; checked_packings=0
    oldroot=ROOT/'experiments/minim4_rotations_20_collected_20261129'
    known={r['name']:r for r in json.loads((oldroot/'results.json').read_text())}
    for file in sorted((HERE/'cases').glob('*/result.json')):
        result=json.loads(file.read_text());name=result['name']
        path=ROOT/'instances/Pisinger_Egeblad_09'/f'{name}.3kp'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==result['input_sha256']
        C,items,owners,dims=load(path)
        expected_published=min(result['ep09_1d'],result['ep09_fixed_bound']) if result['cube_only'] else result['ep09_1d']
        assert result['best_verified_published_rotation_ub']==expected_published
        groups=[np.flatnonzero(owners==i) for i in range(len(items))]
        if name in known:
            assert path.read_bytes()==(oldroot/'inputs'/path.name).read_bytes()
            for key in ('packing','initial_packing'):
                packing=known[name][key];seen=set();value=0
                for placement in packing:
                    i=placement['item'];pos=placement['position'];shape=placement['dimensions']
                    assert i not in seen and tuple(sorted(shape))==tuple(sorted(items[i][0]))
                    assert all(isinstance(x,int) for x in pos+shape)
                    assert all(x>=0 and x+s<=c for x,s,c in zip(pos,shape,C))
                    seen.add(i);value+=items[i][1]
                for a,b in itertools.combinations(packing,2):
                    assert any(a['position'][k]+a['dimensions'][k]<=b['position'][k] or
                               b['position'][k]+b['dimensions'][k]<=a['position'][k] for k in range(3))
                if key=='packing':assert value==known[name]['lower_bound']
                checked_packings+=1
        for label,method in result['methods'].items():
            data=np.load(file.parent/f'{label}.npz')
            A,b,p=data['A'],data['b'],data['profits']
            assert np.array_equal(owners,data['owners']) and np.array_equal(dims,data['dimensions'])
            assert np.all(A>=0) and np.all(b>0)
            residual=[Fraction(int(v)) for v in p];bound=Fraction(0)
            for r,num,den in method['lp_certificate']['multipliers']:
                lam=Fraction(num,den);assert lam>=0
                bound+=lam
                for j,a in enumerate(A[r]):residual[j]-=lam*int(a)/int(b[r])
            bound+=sum(max(Fraction(0),v) for v in residual)
            assert [bound.numerator,bound.denominator]==method['lp_certificate']['exact_bound']
            assert method['lp_upper_bound']==math.floor(bound)
            checked_certificates+=1;checked_rows+=len(b)
            certs=json.loads((file.parent/f'{label}_axis_certificates.json').read_text())
            for cert in certs:
                axis=cert['axis'];weights=np.array(cert['weights'])
                assert group_dp(C[axis],dims[:,axis],weights,groups)[C[axis]]<=cert['capacity']
                checked_axis+=1
            assert method['upper_bound']<=result['ep09_1d']
            if result['known_search_lower'] is not None:
                assert method['upper_bound']>=result['known_search_lower']
        assert result['combined_bound']<=result['best_verified_published_rotation_ub']
        cases+=1
    summary=dict(passed=True,cases=cases,exact_lp_certificates=checked_certificates,
                 model_rows=checked_rows,lifted_axis_certificates=checked_axis,
                 independently_revalidated_packings=checked_packings)
    (HERE/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
