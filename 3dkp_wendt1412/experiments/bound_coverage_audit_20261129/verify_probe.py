"""Rebuild rows, independently check exported rational LP multipliers and packings."""
import json
import math
from fractions import Fraction
from probe import HERE, ROOT, load, construct, maps, axis, rows_from_maps, np

results=json.loads((HERE/'probe_results.json').read_text())
known={r['name']:r for r in json.loads((ROOT/'experiments/minim4_rotations_20_collected_20261129/results.json').read_text())}
certs=packchecks=rowcount=0
max_coefficient=max_activity=0
for case in results['lp_screen']:
    C,items,_,_=load(ROOT/'instances/Pisinger_Egeblad_09'/f"{case['name']}.3kp")
    m=construct(dict(container=C,items=items,allow_rotations=case['rotations'],item_ids=list(range(len(items)))),'full')
    rows=[(list(map(int,r)),int(b)) for r,b in zip(m.A.toarray(),m.b)]
    for number,stage in enumerate(case['stages']):
        if number:
            am,_=maps(C,items,m.owners,m.orientations,lifted=number>=2)
            if number==3:
                for k,c in enumerate(C):
                    candidates=am[k]+axis(c,m.orientations[:,k],'rounding',True)
                    survivors=[]
                    for w,b,label in candidates:
                        if any(all(int(a)*b>=int(v)*d for a,v in zip(u,w)) for u,d,_ in survivors):continue
                        survivors=[(u,d,t) for u,d,t in survivors if not all(int(v)*d>=int(a)*b for a,v in zip(u,w))]
                        survivors.append((w,b,label))
                    am[k]=survivors
            rows += [(list(map(int,w)),int(b)) for w,b in rows_from_maps(C,items,m.owners,m.orientations,am)]
        assert len(rows)==stage['rows']
        residual=[Fraction(int(p)) for p in m.profits]
        value=Fraction(0)
        for row,num,den in stage['certificate']['multipliers']:
            lam=Fraction(num,den);assert lam>=0
            w,b=rows[row];value+=lam
            for j,a in enumerate(w):residual[j]-=lam*a/b
        value+=sum(max(Fraction(0),a) for a in residual)
        assert [value.numerator,value.denominator]==stage['certificate']['exact_bound']
        certs+=1
        for w,b in rows:
            assert b>0 and all(a>=0 for a in w)
            max_coefficient=max(max_coefficient,b,max(w,default=0))
            max_activity=max(max_activity,sum(w));rowcount+=1
        if case['rotations'] and case['name'] in known:
            for field in ['initial_packing','packing']:
                selected=[]
                for p in known[case['name']][field]:
                    selected.append(next(j for j,(i,d) in enumerate(zip(m.owners,m.orientations))
                                         if i==p['item'] and tuple(d)==tuple(p['dimensions'])))
                assert all(sum(w[j] for j in selected)<=b for w,b in rows)
                assert stage['certified_lp_integer_upper']>=known[case['name']]['lower_bound']
                packchecks+=1
assert max_coefficient<2**53 and max_activity<2**60
out=dict(passed=True,exact_lp_certificates=certs,packing_stage_checks=packchecks,
         rows_checked_including_repeated_stages=rowcount,max_integer_coefficient_or_rhs=max_coefficient,
         max_row_activity=max_activity,
         scope='Four case/mode pairs only; packing checks use the stored initial/final rotating 20-F-C-50 packings.')
(HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
