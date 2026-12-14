"""Read-only coverage diagnostics; no production edits or geometric search.

Run from the workspace root with .venv/bin/python. The LP screen is deliberately
small and is not a runtime benchmark or a test of every literature family.
"""
import hashlib
import itertools
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PKG = ROOT / 'experiments/minim4_rotations_20_collected_20261129/src'
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT / 'experiments/rotation_bound_audit_20261129'))
from packing_bounds.models import construct
from packing_bounds.scales import axis, rawmaps
from bounds import load, maps, rows_from_maps, lp_certificate, volume_ip


def phi(C, lengths, t):
    K = math.floor(Fraction(C) / t)
    v = [K - math.floor(Fraction(C-int(s)) / t) if 2*s > C
         else int(s >= t) for s in lengths]
    return np.asarray(v, dtype=np.int64), K


def family_checks():
    integer_checked = 0
    rational_checked = 0
    examples = []
    for C in range(2, 21):
        lengths = np.arange(1, C+1)
        existing = axis(C, lengths, 'rounding', True)
        for k in range(1, (C+1)//2):
            v, b = phi(C, lengths, Fraction(k))
            rounding = next((u,d) for u,d,label in rawmaps(C,lengths,'rounding')
                            if label == ('rounding',k))
            assert all(int(u)*b >= int(w)*rounding[1]
                       for u,w in zip(rounding[0],v))
            integer_checked += 1
        ts = sorted({Fraction(p,q) for q in range(1,7)
                     for p in range(1,(C*q+1)//2)})
        for t in ts:
            v,b = phi(C,lengths,t)
            # Exact unbounded DP checks every integer-length axis pattern.
            dp = [0]*(C+1)
            for c in range(1,C+1):
                dp[c] = max(dp[c-int(s)]+int(v[j]) for j,s in enumerate(lengths) if s<=c)
            assert dp[C] <= b
            rational_checked += 1
            if not any(all(int(a)*b>=int(w)*d for a,w in zip(u,v)) for u,d,_ in existing):
                if len(examples)<5:
                    examples.append(dict(C=C,threshold=str(t),weights=v.tolist(),capacity=b))
    return dict(integer_phi_dominance_checks=integer_checked,
                rational_phi_validity_checks=rational_checked,
                rational_phi_not_single_map_dominated_examples=examples,
                caveat='Sampled thresholds only. Single-map non-dominance is not proof of a stronger combined relaxation.')


def lp_screen():
    results=[]
    for name in ['ep3-20-F-C-50','ep3-40-U-R-90']:
        path=ROOT/'instances/Pisinger_Egeblad_09'/f'{name}.3kp'
        C,items,_,_=load(path)
        for rotate in (False,True):
            started=time.perf_counter()
            payload=dict(container=C,items=items,allow_rotations=rotate,item_ids=list(range(len(items))))
            old=construct(payload,'full')
            rows=[(r.astype(np.int64),int(b)) for r,b in zip(old.A.toarray(),old.b)]
            assert all(np.array_equal(r,orig) for (r,b),orig in zip(rows,old.A.toarray()))
            p=old.profits.astype(np.int64)
            stages=[]
            fallback=volume_ip(C,items)
            for label,lifted in [('existing',None),('existing_plus_FS04',False),('existing_plus_FS04_plus_lifting',True),('plus_cross_family_products','mixed')]:
                if lifted is not None:
                    am,cert=maps(C,items,old.owners,old.orientations,lifted=lifted)
                    if lifted == 'mixed':
                        for k,c in enumerate(C):
                            raw=am[k]+axis(c,old.orientations[:,k],'rounding',True)
                            frontier=[]
                            for w,b,l in raw:
                                if any(np.all(u.astype(object)*b>=w.astype(object)*d) for u,d,_ in frontier):
                                    continue
                                frontier=[(u,d,t) for u,d,t in frontier if not np.all(w.astype(object)*d>=u.astype(object)*b)]
                                frontier.append((w,b,l))
                            am[k]=frontier
                    rows += rows_from_maps(C,items,old.owners,old.orientations,am)
                before=time.perf_counter()
                ub,certificate=lp_certificate(p,rows)
                row=dict(stage=label,rows=len(rows),certified_lp_integer_upper=min(fallback,ub),
                         lp_only_seconds=time.perf_counter()-before,certificate=certificate)
                stages.append(row)
                print(name,rotate,label,row['certified_lp_integer_upper'],flush=True)
            results.append(dict(name=name,rotations=rotate,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                variables=len(p),stages=stages,total_seconds=time.perf_counter()-started))
    return results


if __name__=='__main__':
    output=dict(scope='Small coverage/LP diagnostic only; no CP-SAT geometric runs',
                workers=1,families=family_checks(),lp_screen=lp_screen())
    (HERE/'probe_results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output['families'],indent=2))
