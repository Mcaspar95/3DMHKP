"""Run the production integer-bound solver where the CCM1 screen changed rows.

Usage: .venv/bin/python benchmark_ccm1_mip.py --screen experiments/ccm1_cardinality_20261129
Unchanged matrices need no repeat solve. This is a relaxation MIP, not 3D search.
"""
import argparse
import hashlib
import json
import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.sparse import diags, load_npz

import packing_bounds as pb
from benchmark_ccm1 import ROOT, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=10.)
    args=parser.parse_args();out=args.screen.resolve()
    if not math.isfinite(args.seconds) or args.seconds<=0:raise ValueError('Positive budget required')
    deps=pb._dependencies();linprog,milp,Bounds,LinearConstraint=deps
    records=[];unchanged=0
    for case_index,path in enumerate(sorted(out.glob('*/result.json'))):
        case=json.loads(path.read_text());dest=path.parent
        variants=case['variants'];ccm=variants['ccm1'];control=variants['control']
        matrices={v:load_npz(dest/f'{v}_A.npz') for v in variants}
        capacities={v:np.load(dest/f'{v}_b.npy') for v in variants}
        prefix=ccm['metadata']['stages'][-2];n=prefix['rows']
        matrices['baseline']=matrices['ccm1'][:n];capacities['baseline']=capacities['ccm1'][:n]
        if all(matrices[v].shape==matrices['baseline'].shape
               and (matrices[v]!=matrices['baseline']).nnz==0
               and np.array_equal(capacities[v],capacities['baseline']) for v in ('ccm1','control')):
            unchanged+=1;continue
        p=np.load(dest/'vectors.npz')['p'];solves={}
        order=('baseline','control','ccm1') if case_index%2==0 else ('ccm1','control','baseline')
        for v in order:
            A=matrices[v];b=capacities[v];As=(diags(1/b)@A).tocsr()
            cert=prefix['exact_lp_upper'] if v=='baseline' else variants[v]['metadata']['exact_lp_upper']
            fallback=min(case['volume_upper'],int(Fraction(*cert)))
            started=time.perf_counter()
            result,solver=pb._extended_integer_solve(p,As,A,b,args.seconds,float(fallback),
                linprog,milp,Bounds,LinearConstraint,fallback_source='certified root and volume cap')
            upper=min(fallback,pb._round_upper(-float(result.mip_dual_bound),[((),float(x)) for x in p]))
            solves[v]=dict(upper=upper,model_value=None if result.fun is None else -float(result.fun),
                status=int(result.status),message=result.message,seconds=time.perf_counter()-started,
                row_generation_rounds=result.row_generation_rounds,active_rows=result.active_rows,solver=solver)
            print(case['name'],case['rotations'],v,solves[v],flush=True)
        record=dict(name=case['name'],rotations=case['rotations'],solves=solves)
        records.append(record);write(dest/'mip.json',record)
    summary=dict(budget_seconds=args.seconds,unchanged_matrix_cases=unchanged,tested_cases=len(records),
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ('packing_bounds.py','benchmark_ccm1_mip.py')},
        scope='Targeted production relaxation-MIP check on every case with any added tail rows; no geometric search.',
        improved_vs_baseline=sum(r['solves']['ccm1']['upper']<r['solves']['baseline']['upper'] for r in records),
        improved_vs_control=sum(r['solves']['ccm1']['upper']<r['solves']['control']['upper'] for r in records),
        all_solved_optimally=all(s['status']==0 for r in records for s in r['solves'].values()),records=records)
    write(out/'mip_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
