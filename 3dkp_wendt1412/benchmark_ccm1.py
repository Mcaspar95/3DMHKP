"""Paired CCM1 root-bound benchmark with an equal-separation-round control.

Run with .venv/bin/python benchmark_ccm1.py --output experiments/ccm1_cardinality_20261129
Use --full-suite for all 60 journal instances in both orientation modes.
One enhanced checkpoint is built, then the two tails branch from that state.
Stages use the same production primitives and limits as strengthen().
This measures certified root bounds and construction cost, not packing speed.
"""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.sparse import save_npz

import packing_bounds as pb
from packing_bound_stack import build
from packing_bound_candidates import (VERSION, DEFAULT_FAMILIES, exact_volume_upper, ccm1_scales,
    group_dp, initial_pools, certified_lp, expand_pools, separate_products, append_rows)

ROOT = Path(__file__).resolve().parent
SOURCES = ('packing_bounds.py', 'packing_bound_stack.py', 'packing_bound_candidates.py', 'benchmark_ccm1.py')


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def load(name, rotate):
    path = ROOT/'instances/Pisinger_Egeblad_09'/f'{name}.3kp'
    with path.open() as f:
        rows = list(csv.reader(f))
    C = tuple(map(int, rows[0][1:4]))
    items = [(tuple(map(int, r[2:5])), int(r[5])) for r in rows[1:] if r for _ in range(int(r[6]))]
    data = dict(name=name, m=1, vehicles={0:C}, items={i:d for i,(d,p) in enumerate(items)},
                revenues={i:p for i,(d,p) in enumerate(items)}, allow_rotations=rotate)
    return pb.prepare_instance(data), hashlib.sha256(path.read_bytes()).hexdigest()


def verify_certificate(A, b, p, cert):
    # Reconstruct the bound independently from the saved integer matrix.
    residual = [Fraction(float(v)) for v in p]
    total = Fraction(0)
    for row, num, den in cert['multipliers']:
        lam = Fraction(num, den)
        assert lam >= 0 and 0 <= row < A.shape[0]
        total += lam
        lo, hi = A.indptr[row:row+2]
        assert float(b[row]).is_integer()
        for j, a in zip(A.indices[lo:hi], A.data[lo:hi]):
            assert float(a).is_integer()
            residual[int(j)] -= lam * int(a)/int(b[row])
    total += sum(max(Fraction(0), v) for v in residual)
    assert [total.numerator,total.denominator] == cert['exact_bound']
    return total


def run_families(C, items, owners, dims, p, A, b, families, state=None):
    """Replay production stages, exposing a checkpoint for paired branching.

    No fresh LP is solved on resume: both tails see the identical primal point,
    exact certificate, matrix and axis pools, even after a prefix LP timeout.
    Helpers return new pools/matrices; the input state is never mutated.
    """
    started=time.perf_counter()
    if state is None:
        pools=initial_pools(C,dims)
        upper,y,cert=certified_lp(p,A,b,seconds=5.)
    else:
        pools,y,upper,cert=state
    baseline=dict(exact_lp_upper=[upper.numerator,upper.denominator],certificate=cert,rows=A.shape[0])
    stages=[]
    for family in families:
        before=time.perf_counter();oldrows=A.shape[0]
        pools=expand_pools(C,items,owners,dims,pools,family,y)
        for _ in range(2):
            rows=separate_products(pools,y)
            if not rows:break
            A,b=append_rows(A,b,rows)
            bound,y,newcert=certified_lp(p,A,b,seconds=5.)
            if bound<upper:upper,cert=bound,newcert
        stages.append(dict(family=family,added_rows=A.shape[0]-oldrows,axis_maps=list(map(len,pools)),
            exact_lp_upper=[upper.numerator,upper.denominator],certificate=cert,rows=A.shape[0],
            seconds=time.perf_counter()-before))
    meta=dict(version=VERSION,families=list(families),stages=stages,seconds=time.perf_counter()-started,
        baseline=baseline,root_lp_certificate=cert,exact_lp_upper=[upper.numerator,upper.denominator])
    return A,b,meta,(pools,y,upper,cert)


def summarize(out):
    results = [json.loads(p.read_text()) for p in sorted(out.glob('*/result.json'))]
    rows = []
    for case in results:
        ccm = case['variants']['ccm1']; control = case['variants']['control']
        base = ccm['baseline_upper']
        rows.append(dict(name=case['name'], rotations=case['rotations'], baseline_upper=base,
            control_upper=control['upper'], ccm1_upper=ccm['upper'],
            gain_vs_baseline=base-ccm['upper'], gain_vs_control=control['upper']-ccm['upper'],
            baseline_seconds=ccm['baseline_seconds'], control_tail_seconds=control['tail_seconds'],
            ccm1_tail_seconds=ccm['tail_seconds'], control_rows=control['added_rows'], ccm1_rows=ccm['added_rows']))
    if rows:
        with (out/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    def aggregate(group):
        return dict(cases=len(group), improved_vs_baseline=sum(r['gain_vs_baseline']>0 for r in group),
            improved_vs_control=sum(r['gain_vs_control']>0 for r in group),
            worse_vs_control=sum(r['gain_vs_control']<0 for r in group),
            total_gain_vs_baseline=sum(r['gain_vs_baseline'] for r in group),
            total_gain_vs_control=sum(r['gain_vs_control'] for r in group),
            baseline_seconds=sum(r['baseline_seconds'] for r in group),
            control_tail_seconds=sum(r['control_tail_seconds'] for r in group),
            ccm1_tail_seconds=sum(r['ccm1_tail_seconds'] for r in group),
            ccm1_added_rows=sum(r['ccm1_rows'] for r in group))
    summary = dict(overall=aggregate(rows), fixed=aggregate([r for r in rows if not r['rotations']]),
        rotations=aggregate([r for r in rows if r['rotations']]),
        changed_cases=[r for r in rows if r['gain_vs_baseline'] or r['gain_vs_control']],
        validity=dict(exact_axis_checks=sum(c['axis_checks'] for c in results),
            certificates=sum(c['certificate_checks'] for c in results),
            known_packing_checks=sum(c['known_packing_checks'] for c in results)),
        scope='Certified root LP caps intersected with exact volume DP; no geometric runtime claim.')
    write(out/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--full-suite',action='store_true')
    parser.add_argument('--names',nargs='+')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.names:
        names=args.names
    elif args.full_suite:
        names=sorted(p.stem for p in (ROOT/'instances/Pisinger_Egeblad_09').glob('ep3-*.3kp'))
    else:
        names=[f'ep3-{n}-{s}' for n in (20,40,60) for s in ('C-C-50','D-C-90','F-C-50','L-C-90','U-R-90','U-C-90')]
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
    protocol=dict(names=names,rotations=[False,True],families=list(DEFAULT_FAMILIES),
        variant_tails={'ccm1':['ccm1'],'control':['continue']},source_hashes=hashes,
        python=sys.version,platform=platform.platform(),workers=1,concurrent_instances=1,
        separation_rounds_per_family=2,max_rows_per_round=256,lp_seconds_per_call=5,
        comparison='Build one enhanced checkpoint; branch CCM1/control from identical matrix, pools, primal point and certificate.',
        upstream_commit='9ae71316e8856c0a312f06b61b536e44f37d0d5d')
    if (out/'protocol.json').exists():
        old=json.loads((out/'protocol.json').read_text())
        if old['source_hashes']!=hashes or old['names']!=names:
            raise ValueError('Output belongs to another source version or case selection')
    else:
        write(out/'protocol.json',protocol)
        (out/'src').mkdir(exist_ok=True)
        for p in SOURCES:shutil.copy2(ROOT/p,out/'src'/p)
    known_path=ROOT/'experiments/minim4_rotations_20_collected_20261129/results.json'
    known={r['name']:r for r in json.loads(known_path.read_text())} if known_path.exists() else {}
    pb._dependencies()
    for index,(name,rotate) in enumerate((name,rotate) for name in names for rotate in (False,True)):
        dest=out/(name+('_rot' if rotate else '_fixed'));dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():continue
        started=time.perf_counter();payload,checksum=load(name,rotate)
        C=payload['container'];items=payload['items']
        p,A,b,meta=build(C,items,rotate,'full')
        _,_,owners,dims,_=pb.box_rows(C,items,rotate)
        base_seconds=time.perf_counter()-started
        volume,volume_source=exact_volume_upper(C,items)
        groups=[np.flatnonzero(owners==i) for i in range(len(items))]
        axis_checks=0
        for k,c in enumerate(C):
            for w,cap,label in ccm1_scales(c,dims[:,k],groups):
                assert int(group_dp(c,dims[:,k],w,groups)[c])<=cap,(name,rotate,k,label)
                axis_checks+=1
        print(name,rotate,'shared enhanced prefix',flush=True)
        A,b,prefix_meta,state=run_families(C,items,owners,dims,p,A,b,DEFAULT_FAMILIES)
        np.savez_compressed(dest/'vectors.npz',p=p,owners=owners,dims=dims,y=state[1])
        write(dest/'prefix_pools.json',[[dict(weights=w.tolist(),capacity=int(cap),label=label)
            for w,cap,label in pool] for pool in state[0]])
        variants={};certificate_checks=known_checks=0
        # Alternate order to reduce systematic timing bias, one process/thread.
        order=('ccm1','control') if index%2==0 else ('control','ccm1')
        for variant in order:
            tail='ccm1' if variant=='ccm1' else 'continue'
            print(name,rotate,variant,'start',flush=True)
            matrix,rhs,tail_meta,_=run_families(C,items,owners,dims,p,A,b,(tail,),state=state)
            extra=dict(tail_meta,baseline=prefix_meta['baseline'],
                stages=prefix_meta['stages']+tail_meta['stages'],families=list(DEFAULT_FAMILIES)+[tail],
                seconds=prefix_meta['seconds']+tail_meta['seconds'])
            prefix=extra['stages'][-2];last=extra['stages'][-1]
            for stage in [extra['baseline'],*extra['stages']]:
                assert verify_certificate(matrix[:stage['rows']],rhs[:stage['rows']],p,stage['certificate'])==Fraction(*stage['exact_lp_upper'])
                certificate_checks+=1
            if rotate and name in known:
                from packing_geometry import validate_packing
                for field in ('initial_packing','packing'):
                    packing=known[name][field];value=validate_packing(payload,packing)
                    cols=[next(j for j,(i,d) in enumerate(zip(owners,dims)) if i==q['item'] and tuple(d)==tuple(q['dimensions'])) for q in packing]
                    selected=set(cols)
                    for row in range(matrix.shape[0]):
                        lo,hi=matrix.indptr[row:row+2]
                        assert sum(int(a) for j,a in zip(matrix.indices[lo:hi],matrix.data[lo:hi]) if j in selected)<=int(rhs[row])
                    assert value<=min(volume,int(Fraction(*extra['exact_lp_upper'])))
                    known_checks+=1
            save_npz(dest/f'{variant}_A.npz',matrix)
            np.save(dest/f'{variant}_b.npy',rhs)
            variants[variant]=dict(upper=min(volume,int(Fraction(*extra['exact_lp_upper']))),
                baseline_upper=min(volume,int(Fraction(*prefix['exact_lp_upper']))),
                baseline_seconds=extra['seconds']-last['seconds'],tail_seconds=last['seconds'],
                added_rows=last['added_rows'],metadata=extra)
            print(name,rotate,variant,'UB',variants[variant]['upper'],'tail',round(last['seconds'],3),'rows',last['added_rows'],flush=True)
        # Both prefixes must really be identical, including solver statuses.
        for left,right in zip(variants['ccm1']['metadata']['stages'][:-1],variants['control']['metadata']['stages'][:-1]):
            for key in ('exact_lp_upper','rows','axis_maps','certificate'):
                assert left[key]==right[key],(name,rotate,key,'prefix mismatch')
        record=dict(name=name,rotations=rotate,input_sha256=checksum,volume_upper=volume,
            volume_source=volume_source,base_build_seconds=base_seconds,variants=variants,
            axis_checks=axis_checks,certificate_checks=certificate_checks,known_packing_checks=known_checks,
            seconds=time.perf_counter()-started)
        write(dest/'result.json',record);summarize(out)
    print(json.dumps(summarize(out),indent=2),flush=True)


if __name__=='__main__':main()
