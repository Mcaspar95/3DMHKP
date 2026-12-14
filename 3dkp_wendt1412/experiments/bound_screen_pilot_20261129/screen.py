"""Prespecified stratified screen: five shape families, three sizes, both modes."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
from scipy.sparse import save_npz

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import packing_bounds as pb
from packing_bound_stack import build
from packing_bound_candidates import strengthen,FAMILIES,exact_volume_upper


def load(name,rotate):
    path=ROOT/'instances/Pisinger_Egeblad_09'/f'{name}.3kp'
    records=list(csv.reader(path.open()));C=tuple(map(int,records[0][1:4]));items=[]
    for r in records[1:]:
        if r:items.extend([(tuple(map(int,r[2:5])),int(r[5]))]*int(r[6]))
    data=dict(name=name,m=1,vehicles={0:C},items={i:d for i,(d,p) in enumerate(items)},
              revenues={i:p for i,(d,p) in enumerate(items)},allow_rotations=rotate)
    return data,hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');args=ap.parse_args()
    names=[f'ep3-{n}-{s}' for n in (20,40,60) for s in ('C-C-50','D-C-90','F-C-50','L-C-90','U-R-90','U-C-90')]
    if args.quick:names=['ep3-20-F-C-50']
    out=HERE/('quick' if args.quick else 'screen');out.mkdir(parents=True,exist_ok=True)
    write(out/'protocol.json',dict(names=names,rotations=[False,True],families=FAMILIES,
        workers=1,concurrent_instances=1,host=platform.node(),purpose='Cumulative LP screen, not geometric runtime benchmark',
        limits=dict(product_separation_rounds=2,rows_per_round=256,slp_cycles=2,axis_pattern_rounds=16,
                    lifting_old_seeds=2,lifting_fs_seeds=[0,1,2,4],phi_denominators=[2,3,4],composition_outer_k=[1,2,4]),
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ('packing_bounds.py','packing_bound_stack.py','packing_bound_candidates.py')}))
    pb._dependencies()
    for name in names:
        for rotate in (False,True):
            dest=out/(name+('_rot' if rotate else '_fixed'));dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():continue
            started=time.perf_counter();data,checksum=load(name,rotate);payload=pb.prepare_instance(data)
            C=payload['container'];items=payload['items']
            p,A,b,base=build(C,items,rotate,'full')
            _,_,owners,dims,_=pb.box_rows(C,items,rotate)
            initial_rows=A.shape[0];base_seconds=time.perf_counter()-started
            A,b,meta=strengthen(C,items,owners,dims,p,A,b,families=FAMILIES)
            volume,source=exact_volume_upper(C,items)
            result=dict(name=name,rotations=rotate,input_sha256=checksum,volume_ub=volume,
                        volume_source=source,base_build_seconds=base_seconds,initial_rows=initial_rows,
                        variables=len(p),metadata=meta,seconds=time.perf_counter()-started)
            save_npz(dest/'A.npz',A);np.savez_compressed(dest/'vectors.npz',b=b,p=p,owners=owners,dims=dims)
            write(dest/'result.json',result)
            print(name,rotate,'base',min(volume,int(__import__('fractions').Fraction(*meta['baseline']['exact_lp_upper']))),
                  [(s['family'],min(volume,int(__import__('fractions').Fraction(*s['exact_lp_upper']))),round(s['seconds'],2)) for s in meta['stages']],flush=True)
    results=[json.loads(p.read_text()) for p in sorted(out.glob('*/result.json'))]
    write(out/'results.json',results)
    print('COMPLETE',len(results),flush=True)

if __name__=='__main__':main()
