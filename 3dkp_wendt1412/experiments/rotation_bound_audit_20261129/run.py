"""Reproducible local, sequential 1-worker bound benchmark (no packing search)."""
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import ortools
import highspy
from bounds import ROOT, load, volume_ip, maps, rows_from_maps, solve

HERE=Path(__file__).resolve().parent
PAPER=json.loads((ROOT/'experiments/minim4_rotations_20_collected_20261129/paper_table8.json').read_text())
KNOWN={r['name']:r for r in json.loads((ROOT/'experiments/minim4_rotations_20_collected_20261129/results.json').read_text())}

def write(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)

def one(path,seconds):
    started=time.perf_counter();C,items,owners,dims=load(path)
    name=path.stem; paper=PAPER[name]
    vol=volume_ip(C,items)
    assert vol==paper['volume_ip'],(name,vol,paper)
    cubes=all(len(set(d))==1 for d,p in items)
    published=min(paper['bound'],vol) if cubes else vol
    result=dict(name=name,n=len(items),container=C,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ep09_1d=vol,ep09_fixed_bound=paper['bound'],cube_only=cubes,
        best_verified_published_rotation_ub=published,
        published_source='EP09 Table 8 min(1D, Bound), all items cubes' if cubes else 'EP09 Table 8 1D',
        newer_published_value=None,known_search_lower=KNOWN.get(name,{}).get('lower_bound'),
        known_search_upper=KNOWN.get(name,{}).get('upper_bound'),methods={})
    case=HERE/'cases'/name;case.mkdir(parents=True,exist_ok=True)
    for label,lifted in [('fs04_rotations',False),('bkrs13_group_lifting',True)]:
        before=time.perf_counter();axis_maps,certs=maps(C,items,owners,dims,lifted=lifted)
        rows=rows_from_maps(C,items,owners,dims,axis_maps)
        built=time.perf_counter()-before
        # Check every new row against previously validated actual 20-box packings.
        if name in KNOWN:
            for key in ('packing','initial_packing'):
                y=np.zeros(len(owners),dtype=np.int64)
                for placement in KNOWN[name][key]:
                    i=placement['item'];d=tuple(placement['dimensions'])
                    js=[j for j in range(len(owners)) if owners[j]==i and tuple(dims[j])==d]
                    assert len(js)==1
                    y[js[0]]=1
                assert all(int(w@y)<=b for w,b in rows),(name,key,label)
        # No incumbent or search upper bound supplied; tests start independently.
        outcome=solve(items,owners,rows,vol,seconds)
        outcome.update(build_seconds=built,axis_map_counts=list(map(len,axis_maps)))
        if name in KNOWN:
            assert outcome['upper_bound']>=KNOWN[name]['lower_bound'],(name,label,outcome)
        result['methods'][label]=outcome
        np.savez_compressed(case/f'{label}.npz',A=np.array([w for w,b in rows],dtype=np.int64),
                            b=np.array([b for w,b in rows],dtype=np.int64),owners=owners,dimensions=dims,
                            profits=np.array([items[i][1] for i in owners]))
        write(case/f'{label}_axis_certificates.json',certs)
        print(name,label,'UB',outcome['upper_bound'],'LP',outcome['lp_upper_bound'],
              outcome['status'],'build',round(built,2),'solve',round(outcome['seconds'],2),flush=True)
    result['new_bound']=min(r['upper_bound'] for r in result['methods'].values())
    result['combined_bound']=min(published,result['new_bound'])
    result['best_available_bound']=min(result['combined_bound'],result['known_search_upper'] or vol)
    result['seconds']=time.perf_counter()-started
    write(case/'result.json',result)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sizes',type=int,nargs='+',default=[20,40,60])
    ap.add_argument('--seconds',type=float,default=5);ap.add_argument('--match',default='*')
    args=ap.parse_args()
    write(HERE/'protocol.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),
        sizes=args.sizes,solver_workers=1,concurrent_instances=1,seed=0,cp_seconds_per_method=args.seconds,
        fs_k_range=[0,20],lifting_seeds=[0,1,2,4],lifting_orders=['descending profit','ascending profit'],
        lp_seconds_per_method=10,host=platform.node(),machine=platform.machine(),python=platform.python_version(),
        ortools=ortools.__version__,highs=highspy.Highs().version(),
        initialization='Volume bound only, no geometric incumbent or historical search UB',
        distinction='Published numeric values vs newly computed rotation-safe adaptations; no SOTA claim'))
    for n in args.sizes:
        for path in sorted((ROOT/'instances/Pisinger_Egeblad_09').glob(f'ep3-{n}-{args.match}.3kp')):
            resultfile=HERE/'cases'/path.stem/'result.json'
            if not resultfile.exists():one(path,args.seconds)
    results=[json.loads(p.read_text()) for p in sorted((HERE/'cases').glob('*/result.json'))]
    write(HERE/'results.json',results)
    print('COMPLETE',len(results),flush=True)

if __name__=='__main__':main()
