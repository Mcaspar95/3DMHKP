"""Sequential fresh-process pilot; one worker, common starts and total budgets."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from screen import load,write
from packing_bounds import prepare_instance
from packing_geometry import greedy_packing
from packing_integrated import solve

NAMES=['ep3-20-F-C-50','ep3-40-U-R-90','ep3-60-F-C-50','ep3-20-C-C-50']
VARIANTS=['v1','enhanced','enhanced_cumulative']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=60)
    ap.add_argument('--case');ap.add_argument('--rotate',type=int);ap.add_argument('--variant')
    ap.add_argument('--output',default='pilot');args=ap.parse_args()
    out=HERE/args.output;out.mkdir(parents=True,exist_ok=True)
    if args.case:
        data,_=load(args.case,bool(args.rotate));start=json.loads((out/f'{args.case}_{args.rotate}_start.json').read_text())
        r=solve(data,seconds=args.seconds,variant=args.variant,initial=start['packing'])
        r.update(host=platform.node(),initialization_seconds=start['seconds'])
        write(out/f'{args.case}_{args.rotate}_{args.variant}.json',r)
        print(args.case,args.rotate,args.variant,r['status'],r['lower_bound'],r['upper_bound'],round(r['seconds'],2),flush=True)
        return
    files=['packing_bounds.py','packing_bound_stack.py','packing_bound_candidates.py','packing_geometry.py','packing_integrated.py']
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
    import ortools,highspy,numpy,scipy
    write(out/'protocol.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),names=NAMES,rotations=[False,True],
        inputs={name:load(name,False)[1] for name in NAMES},
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        variants=VARIANTS,seconds_per_run=args.seconds,workers=1,concurrent_instances=1,seed=0,
        timing='End-to-end deadline includes validation, exact volume bound, row construction, candidate/root LP work, CP model build and search. Shared greedy starts generated once outside paired budgets; their time is recorded separately.',
        initialization='Same fresh greedy packing per case/mode; no historical packings or bounds; exact volume DP common to all variants.',
        baseline='Legacy v1 bound rows with the new common geometry runner and volume DP, not bit-identical to historical one-hour runners.',
        host=platform.node(),machine=platform.machine(),python=platform.python_version(),ortools=ortools.__version__,
        highs=highspy.Highs().version(),numpy=numpy.__version__,scipy=scipy.__version__,sources=hashes,
        scope='Small pilot, no full batch. MacMini hostname unavailable; local host is explicitly recorded.'))
    source=out/'src';source.mkdir(exist_ok=True)
    for f in files:(source/f).write_bytes((ROOT/f).read_bytes())
    for index,name in enumerate(NAMES):
        for rotate in (0,1):
            data,_=load(name,bool(rotate));startfile=out/f'{name}_{rotate}_start.json'
            if not startfile.exists():
                started=time.perf_counter();packing=greedy_packing(prepare_instance(data),started+2)
                write(startfile,dict(packing=packing,seconds=time.perf_counter()-started))
            # Rotate variant order across cases to reduce a systematic order effect.
            order=VARIANTS[(index+rotate)%3:]+VARIANTS[:(index+rotate)%3]
            for variant in order:
                if (out/f'{name}_{rotate}_{variant}.json').exists():continue
                assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items()),'Source changed during pilot'
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--case',name,'--rotate',str(rotate),
                    '--variant',variant,'--seconds',str(args.seconds),'--output',args.output],check=True,env=env,cwd=ROOT)
    results=[json.loads(p.read_text()) for p in sorted(out.glob('ep3-*.json')) if not p.name.endswith('_start.json')]
    write(out/'results.json',results)
    print('COMPLETE',len(results),flush=True)

if __name__=='__main__':main()
