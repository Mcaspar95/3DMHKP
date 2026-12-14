"""One-hour scalar-bound transfer experiment, with a paired positive control."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PILOT=ROOT/'experiments/bound_screen_pilot_20261129/pilot'
PREVIOUS=ROOT/'experiments/rotation_hour_comparison_20261129'
JOBS=[('ep3-20-F-C-50','v1'),('ep3-20-F-C-50','hybrid'),
      ('ep3-40-U-R-90','hybrid'),('ep3-60-F-C-50','hybrid')]
FILES=['packing_bounds.py','packing_bound_stack.py','packing_bound_candidates.py','packing_geometry.py','packing_integrated.py']

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def load(name):
    rows=list(csv.reader((HERE/'inputs'/(name+'.3kp')).open()));items=[]
    for r in rows[1:]:
        if r:items.extend([(tuple(map(int,r[2:5])),int(r[5]))]*int(r[6]))
    return dict(name=name,m=1,vehicles={0:tuple(map(int,rows[0][1:4]))},items={i:d for i,(d,p) in enumerate(items)},
                revenues={i:p for i,(d,p) in enumerate(items)},allow_rotations=True)

def child(name,variant):
    sys.path.insert(0,str(HERE/'src'))
    import packing_integrated as runner
    import numpy as np
    from scipy.sparse import save_npz
    from ortools.sat.python import cp_model
    runner.pb._dependencies()
    key=name+'_'+variant;aux=[]
    original=runner.strengthen
    def capture(*args,**kwargs):
        A,b,meta=original(*args,**kwargs)
        # Keep the relaxation for independent certification; it is never passed to CP-SAT.
        aux.append((A,b,args[4],meta))
        write(HERE/(key+'.transfer.json'),dict(exact_lp_upper=meta['exact_lp_upper'],auxiliary_rows=A.shape[0]))
        return A,b,meta
    runner.strengthen=capture
    start=json.loads((HERE/(name+'_start.json')).read_text())
    (HERE/(key+'.ready')).touch()
    while not (HERE/'release.json').exists():time.sleep(.05)
    cpu=time.process_time()
    with (HERE/(key+'.events.jsonl')).open('w',buffering=1) as stream:
        def progress(e):stream.write(json.dumps(dict(e,process_cpu_seconds=time.process_time()-cpu))+'\n')
        result=runner.solve(load(name),seconds=3600,variant=variant,initial=start['packing'],seed=0,progress=progress)
    result.update(host=platform.node(),process_cpu_seconds=time.process_time()-cpu,initialization_seconds=start['seconds'])
    # Persist potentially large certificate matrices outside the measured budget.
    if aux:
        A,b,p,meta=aux[0];save_npz(HERE/(key+'.A.npz'),A);np.savez_compressed(HERE/(key+'.vectors.npz'),b=b,p=p)
    write(HERE/(key+'.json'),result)
    print(key,result['status'],result['lower_bound'],result['upper_bound'],flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--case');ap.add_argument('--variant');args=ap.parse_args()
    if args.case:child(args.case,args.variant);return
    if (HERE/'protocol.json').exists():raise RuntimeError('Existing run: do not overwrite')
    (HERE/'src').mkdir(exist_ok=True);(HERE/'inputs').mkdir(exist_ok=True)
    for f in FILES:shutil.copy2(ROOT/f,HERE/'src'/f)
    names=sorted({n for n,v in JOBS})
    for n in names:
        shutil.copy2(ROOT/'instances/Pisinger_Egeblad_09'/(n+'.3kp'),HERE/'inputs')
        shutil.copy2(PILOT/(n+'_1_start.json'),HERE/(n+'_start.json'))
    import ortools,highspy,numpy,scipy
    protocol=dict(started_utc=datetime.now(timezone.utc).isoformat(),jobs=JOBS,rotations=True,
        seconds_per_run=3600,workers=1,seed=0,concurrent_instances=4,host=platform.node(),machine=platform.machine(),
        sources={f:digest(HERE/'src'/f) for f in FILES},inputs={n:digest(HERE/'inputs'/(n+'.3kp')) for n in names},
        starts={n:digest(HERE/(n+'_start.json')) for n in names},runner_sha256=digest(Path(__file__)),
        python=platform.python_version(),ortools=ortools.__version__,highs=highspy.Highs().version(),numpy=numpy.__version__,scipy=scipy.__version__,
        timing='3600s total including enhanced root computation, v1 model construction and search. Same saved initial packing outside budget.',
        hybrid='Certified enhanced scalar upper bound only; no added enhanced rows or cumulative constraints in CP-SAT.',
        controls='20-F-C-50 v1 and hybrid run concurrently. For 40/60, reuse the completed preceding one-hour v1/enhanced runs; verify identical v1/hybrid CP model hashes when scalar cap is unchanged.',
        previous_results=str(PREVIOUS/'results.json'),previous_results_sha256=digest(PREVIOUS/'results.json'),
        limitations='One seed/repeat on the local host. 40/60 baselines are from the preceding batch, not simultaneous; model identity and matched CPU checkpoints help interpret timing.',
        full_batch_started=False)
    write(HERE/'protocol.json',protocol)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    jobs=[]
    for name,variant in JOBS:
        key=name+'_'+variant;log=(HERE/(key+'.log')).open('w')
        proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--case',name,'--variant',variant],
                              cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        jobs.append((key,proc,log))
    started=time.monotonic()
    while not all((HERE/(key+'.ready')).exists() for key,p,log in jobs):
        if any(p.poll() is not None for key,p,log in jobs) or time.monotonic()-started>120:
            for key,p,log in jobs:p.terminate()
            raise RuntimeError('Worker failed before release; inspect logs')
        time.sleep(.1)
    write(HERE/'release.json',dict(utc=datetime.now(timezone.utc).isoformat(),pids={k:p.pid for k,p,l in jobs}))
    print('RELEASED',JOBS,flush=True)
    while any(p.poll() is None for k,p,l in jobs):
        write(HERE/'status.json',dict(utc=datetime.now(timezone.utc).isoformat(),elapsed=time.monotonic()-started,processes={k:p.poll() for k,p,l in jobs}))
        time.sleep(10)
    for k,p,l in jobs:
        l.close()
        if p.returncode:raise RuntimeError(f'{k} failed with {p.returncode}')
    write(HERE/'results.json',[json.loads((HERE/(k+'.json')).read_text()) for k,p,l in jobs])
    write(HERE/'status.json',dict(completed=True,utc=datetime.now(timezone.utc).isoformat()))
    print('COMPLETE',len(jobs),flush=True)

if __name__=='__main__':main()
