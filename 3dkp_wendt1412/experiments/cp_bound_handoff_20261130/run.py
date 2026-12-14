"""60 seconds full enhanced, then v1 within one 3600-second total budget."""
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

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PREVIOUS=ROOT/'experiments/hybrid_bound_transfer_20261129'
NAME='ep3-20-F-C-50'
FILES=['packing_bounds.py','packing_bound_stack.py','packing_bound_candidates.py','packing_geometry.py','packing_integrated.py']
FAMILIES=('fs20','fs40','lifting','covers','phi_composed')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def load():
    rows=list(csv.reader((HERE/'input.3kp').open()));items=[]
    for r in rows[1:]:
        if r:items.extend([(tuple(map(int,r[2:5])),int(r[5]))]*int(r[6]))
    return dict(name=NAME,m=1,vehicles={0:tuple(map(int,rows[0][1:4]))},
        items={i:d for i,(d,p) in enumerate(items)},revenues={i:p for i,(d,p) in enumerate(items)},allow_rotations=True)

def worker():
    sys.path.insert(0,str(HERE/'src'))
    import packing_integrated as runner
    from ortools.sat.python import cp_model
    runner.pb._dependencies()
    data=load();start=json.loads((HERE/'start.json').read_text())
    cpu=time.process_time()
    with (HERE/'events.jsonl').open('w',buffering=1) as stream:
        def progress(e):
            stream.write(json.dumps(dict(e,process_cpu_seconds=time.process_time()-cpu))+'\n')
            if e['event'] in ('solve_started','finished'):
                print(e['phase'],e['event'],round(e['elapsed'],2),e['lower_bound'],e['upper_bound'],flush=True)
        r=runner.solve_search_handoff(data,seconds=3600,probe_seconds=60,initial=start['packing'],
                                     seed=0,progress=progress,candidate_families=FAMILIES)
    r.update(host=platform.node(),process_cpu_seconds=time.process_time()-cpu,
             initialization_seconds=start['seconds'])
    write(HERE/'result.json',r)
    print('COMPLETE',r['status'],r['lower_bound'],r['upper_bound'],r['seconds'],flush=True)

def main():
    if '--worker' in sys.argv:worker();return
    if (HERE/'protocol.json').exists():raise RuntimeError('Existing run; do not overwrite')
    (HERE/'src').mkdir(exist_ok=True)
    for file in FILES:shutil.copy2(ROOT/file,HERE/'src'/file)
    shutil.copy2(PREVIOUS/'inputs'/(NAME+'.3kp'),HERE/'input.3kp')
    shutil.copy2(PREVIOUS/(NAME+'_start.json'),HERE/'start.json')
    baselines=[r for r in json.loads((PREVIOUS/'all_results.json').read_text()) if r['name']==NAME]
    assert {r['variant'] for r in baselines}=={'v1','hybrid','enhanced'}
    write(HERE/'baselines.json',baselines)
    import ortools,highspy,numpy,scipy
    protocol=dict(started_utc=datetime.now(timezone.utc).isoformat(),name=NAME,rotations=True,workers=1,seed=0,
        total_seconds=3600,probe_seconds=60,concurrent_instances=1,candidate_families=FAMILIES,
        input_sha256=digest(HERE/'input.3kp'),start_file_sha256=digest(HERE/'start.json'),
        sources={f:digest(HERE/'src'/f) for f in FILES},runner_sha256=digest(Path(__file__)),
        baselines_sha256=digest(HERE/'baselines.json'),previous_results_sha256=digest(PREVIOUS/'all_results.json'),
        host=platform.node(),machine=platform.machine(),python=platform.python_version(),
        ortools=ortools.__version__,highs=highspy.Highs().version(),numpy=numpy.__version__,scipy=scipy.__version__,
        timing='One outer 3600s deadline including both phase setups, bound computation, enhanced search, validation, handoff and v1 rebuild/search. The enhanced phase is capped at 60s including its setup.',
        initialization='Identical original saved packing and seed in both phases; only the upper bound transfers. Probe incumbents are retained for final reporting but are not passed into v1.',
        bound_source='The enhanced CpSolver global upper bound, retained safely on timeout. No primal relaxation objective is used as an upper bound.',
        profile='v2.1 implementation with the same default five families as the v2.0 baselines; optional CCM1 excluded.',
        limitations='Single seed, one run, local host. Baselines are preceding one-hour runs; scheduling differs. Frozen inputs and starts, model checks and CPU trajectories support comparison.',
        full_batch_started=False)
    write(HERE/'protocol.json',protocol)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,check=True)
    write(HERE/'completion.json',dict(completed_utc=datetime.now(timezone.utc).isoformat()))

if __name__=='__main__':main()
