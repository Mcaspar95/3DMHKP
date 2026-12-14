import sys,json,csv,time,hashlib,os,multiprocessing,argparse,importlib.util,random
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,wait
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from packing_bounds import exact
from integrated import solve

def write(path,obj):
    p=Path(path);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def load(name):
    rows=list(csv.reader((ROOT/'inputs'/f'{name}.3kp').open()))
    return dict(name=name,container=list(map(int,rows[0][1:4])),allow_rotations=False,items=[dict(id=r[1],dimensions=list(map(int,r[2:5])),profit=int(r[5]),copies=int(r[6])) for r in rows[1:] if r])
def run_one(name,index):
    def progress(event):write(ROOT/'runs'/f'{name}.status.json',dict(name=name,method='integrated',state='running',pid=os.getpid(),progress=event))
    try:
        seed=json.loads((ROOT/'resume'/f'{name}.json').read_text())
        budget=json.loads((ROOT/'budget.json').read_text())['seconds_per_instance']
        r=solve(load(name),budget,progress,resume=seed,checkpoint=lambda r: write(ROOT/'checkpoints'/f'{name}.json',r))
        r.update(start_lower_bound=seed['lower_bound'],start_upper_bound=seed['upper_bound'],packing_source=seed['packing_source'],bound_source=seed['bound_source'])
        assert exact.validate_packing(exact.prepare(load(name)),r['packing'])==r['lower_bound']
        r.update(method='integrated')
        write(ROOT/'runs'/f'{name}.integrated.json',r)
        write(ROOT/'runs'/f'{name}.status.json',dict(name=name,state='complete',status=r['status']))
    except Exception as e:
        write(ROOT/'runs'/f'{name}.status.json',dict(name=name,state='failed',error=repr(e)))
        raise
def collect(state):
    rows=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.json') if not p.name.endswith('.status.json')]
    write(ROOT/'results.json',rows)
    write(ROOT/'status.json',dict(state=state,completed_runs=len(rows),total_runs=9,updated_utc=datetime.now(timezone.utc).isoformat(),instances=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.status.json')]))
    return rows

def main():
    assert (ROOT/'preflight/inherited_validation.json').exists()
    assert not list((ROOT/'runs').glob('*.json'))
    names=[r['name'] for r in json.loads((ROOT/'queue.json').read_text())];assert len(names)==9
    budget=json.loads((ROOT/'budget.json').read_text())['seconds_per_instance']
    write(ROOT/'protocol.json',dict(rotations=False,seconds_per_run=budget,concurrent_instances=9,solver_workers=1,seed=0,host='minim4.home',methods=['integrated'],initialization='Best validated packing and tightest certified saved bound from matching fixed-orientation runs, from completed one-hour results and recovered interrupted three-hour checkpoints; no core cuts imported',bound_stack='Full bound stack, all rows upfront',timing='Fresh per-instance continuation budget; nine independent single-worker solves; queue ordered by starting (UB-LB)/LB; prior computation excluded',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'run.py',ROOT/'integrated.py',*(ROOT/'src').rglob('*.py')]}))
    write(ROOT/'coordinator.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    collect('running')
    with ProcessPoolExecutor(max_workers=9,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(run_one,n,i) for i,n in enumerate(names)}
        while pending:
            done,pending=wait(pending,timeout=2)
            for f in done:f.result()
            collect('running')
    rows=collect('complete');summary={}
    for method in ['integrated']:
        rs=[r for r in rows if r['method']==method]
        summary[method]=dict(optimal=sum(r['status']=='OPTIMAL' for r in rs),total_seconds=sum(r['seconds'] for r in rs),mean_gap_percent=100*sum(r['gap'] for r in rs)/9)
    write(ROOT/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
