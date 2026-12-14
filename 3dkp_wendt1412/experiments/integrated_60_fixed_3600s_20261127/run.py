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
        r=solve(load(name),3600,progress,checkpoint=lambda r: write(ROOT/'checkpoints'/f'{name}.json',r))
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
    write(ROOT/'status.json',dict(state=state,completed_runs=len(rows),total_runs=20,updated_utc=datetime.now(timezone.utc).isoformat(),instances=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.status.json')]))
    return rows

def main():
    assert (ROOT/'preflight/inherited_validation.json').exists()
    assert not list((ROOT/'runs').glob('*.json'))
    names=sorted(p.stem for p in (ROOT/'inputs').glob('*.3kp'));assert len(names)==20
    write(ROOT/'protocol.json',dict(rotations=False,seconds_per_run=3600,concurrent_instances=4,solver_workers=1,seed=0,methods=['integrated'],initialization='Greedy cold starts, no saved cuts or paper BKS',bound_stack='Full bound stack, all rows upfront',timing='3600s per instance including heuristic and construction; starts only after all overnight 40-box jobs complete',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'run.py',ROOT/'integrated.py',*(ROOT/'src').rglob('*.py')]}))
    write(ROOT/'coordinator.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    prerequisite=ROOT.parent/'integrated_40_overnight_20261127'/'status.json'
    while True:
        prior=json.loads(prerequisite.read_text())
        if prior['state']=='complete':break
        write(ROOT/'status.json',dict(state='waiting_for_40box_completion',completed_runs=0,total_runs=20,prerequisite=str(prerequisite),prerequisite_state=prior['state'],prerequisite_completed=prior['completed_runs'],updated_utc=datetime.now(timezone.utc).isoformat()))
        if prior['state'] in ('failed','stopped_by_user'):
            raise RuntimeError('Prior run stopped without completion; will not start automatically')
        time.sleep(15)
    write(ROOT/'started.json',dict(started_utc=datetime.now(timezone.utc).isoformat()))
    collect('running')
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(run_one,n,i) for i,n in enumerate(names)}
        while pending:
            done,pending=wait(pending,timeout=2)
            for f in done:f.result()
            collect('running')
    rows=collect('complete');summary={}
    for method in ['integrated']:
        rs=[r for r in rows if r['method']==method]
        summary[method]=dict(optimal=sum(r['status']=='OPTIMAL' for r in rs),total_seconds=sum(r['seconds'] for r in rs),mean_gap_percent=100*sum(r['gap'] for r in rs)/20)
    write(ROOT/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
