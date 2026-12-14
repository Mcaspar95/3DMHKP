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
def pair(name,index):
    rows=[]
    for method in (['decomposed','integrated'] if index%2==0 else ['integrated','decomposed']):
        def progress(event):write(ROOT/'runs'/f'{name}.status.json',dict(name=name,method=method,state='running',pid=os.getpid(),progress=event))
        initial=[];original=exact.greedy_packing
        def greedy(*args):
            p=original(*args);initial.append(p);return p
        with patch.object(exact,'greedy_packing',greedy):
            r=solve(load(name),300,progress) if method=='integrated' else exact.solve_exact(load(name),time_limit=300,stage='full',seed=0,progress=progress)
        assert exact.validate_packing(exact.prepare(load(name)),r['packing'])==r['lower_bound']
        r.update(method=method,initial_packing=initial[0]);rows.append(r)
        write(ROOT/'runs'/f'{name}.{method}.json',r)
    assert rows[0]['initial_packing']==rows[1]['initial_packing'],name
    for a,b in (rows,rows[::-1]):assert a['lower_bound']<=b['upper_bound']
    write(ROOT/'runs'/f'{name}.status.json',dict(name=name,state='complete'))
def collect(state):
    rows=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.json') if not p.name.endswith('.status.json')]
    write(ROOT/'results.json',rows)
    write(ROOT/'status.json',dict(state=state,completed_runs=len(rows),total_runs=40,updated_utc=datetime.now(timezone.utc).isoformat(),instances=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.status.json')]))
    return rows

def check():
    spec=importlib.util.spec_from_file_location('ref_tests',ROOT/'preflight/test_exact.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    rng=random.Random(26112026)
    for k in range(24):
        data=ref.instance((3,3,2),[(tuple(rng.randint(1,2) for _ in range(3)),rng.randint(1,12)) for i in range(5)],False)
        expected=ref.brute(data);r=solve(data,10)
        assert r['status']=='OPTIMAL' and r['lower_bound']==r['upper_bound']==expected,(k,r,expected)
    # Shape symmetry with unequal profits; absent first item; independently known geometry conflict.
    for data in [ref.instance((4,4,1),[((2,2,1),4)]*3+[((3,1,1),3)],False),ref.instance((2,2,1),[((2,2,1),1),((2,2,1),9)],False)]:
        r=solve(data,10);assert r['status']=='OPTIMAL' and r['lower_bound']==ref.brute(data)
    r=solve(load('ep3-20-C-C-50'),15);assert r['status']=='OPTIMAL' and r['lower_bound']==65308
    write(ROOT/'preflight/validation.json',dict(independent_grid_cases=26,known_ep3_optimum=65308))
    print('Preflight passed',flush=True)

def main():
    if '--check' in sys.argv:check();return
    assert (ROOT/'preflight/validation.json').exists()
    assert not list((ROOT/'runs').glob('*.json'))
    names=sorted(p.stem for p in (ROOT/'inputs').glob('*.3kp'));assert len(names)==20
    write(ROOT/'protocol.json',dict(rotations=False,seconds_per_run=300,concurrent_instances=4,solver_workers=1,seed=0,methods=['decomposed','integrated'],initialization='Identical greedy cold starts, no saved cuts or paper BKS',bound_stack='Same full stack; integrated adds all rows upfront, decomposed separates lazily',timing='Includes heuristic and construction; paired methods alternate order by instance',sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'run.py',ROOT/'integrated.py',*(ROOT/'src').rglob('*.py')]}))
    write(ROOT/'coordinator.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    collect('running')
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(pair,n,i) for i,n in enumerate(names)}
        while pending:
            done,pending=wait(pending,timeout=2)
            for f in done:f.result()
            collect('running')
    rows=collect('complete');summary={}
    for method in ['decomposed','integrated']:
        rs=[r for r in rows if r['method']==method]
        summary[method]=dict(optimal=sum(r['status']=='OPTIMAL' for r in rs),total_seconds=sum(r['seconds'] for r in rs),mean_gap_percent=100*sum(r['gap'] for r in rs)/20)
    write(ROOT/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
