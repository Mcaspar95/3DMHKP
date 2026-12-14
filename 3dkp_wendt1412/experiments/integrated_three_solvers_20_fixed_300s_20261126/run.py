import sys,json,csv,time,hashlib,os,multiprocessing,importlib.util,random
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,wait
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from packing_bounds import exact
from integrated import solve as cp_solve
from mip import solve as mip_solve
METHODS=['cp_sat','scip','gurobi']
def write(path,obj):
    p=Path(path);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def load(name):
    rows=list(csv.reader((ROOT/'inputs'/f'{name}.3kp').open()))
    return dict(name=name,container=list(map(int,rows[0][1:4])),allow_rotations=False,items=[dict(id=r[1],dimensions=list(map(int,r[2:5])),profit=int(r[5]),copies=int(r[6])) for r in rows[1:] if r])
def solve(data,method,seconds,progress=None):return cp_solve(data,seconds,progress) if method=='cp_sat' else mip_solve(data,method,seconds,progress)
def triplet(name,index):
    results=[]
    order=METHODS[index%3:]+METHODS[:index%3]
    for method in order:
        def progress(event):write(ROOT/'runs'/f'{name}.status.json',dict(name=name,method=method,state='running',pid=os.getpid(),progress=event))
        try:
            r=solve(load(name),method,300,progress);r['method']=method
            assert exact.validate_packing(exact.prepare(load(name)),r['packing'])==r['lower_bound']
            write(ROOT/'runs'/f'{name}.{method}.json',r);results.append(r)
        except Exception as e:
            write(ROOT/'runs'/f'{name}.{method}.error.json',dict(name=name,method=method,error=repr(e)))
            raise
    assert all(r['initial_packing']==results[0]['initial_packing'] for r in results)
    assert max(r['lower_bound'] for r in results)<=min(r['upper_bound'] for r in results)
    write(ROOT/'runs'/f'{name}.status.json',dict(name=name,state='complete'))
def collect(state):
    rows=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.json') if not p.name.endswith(('.status.json','.error.json'))]
    write(ROOT/'results.json',rows)
    errors=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.error.json')]
    write(ROOT/'status.json',dict(state=state,completed_runs=len(rows),total_runs=60,errors=errors,updated_utc=datetime.now(timezone.utc).isoformat(),instances=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*.status.json')]))
    return rows

def check():
    spec=importlib.util.spec_from_file_location('ref_tests',ROOT/'preflight/test_exact.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    rng=random.Random(26112026);cases=[]
    for k in range(12):cases.append(ref.instance((3,3,2),[(tuple(rng.randint(1,2) for _ in range(3)),rng.randint(1,12)) for i in range(5)],False))
    cases += [ref.instance((4,4,1),[((2,2,1),4)]*3+[((3,1,1),3)],False),ref.instance((2,2,1),[((2,2,1),1),((2,2,1),9)],False)]
    for method in METHODS:
        for k,data in enumerate(cases):
            expected=ref.brute(data);r=solve(data,method,15)
            assert r['status']=='OPTIMAL' and r['lower_bound']==r['upper_bound']==expected,(method,k,r,expected)
        # Includes actual geometric solving, not only volume/greedy closure.
        r=solve(load('ep3-20-C-C-50'),method,20)
        assert r['status']=='OPTIMAL' and r['lower_bound']==65308,(method,r)
        write(ROOT/'preflight'/f'{method}.json',r)
        print('Passed',method,flush=True)
    write(ROOT/'preflight/validation.json',dict(independent_grid_cases_per_method=len(cases),methods=METHODS,known_ep3_optimum=65308))
def main():
    if '--check' in sys.argv:check();return
    assert (ROOT/'preflight/validation.json').exists()
    assert not list((ROOT/'runs').glob('*.json'))
    names=sorted(p.stem for p in (ROOT/'inputs').glob('*.3kp'));assert len(names)==20
    import ortools,pyscipopt,gurobipy,numpy,scipy
    write(ROOT/'protocol.json',dict(rotations=False,seconds_per_run=300,concurrent_instances=4,solver_workers=1,seed=0,methods=METHODS,initialization='Same greedy cold start; MIP starts use symmetry-equivalent incumbent coordinates, CP-SAT uses original hints; no BKS/cuts imported',model='Same integrated integer-coordinate formulation, six separation indicators per pair, identical-shape x ordering and conditional item-0 reflection, all full-stack rows upfront; MIP conjunction auxiliary variables for shape symmetry',timing='Includes heuristic and model construction; methods sequential per instance, cyclically rotated order; no 40-box contention',numerics='SCIP feasibility tolerance 1e-9; Gurobi feasibility/integrality 1e-9; both MIP gaps zero; returned integer layouts independently validated; MIP proof statuses rely on floating-point solver tolerances',versions=dict(ortools=ortools.__version__,pyscipopt=pyscipopt.__version__,gurobi=gurobipy.gurobi.version(),numpy=numpy.__version__,scipy=scipy.__version__),sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'run.py',ROOT/'integrated.py',ROOT/'mip.py',*(ROOT/'src').rglob('*.py')]}))
    write(ROOT/'coordinator.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()));collect('running')
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(triplet,n,i) for i,n in enumerate(names)}
        while pending:
            done,pending=wait(pending,timeout=2)
            for f in done:f.result()
            collect('running')
    rows=collect('complete');summary={}
    for method in METHODS:
        rs=[r for r in rows if r['method']==method]
        summary[method]=dict(optimal=sum(r['status']=='OPTIMAL' for r in rs),total_seconds=sum(r['seconds'] for r in rs),mean_gap_percent=100*sum(r['gap'] for r in rs)/20)
    write(ROOT/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
